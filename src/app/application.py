
import cv2
import time
import logging

from src.capture.video_capture import VideoSource
from src.capture.frame_buffer import FrameBuffer
from src.capture.capture_worker import CaptureWorker
from src.capture.fps_meter import FPSMeter

from src.analytics.roi_event_engine import ROIEventEngine
from src.analytics.ppe_assessor import PPEAssessor
from src.analytics.ppe_event_engine import PPEEventEngine
from src.analytics.smoke_fire_event_engine import SmokeFireEventEngine
from src.analytics.spill_event_engine import SpillEventEngine
from src.analytics.roi import (
    normalized_polygon_to_pixels,
    is_inside_roi
)

from src.events.event import EventType
from src.events.event_engine import EventEngine, EventCandidate
from src.events.evidence import save_evidence

from src.inference.detector import Detector
from src.inference.ppe_detector import PPEDetector
from src.inference.smoke_fire_detector import SmokeFireDetector
from src.inference.spill_detector import SpillDetector
from src.monitoring.metrics import LatencyTracker, SystemMonitor
from src.utils.model_resolver import resolve_model_path

from src.visualization.drawing import (
    draw_detections,
    draw_metrics,
    draw_roi,
    draw_ppe,
    draw_smoke_fire,
    draw_spills
)

import threading
from dataclasses import asdict

import uvicorn

from src.api.app import create_app
from src.api.state import RuntimeState


class Application:
    def __init__(self, config, source, update_interval, logger):
        self.config = config
        self.source = source
        self.update_interval = update_interval / 1000.0
        self.logger = logger

        self.ai_logger = logging.getLogger("industrial_vision.ai_events")
        self.camera_logger = logging.getLogger("industrial_vision.camera")
        self.monitoring_logger = logging.getLogger(
            "industrial_vision.monitoring"
        )

        video_config = config["video"]
        model_config = config["model"]
        ppe_config = config["ppe"]
        smoke_fire_config = config["smoke_fire"]
        spill_config = config.get("spill", {})

        api_config = config.get("api", {})
        self.runtime_state = RuntimeState(camera_id="cam_01")

        self.video = VideoSource(
            source,
            reconnect_sec=video_config["reconnect_sec"],
            max_attempts=video_config["max_attempts"]
        )

        self.frame_buffer = FrameBuffer()

        try:
            backend = config.get("runtime", {}).get("backend", "auto")

            self.detector = Detector(
                model_path=resolve_model_path(model_config["path"], backend),
                confidence=model_config["confidence"],
                tracker_type=config["tracking"]["tracker"]
            )
            self.logger.info("Модель YOLO успешно загружена.")

            if ppe_config["enabled"]:
                self.ppe_detector = PPEDetector(
                    model_path=resolve_model_path(ppe_config["model_path"], backend),
                    confidence=ppe_config["confidence"],
                    imgsz=ppe_config.get("imgsz", 320)
                )
                self.logger.info("PPE-модель успешно загружена.")
            else:
                self.ppe_detector = None

            if smoke_fire_config["enabled"]:
                self.smoke_fire_detector = SmokeFireDetector(
                    model_path=resolve_model_path(smoke_fire_config["model_path"], backend),
                    confidence=smoke_fire_config["confidence"]
                )
                self.logger.info(
                    "Модель обнаружения дыма и огня успешно загружена."
                )
            else:
                self.smoke_fire_detector = None

            if spill_config.get("enabled", False):
                self.spill_detector = SpillDetector(
                    hsv_ranges=spill_config["hsv_ranges"],
                    min_area=spill_config["min_area"],
                    kernel_size=spill_config["kernel_size"],
                    use_roi=spill_config.get("use_roi", False)
                )
                self.logger.info(
                    "Детектор разливов (OpenCV HSV) инициализирован."
                )
            else:
                self.spill_detector = None

            self.runtime_state.update_status(model_loaded=True)

        except Exception:
            self.logger.exception("Ошибка загрузки моделей")
            raise

        self.fps_meter = FPSMeter()
        self.latency_tracker = LatencyTracker()
        self.system_monitor = SystemMonitor()
        self.next_monitoring_time = 0.0
        self.monitoring_interval = 5.0

        self.capture_worker = CaptureWorker(
            self.video,
            self.frame_buffer
        )

        # Аналитические движки подтверждают события.
        self.roi_event_engine = ROIEventEngine(
            confirmation_frames=7
        )

        self.ppe_assessor = PPEAssessor()

        self.ppe_event_engine = PPEEventEngine(
            confirmation_frames=ppe_config["confirmation_frames"]
        )

        self.smoke_fire_event_engine = SmokeFireEventEngine(
            confirmation_frames=smoke_fire_config["confirmation_frames"],
            confirmation_window=smoke_fire_config["confirmation_window"]
        )
        self.smoke_fire_frame_step = max(
            1,
            int(smoke_fire_config.get("frame_step", 1))
        )
        self.processed_frame_count = 0
        self.last_smoke_fire_detections = []

        self.spill_event_engine = SpillEventEngine(
            confirmation_frames=spill_config.get("confirmation_frames", 3),
            confirmation_window=spill_config.get("confirmation_window", 5)
        )

        # Общий движок регистрирует подтверждённые события.
        self.events_engine = EventEngine(
            camera_id="cam_01",
            cooldown_seconds=30
        )

        self.actual_frame = None
        self.last_processed_frame_id = -1
        self.next_update_time = 0.0
        self.pipeline_fps = 0.0

        self.runtime_state.set_callbacks(
            on_update_thresholds=self._update_thresholds,
            on_update_zones=self._update_zones
        )

        self.api_server = None
        self.api_thread = None

        if api_config.get("enabled", True):
            api_app = create_app(self.runtime_state)
            uvicorn_config = uvicorn.Config(
                api_app,
                host=api_config.get("host", "0.0.0.0"),
                port=int(api_config.get("port", 8000)),
                log_level="warning"
            )
            self.api_server = uvicorn.Server(uvicorn_config)
            self.api_thread = threading.Thread(
                target=self.api_server.run,
                name="api-server",
                daemon=True
            )

    def _process_frame(self, frame):
        t_total = time.perf_counter()
        self.processed_frame_count += 1
        run_smoke_fire = (
                self.smoke_fire_detector is not None
                and self.processed_frame_count % self.smoke_fire_frame_step == 0
        )
        self.latency_tracker.record(
            "capture",
            self.capture_worker.last_capture_ms
        )

        # 1. Preprocess
        t0 = time.perf_counter()
        actual_frame = frame.copy()
        self.latency_tracker.record(
            "preprocess",
            (time.perf_counter() - t0) * 1000.0
        )

        # 2. Inference (YOLO люди/транспорт, PPE, дым/огонь, OpenCV разливы)
        t0 = time.perf_counter()
        detections = self.detector.predict(actual_frame)

        person_detections = [
            detection
            for detection in detections
            if detection.class_name == "person"
        ]

        ppe_detections, ppe_assessments = self._process_ppe(
            actual_frame,
            person_detections
        )

        smoke_fire_detections = []
        if run_smoke_fire:
            self.last_smoke_fire_detections = self.smoke_fire_detector.detect(
                actual_frame
            )

        smoke_fire_detections = self.last_smoke_fire_detections

        self._process_spills(actual_frame)
        self.latency_tracker.record(
            "inference",
            (time.perf_counter() - t0) * 1000.0
        )

        # 3. Events (подтверждение дыма/огня и проверка ROI)
        t0 = time.perf_counter()
        if run_smoke_fire:
            smoke_fire_events = self.smoke_fire_event_engine.update(
                smoke_fire_detections
            )
            self._process_smoke_fire_events(
                smoke_fire_events,
                smoke_fire_detections,
                actual_frame
            )

        self._process_roi(actual_frame, person_detections)
        self.latency_tracker.record(
            "events",
            (time.perf_counter() - t0) * 1000.0
        )

        # 4. Postprocess (отрисовка результатов на кадре)
        t0 = time.perf_counter()
        draw_detections(actual_frame, detections)
        draw_ppe(actual_frame, ppe_detections, ppe_assessments)
        draw_smoke_fire(actual_frame, smoke_fire_detections)
        self.latency_tracker.record(
            "postprocess",
            (time.perf_counter() - t0) * 1000.0
        )

        self.latency_tracker.record(
            "total",
            (time.perf_counter() - t_total) * 1000.0
        )

        return actual_frame

    def _process_ppe(self, frame, detections):
        ppe_detections = []
        ppe_assessments = {}

        if self.ppe_detector is None:
            return ppe_detections, ppe_assessments

        min_person_height = self.config["ppe"]["min_person_height"]

        for person in detections:
            if person.y2 - person.y1 < min_person_height:
                continue

            person_ppe = self.ppe_detector.detect(frame, person)
            ppe_detections.extend(person_ppe)

            if person.track_id is not None:
                ppe_assessments[person.track_id] = (
                    self.ppe_assessor.assess(person_ppe)
                )

        ppe_events = self.ppe_event_engine.update(
            detections,
            ppe_assessments
        )

        candidates = []

        for track_id, event_type in ppe_events:
            person = next(
                (
                    detection
                    for detection in detections
                    if detection.track_id == track_id
                ),
                None
            )

            if person is None:
                continue

            candidates.append(
                EventCandidate(
                    event_type=event_type,
                    confidence=person.confidence,
                    track_id=track_id,
                    coordinates={
                        "x1": person.x1,
                        "y1": person.y1,
                        "x2": person.x2,
                        "y2": person.y2
                    }
                )
            )

        self._register_events(candidates, frame)

        return ppe_detections, ppe_assessments

    def _process_smoke_fire_events(self, events, detections, frame):
        candidates = []

        event_types = {
            "smoke": EventType.SMOKE_DETECTED.value,
            "fire": EventType.FIRE_DETECTED.value
        }

        for class_name in events:
            matching = [
                detection
                for detection in detections
                if detection.class_name.lower() == class_name
            ]

            if not matching:
                continue

            detection = max(
                matching,
                key=lambda item: item.confidence
            )

            candidates.append(
                EventCandidate(
                    event_type=event_types[class_name],
                    confidence=detection.confidence,
                    track_id=None,
                    coordinates={
                        "x1": detection.x1,
                        "y1": detection.y1,
                        "x2": detection.x2,
                        "y2": detection.y2
                    }
                )
            )

        self._register_events(candidates, frame)

    def _process_roi(self, frame, detections):
        roi_config = self.config.get("roi", {})

        if not roi_config.get("enabled", False) or not roi_config.get("points"):
            return

        height, width = frame.shape[:2]

        roi_polygon = normalized_polygon_to_pixels(
            roi_config["points"],
            width,
            height
        )

        for detection in detections:
            detection.in_roi = is_inside_roi(
                detection,
                roi_polygon
            )

        draw_roi(frame, roi_polygon)

        roi_events = self.roi_event_engine.update(detections)

        candidates = []

        for track_id in roi_events:
            person = next(
                (
                    detection
                    for detection in detections
                    if detection.track_id == track_id
                ),
                None
            )

            if person is None:
                continue

            candidates.append(
                EventCandidate(
                    event_type=EventType.PERSON_IN_RESTRICTED_ZONE.value,
                    confidence=person.confidence,
                    track_id=track_id,
                    coordinates={
                        "x1": person.x1,
                        "y1": person.y1,
                        "x2": person.x2,
                        "y2": person.y2
                    }
                )
            )

        self._register_events(candidates, frame)

    def _process_spills(self, frame):
        if self.spill_detector is None:
            return

        roi_config = self.config.get("roi", {})
        roi_polygon = None

        if roi_config.get("enabled", False) and roi_config.get("points"):
            height, width = frame.shape[:2]
            roi_polygon = normalized_polygon_to_pixels(
                roi_config["points"],
                width,
                height
            )

        spill_detections = self.spill_detector.detect(
            frame,
            roi_polygon=roi_polygon
        )

        # Отрисовываем маску и контур до сохранения evidence,
        # чтобы результат был виден на snapshot.jpg.
        draw_spills(frame, spill_detections)

        spill_confirmed = self.spill_event_engine.update(spill_detections)

        if not spill_confirmed or not spill_detections:
            return

        largest_spill = max(
            spill_detections,
            key=lambda item: item.area
        )

        candidate = EventCandidate(
            event_type=EventType.SPILL_DETECTED.value,
            confidence=largest_spill.confidence,
            track_id=None,
            coordinates={
                "x1": largest_spill.x1,
                "y1": largest_spill.y1,
                "x2": largest_spill.x2,
                "y2": largest_spill.y2
            }
        )

        self._register_events([candidate], frame)

    def _register_events(self, candidates, frame):
        events = self.events_engine.update(candidates)

        for event in events:
            save_evidence(event, frame)

            self.runtime_state.add_event(asdict(event))

            self.ai_logger.warning(
                "Зарегистрировано событие: %s, confidence=%.2f, track_id=%s",
                event.event_type,
                event.confidence,
                event.track_id
            )

    def run(self):
        try:
            if self.api_thread is not None:
                self.api_thread.start()
                self.logger.info("REST API запущен.")

            self.capture_worker.start()

            while True:
                frame, frame_id = self.frame_buffer.get_latest()
                current_time = time.perf_counter()

                # Проверяем, можно ли обработать новый кадр.
                if (
                    frame is not None
                    and frame_id != self.last_processed_frame_id
                    and current_time >= self.next_update_time
                ):
                    self.actual_frame = self._process_frame(frame)

                    self.last_processed_frame_id = frame_id

                    self.next_update_time = (
                        current_time + self.update_interval
                    )

                    self.pipeline_fps = self.fps_meter.tick_display()

                    self.runtime_state.update_status(
                        camera_status="connected",
                        capture_fps=self.capture_worker.capture_fps,
                        pipeline_fps=self.pipeline_fps
                    )

                    if current_time >= self.next_monitoring_time:
                        metrics = self.system_monitor.collect()
                        temp_str = (
                            f"{metrics['temperature_c']}°C"
                            if metrics["temperature_c"] is not None
                            else "N/A"
                        )
                        self.monitoring_logger.info(
                            "FPS=%.1f (capture=%.1f) | CPU=%.1f%% | "
                            "RAM=%.1f%% (%.2f/%.2f GB) | Disk=%.1f%% | Temp=%s",
                            self.pipeline_fps,
                            self.capture_worker.capture_fps,
                            metrics["cpu_percent"],
                            metrics["ram_percent"],
                            metrics["ram_used_gb"],
                            metrics["ram_total_gb"],
                            metrics["disk_percent"],
                            temp_str
                        )
                        self.next_monitoring_time = (
                                current_time + self.monitoring_interval
                        )

                # Отображаем последний обработанный кадр.
                if self.actual_frame is not None:
                    display_frame = self.actual_frame.copy()

                    draw_metrics(
                        display_frame,
                        self.capture_worker.capture_fps,
                        self.pipeline_fps
                    )

                    cv2.imshow("Industrial Vision", display_frame)

                # Проверяем ошибки захвата.
                if self.capture_worker.error is not None:
                    self.camera_logger.error(
                        "Ошибка видеозахвата: %s",
                        self.capture_worker.error
                    )
                    self.runtime_state.update_status(camera_status="error")
                    break

                # Проверяем завершение видеопотока.
                if self.capture_worker.finished:
                    if (
                        frame is None
                        or frame_id == self.last_processed_frame_id
                    ):
                        break

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            self.capture_worker.stop()
            self.capture_worker.join()

            cv2.destroyAllWindows()
            if self.api_server is not None:
                self.api_server.should_exit = True
            if self.api_thread is not None and self.api_thread.is_alive():
                self.api_thread.join(timeout=2.0)

            report = self.latency_tracker.format_table()
            self.monitoring_logger.info("\n%s", report)
            self.logger.info("\n%s", report)

            self.logger.info("Видеозахват остановлен.")

    def _update_thresholds(self, payload: dict[str, float]) -> dict[str, float]:
        updated = {}

        if "person_confidence" in payload:
            self.detector.confidence = payload["person_confidence"]
            updated["person_confidence"] = self.detector.confidence

        if "ppe_confidence" in payload and self.ppe_detector is not None:
            self.ppe_detector.confidence = payload["ppe_confidence"]
            updated["ppe_confidence"] = self.ppe_detector.confidence

        if (
                "smoke_fire_confidence" in payload
                and self.smoke_fire_detector is not None
        ):
            self.smoke_fire_detector.confidence = payload["smoke_fire_confidence"]
            updated["smoke_fire_confidence"] = self.smoke_fire_detector.confidence

        self.logger.info("Обновлены пороги через API: %s", updated)
        return updated

    def _update_zones(
            self,
            enabled: bool | None,
            points: list[list[float]] | None
    ) -> dict:
        roi_config = self.config.setdefault("roi", {})

        if enabled is not None:
            roi_config["enabled"] = enabled

        if points is not None:
            roi_config["points"] = points

        result = {
            "enabled": roi_config.get("enabled", False),
            "points": roi_config.get("points", [])
        }
        self.logger.info("Обновлена зона ROI через API: %s", result)
        return result