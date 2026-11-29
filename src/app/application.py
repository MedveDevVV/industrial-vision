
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

from src.visualization.drawing import (
    draw_detections,
    draw_metrics,
    draw_roi,
    draw_ppe,
    draw_smoke_fire,
    draw_spills
)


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

        self.video = VideoSource(
            source,
            reconnect_sec=video_config["reconnect_sec"],
            max_attempts=video_config["max_attempts"]
        )

        self.frame_buffer = FrameBuffer()

        try:
            self.detector = Detector(
                model_path=model_config["path"],
                confidence=model_config["confidence"],
                tracker_type=config["tracking"]["tracker"]
            )
            self.logger.info("Модель YOLO успешно загружена.")

            if ppe_config["enabled"]:
                self.ppe_detector = PPEDetector(
                    model_path=ppe_config["model_path"],
                    confidence=ppe_config["confidence"]
                )
                self.logger.info("PPE-модель успешно загружена.")
            else:
                self.ppe_detector = None

            if smoke_fire_config["enabled"]:
                self.smoke_fire_detector = SmokeFireDetector(
                    model_path=smoke_fire_config["model_path"],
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

        except Exception:
            self.logger.exception("Ошибка загрузки моделей")
            raise

        self.fps_meter = FPSMeter()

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

    def _process_frame(self, frame):
        actual_frame = frame.copy()

        # Распознаём все объекты.
        detections = self.detector.predict(actual_frame)

        # Отбираем людей для специализированной аналитики.
        person_detections = [
            detection
            for detection in detections
            if detection.class_name == "person"
        ]

        # Проверяем средства индивидуальной защиты.
        ppe_detections, ppe_assessments = self._process_ppe(
            actual_frame,
            person_detections
        )

        # Обнаруживаем дым и огонь.
        smoke_fire_detections = []

        if self.smoke_fire_detector is not None:
            smoke_fire_detections = self.smoke_fire_detector.detect(
                actual_frame
            )

        smoke_fire_events = self.smoke_fire_event_engine.update(
            smoke_fire_detections
        )

        self._process_smoke_fire_events(
            smoke_fire_events,
            smoke_fire_detections,
            actual_frame
        )

        # Проверяем положение людей в ROI.
        self._process_roi(actual_frame, person_detections)

        # Обнаруживаем разливы и при подтверждении формируем событие.
        self._process_spills(actual_frame)

        # Отрисовываем результаты.
        draw_detections(actual_frame, detections)
        draw_ppe(actual_frame, ppe_detections, ppe_assessments)
        draw_smoke_fire(actual_frame, smoke_fire_detections)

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

            self.ai_logger.warning(
                "Зарегистрировано событие: %s, confidence=%.2f, track_id=%s",
                event.event_type,
                event.confidence,
                event.track_id
            )

    def run(self):
        try:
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
            self.logger.info("Видеозахват остановлен.")
