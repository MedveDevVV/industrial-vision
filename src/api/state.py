import threading
from typing import Any


class RuntimeState:
    def __init__(self, camera_id: str = "cam_01"):
        self._lock = threading.Lock()
        self._camera_id = camera_id
        self._camera_status = "initializing"
        self._model_loaded = False
        self._capture_fps = 0.0
        self._pipeline_fps = 0.0
        self._events: list[dict[str, Any]] = []

        # Ссылки на изменяемые runtime-настройки (передаются из Application).
        self._on_update_thresholds = None
        self._on_update_zones = None

    def set_callbacks(self, on_update_thresholds, on_update_zones) -> None:
        with self._lock:
            self._on_update_thresholds = on_update_thresholds
            self._on_update_zones = on_update_zones

    def update_status(
        self,
        camera_status: str | None = None,
        model_loaded: bool | None = None,
        capture_fps: float | None = None,
        pipeline_fps: float | None = None
    ) -> None:
        with self._lock:
            if camera_status is not None:
                self._camera_status = camera_status
            if model_loaded is not None:
                self._model_loaded = model_loaded
            if capture_fps is not None:
                self._capture_fps = round(capture_fps, 2)
            if pipeline_fps is not None:
                self._pipeline_fps = round(pipeline_fps, 2)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "camera": self._camera_status,
                "model": "loaded" if self._model_loaded else "not_loaded",
                "capture_fps": self._capture_fps,
                "fps": self._pipeline_fps
            }

    def get_cameras(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "camera_id": self._camera_id,
                    "status": self._camera_status
                }
            ]

    def add_event(self, event_dict: dict[str, Any]) -> None:
        with self._lock:
            self._events.append(event_dict)

    def get_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)

    def get_event_by_id(self, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self._events:
                if item.get("event_id") == event_id:
                    return item
            return None

    def apply_thresholds(self, payload: dict[str, float]) -> dict[str, float]:
        with self._lock:
            callback = self._on_update_thresholds
        if callback is not None:
            return callback(payload)
        return payload

    def apply_zones(
        self,
        enabled: bool | None,
        points: list[list[float]] | None
    ) -> dict[str, Any]:
        with self._lock:
            callback = self._on_update_zones
        if callback is not None:
            return callback(enabled, points)
        return {"enabled": enabled, "points": points}