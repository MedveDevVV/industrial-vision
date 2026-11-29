
from collections import deque

from src.inference.types import SmokeFireDetection


class SmokeFireEventEngine:
    def __init__(
        self,
        confirmation_frames: int = 3,
        confirmation_window: int = 5
    ):
        if not 1 <= confirmation_frames <= confirmation_window:
            raise ValueError(
                "confirmation_frames должен быть от 1 до confirmation_window"
            )

        self.confirmation_frames = confirmation_frames
        self.confirmation_window = confirmation_window

        self.windows = {
            class_name: deque(maxlen=confirmation_window)
            for class_name in ("smoke", "fire")
        }

        self.active_classes: set[str] = set()

    def update(
        self,
        detections: list[SmokeFireDetection]
    ) -> list[str]:
        events = []

        detected_classes = {
            detection.class_name.lower()
            for detection in detections
            if detection.class_name.lower() in self.windows
        }

        for class_name, window in self.windows.items():
            window.append(class_name in detected_classes)

            confirmed = (
                len(window) == self.confirmation_window
                and sum(window) >= self.confirmation_frames
            )

            if confirmed and class_name not in self.active_classes:
                events.append(class_name)
                self.active_classes.add(class_name)

            elif not confirmed:
                self.active_classes.discard(class_name)

        return events
