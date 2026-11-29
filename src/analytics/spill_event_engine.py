from collections import deque

from src.inference.types import SpillDetection


class SpillEventEngine:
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
        self.window: deque[bool] = deque(maxlen=confirmation_window)
        self.active = False

    def update(self, detections: list[SpillDetection]) -> bool:
        self.window.append(bool(detections))

        confirmed = (
            len(self.window) == self.confirmation_window
            and sum(self.window) >= self.confirmation_frames
        )

        if confirmed and not self.active:
            self.active = True
            return True

        if not confirmed:
            self.active = False

        return False