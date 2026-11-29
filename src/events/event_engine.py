
import time
from dataclasses import dataclass

from src.events.event import Event, make_event


@dataclass
class EventCandidate:
    event_type: str
    confidence: float
    track_id: int | None
    coordinates: dict


class EventEngine:
    def __init__(
        self,
        camera_id: str = "cam_01",
        cooldown_seconds: float = 30.0
    ):
        self.camera_id = camera_id
        self.cooldown_seconds = cooldown_seconds
        self.last_events: dict[tuple[str, int | None], float] = {}

    def update(self, candidates: list[EventCandidate]) -> list[Event]:
        events = []
        current_time = time.monotonic()

        for candidate in candidates:
            key = (candidate.event_type, candidate.track_id)
            last_event_time = self.last_events.get(key)

            if (
                last_event_time is not None
                and current_time - last_event_time < self.cooldown_seconds
            ):
                continue

            event = make_event(
                event_type=candidate.event_type,
                camera_id=self.camera_id,
                confidence=candidate.confidence,
                track_id=candidate.track_id,
                coordinates=candidate.coordinates
            )

            events.append(event)
            self.last_events[key] = current_time

        return events
