
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from uuid import uuid4


class EventType(StrEnum):
    PERSON_DETECTED = "person_detected"
    PERSON_IN_RESTRICTED_ZONE = "person_in_restricted_zone"
    VEHICLE_IN_RESTRICTED_ZONE = "vehicle_in_restricted_zone"
    PPE_HELMET_MISSING = "ppe_helmet_missing"
    PPE_VEST_MISSING = "ppe_vest_missing"
    SMOKE_DETECTED = "smoke_detected"
    FIRE_DETECTED = "fire_detected"
    SPILL_DETECTED = "spill_detected"
    CAMERA_STREAM_LOST = "camera_stream_lost"
    CAMERA_STREAM_RESTORED = "camera_stream_restored"


@dataclass
class Event:
    event_id: str
    event_type: str
    timestamp: str
    camera_id: str
    confidence: float
    track_id: int | None
    coordinates: dict
    snapshot: str | None = None
    status: str = "new"


def make_event(
    event_type: EventType | str,
    camera_id: str,
    confidence: float,
    track_id: int | None,
    coordinates: dict
) -> Event:
    event_type = EventType(event_type).value

    return Event(
        event_id=str(uuid4()),
        event_type=event_type,
        timestamp=datetime.now(timezone.utc).isoformat(),
        camera_id=camera_id,
        confidence=float(confidence),
        track_id=track_id,
        coordinates=coordinates,
        snapshot=None
    )
