
import json
from dataclasses import asdict
from pathlib import Path

import cv2

from src.events.event import Event


def save_evidence(
    event: Event,
    frame,
    events_dir: str = "events"
) -> Event:
    event_date = event.timestamp[:10].split("-")

    event_dir = (
        Path(events_dir)
        / event_date[0]
        / event_date[1]
        / event_date[2]
        / event.event_id
    )
    event_dir.mkdir(parents=True, exist_ok=True)

    snapshot_path = event_dir / "snapshot.jpg"

    if not cv2.imwrite(str(snapshot_path), frame):
        raise IOError(f"Не удалось сохранить снимок: {snapshot_path}")

    event.snapshot = snapshot_path.as_posix()

    event_path = event_dir / "event.json"

    with event_path.open("w", encoding="utf-8") as file:
        json.dump(
            asdict(event),
            file,
            ensure_ascii=False,
            indent=4
        )

    return event
