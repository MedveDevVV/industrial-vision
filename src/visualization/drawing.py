import cv2
import numpy as np

from src.inference.types import Detection
from src.inference.types import PPEDetection, PPEAssessment, PPEStatus
from src.inference.types import SmokeFireDetection
from src.inference.types import SpillDetection


def draw_detections(frame, detections: list[Detection]):
    for detection in detections:
        color = (0, 0, 255) if detection.in_roi else (0, 255, 0)

        cv2.rectangle(
            frame,
            (detection.x1, detection.y1),
            (detection.x2, detection.y2),
            color,
            2
        )

        point = (
            (detection.x1 + detection.x2) // 2,
            detection.y2
        )

        cv2.circle(frame, point, 5, color, -1)

        label = (
            f"{detection.class_name}: "
            f"ID:{detection.track_id} "
            f"{detection.confidence:.2f}"
        )

        cv2.putText(
            frame,
            label,
            (detection.x1, detection.y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return frame


def draw_metrics(
    frame,
    capture_fps: float,
    pipeline_fps: float
):
    cv2.putText(
        frame,
        f"Capture FPS: {capture_fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Pipeline FPS: {pipeline_fps:.1f}",
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    return frame

def draw_roi(frame, polygon: list[tuple[int, int]]):
    points = np.array(polygon, dtype=np.int32)

    cv2.polylines(
        frame,
        [points],
        isClosed=True,
        color=(0, 0, 255),
        thickness=2
    )

    return frame


def draw_ppe(
    frame,
    detections: list[PPEDetection],
    assessments: dict[int, PPEAssessment]
):
    colors = {
        "helmet": (0, 255, 0),
        "no_helmet": (0, 0, 255),
        "vest": (0, 255, 0),
        "no_vest": (0, 0, 255)
    }

    for detection in detections:
        color = colors.get(detection.class_name, (255, 255, 255))

        cv2.rectangle(
            frame,
            (detection.x1, detection.y1),
            (detection.x2, detection.y2),
            color,
            2
        )

        label = (
            f"{detection.class_name}: "
            f"{detection.confidence:.2f}"
        )

        cv2.putText(
            frame,
            label,
            (detection.x1, max(20, detection.y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    for track_id, assessment in assessments.items():
        if assessment.helmet == PPEStatus.VIOLATION:
            label = "NO HELMET"
        elif assessment.helmet == PPEStatus.UNKNOWN:
            label = "HELMET: CHECK"
        else:
            label = "HELMET: OK"

        if assessment.vest == PPEStatus.VIOLATION:
            label += " | NO VEST"
        elif assessment.vest == PPEStatus.UNKNOWN:
            label += " | VEST: CHECK"
        else:
            label += " | VEST: OK"

        cv2.putText(
            frame,
            f"ID {track_id}: {label}",
            (10, 100 + track_id * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255)
            if (
                assessment.helmet == PPEStatus.VIOLATION
                or assessment.vest == PPEStatus.VIOLATION
            )
            else (0, 255, 0),
            2
        )

    return frame

def draw_smoke_fire(
    frame,
    detections: list[SmokeFireDetection]
):
    colors = {
        "smoke": (180, 180, 180),  # Серый
        "fire": (0, 100, 255)      # Оранжевый
    }

    for detection in detections:
        color = colors.get(
            detection.class_name.lower(),
            (255, 255, 255)
        )

        cv2.rectangle(
            frame,
            (detection.x1, detection.y1),
            (detection.x2, detection.y2),
            color,
            2
        )

        label = (
            f"{detection.class_name}: "
            f"{detection.confidence:.2f}"
        )

        cv2.putText(
            frame,
            label,
            (detection.x1, max(20, detection.y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return frame

def draw_spills(
    frame,
    detections: list[SpillDetection]
):
    if not detections:
        return frame

    overlay = frame.copy()
    color = (255, 160, 0)  # Голубовато-синий (BGR)

    for detection in detections:
        cv2.drawContours(
            overlay,
            [detection.contour],
            contourIdx=-1,
            color=color,
            thickness=cv2.FILLED
        )

    # Полупрозрачная заливка области разлива.
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

    for detection in detections:
        cv2.drawContours(
            frame,
            [detection.contour],
            contourIdx=-1,
            color=color,
            thickness=2
        )

        cv2.rectangle(
            frame,
            (detection.x1, detection.y1),
            (detection.x2, detection.y2),
            color,
            1
        )

        label = (
            f"spill: {detection.confidence:.2f} "
            f"({int(detection.area)} px)"
        )

        cv2.putText(
            frame,
            label,
            (detection.x1, max(20, detection.y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    return frame