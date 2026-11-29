from pathlib import Path

from ultralytics import YOLO

from src.inference.types import SmokeFireDetection


class SmokeFireDetector:
    def __init__(
        self,
        model_path: str,
        confidence: float = 0.3
    ):
        # Определяем корень проекта.
        project_root = Path(__file__).resolve().parents[2]

        model_file = Path(model_path)
        if not model_file.is_absolute():
            model_file = project_root / model_file

        if not model_file.is_file():
            raise FileNotFoundError(
                f"Smoke/fire-модель не найдена: {model_file}"
            )

        self.model = YOLO(str(model_file))
        self.confidence = confidence

    def detect(self, frame) -> list[SmokeFireDetection]:
        # Запускаем обнаружение дыма и огня на всём кадре.
        result = self.model.predict(
            frame,
            conf=self.confidence,
            verbose=False
        )[0]

        detections = []

        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            detections.append(
                SmokeFireDetection(
                    class_id=class_id,
                    class_name=str(result.names[class_id]),
                    confidence=confidence,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2
                )
            )

        return detections