from pathlib import Path

from ultralytics import YOLO

from src.inference.types import SmokeFireDetection


class SmokeFireDetector:
    def __init__(
        self,
        model_path: str,
        confidence: float = 0.3
    ):
        project_root = Path(__file__).resolve().parents[2]

        model_file = Path(model_path)
        if not model_file.is_absolute():
            model_file = project_root / model_file

        if not model_file.is_file():
            raise FileNotFoundError(
                f"Smoke/fire-модель не найдена: {model_file}"
            )

        if model_file.suffix == ".bm":
            from src.inference.npu_detector import NPUYoloRunner
            self.npu_runner = NPUYoloRunner(str(model_file), confidence=confidence)
            self.model = None
        else:
            self.npu_runner = None
            self.model = YOLO(str(model_file))

        self.confidence = confidence

    def detect(self, frame) -> list[SmokeFireDetection]:
        if self.npu_runner is not None:
            raw = self.npu_runner.predict(frame, conf=self.confidence)
            return [
                SmokeFireDetection(
                    class_id=d["class_id"],
                    class_name=d["class_name"],
                    confidence=d["confidence"],
                    x1=d["x1"],
                    y1=d["y1"],
                    x2=d["x2"],
                    y2=d["y2"],
                )
                for d in raw
            ]

        result = self.model.predict(
            frame,
            conf=self.confidence,
            verbose=False
        )[0]

        detections = []

        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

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
