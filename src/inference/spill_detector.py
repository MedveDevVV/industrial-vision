import cv2
import numpy as np

from src.inference.types import SpillDetection


class SpillDetector:
    def __init__(
        self,
        hsv_ranges: list[dict[str, list[int]]],
        min_area: float = 1500.0,
        kernel_size: int = 5,
        use_roi: bool = False
    ):
        self.hsv_ranges = [
            (
                np.array(item["lower"], dtype=np.uint8),
                np.array(item["upper"], dtype=np.uint8)
            )
            for item in hsv_ranges
        ]
        self.min_area = float(min_area)
        self.use_roi = use_roi

        size = max(1, int(kernel_size))
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (size, size)
        )
        self.last_mask: np.ndarray | None = None

    def detect(
        self,
        frame: np.ndarray,
        roi_polygon: list[tuple[int, int]] | None = None
    ) -> list[SpillDetection]:
        # 1. Переводим кадр из BGR в HSV.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 2. Строим объединённую бинарную маску по всем диапазонам цвета.
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in self.hsv_ranges:
            range_mask = cv2.inRange(hsv, lower, upper)
            mask = cv2.bitwise_or(mask, range_mask)

        # 3. Морфологическая очистка маски.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

        self.last_mask = mask

        # 4. Ищем внешние контуры пятен.
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        roi_contour = (
            np.array(roi_polygon, dtype=np.int32)
            if self.use_roi and roi_polygon
            else None
        )

        detections: list[SpillDetection] = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            center = (x + w // 2, y + h // 2)

            if roi_contour is not None:
                if cv2.pointPolygonTest(roi_contour, center, False) < 0:
                    continue

            # Условная оценка уверенности на основе площади пятна.
            confidence = min(1.0, area / (self.min_area * 5.0))

            detections.append(
                SpillDetection(
                    x1=x,
                    y1=y,
                    x2=x + w,
                    y2=y + h,
                    area=area,
                    confidence=confidence,
                    contour=contour
                )
            )

        return detections