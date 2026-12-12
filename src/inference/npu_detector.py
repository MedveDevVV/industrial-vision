import ctypes
from pathlib import Path

import cv2
import numpy as np

INPUT_W = 640
INPUT_H = 640
MAX_BOXES = 100

DEFAULT_LIB_CANDIDATES = [
    Path(__file__).resolve().parents[2] / "models" / "npu" / "libyolov8n.so",
    Path("/home/sipeed/ruskogo/check_run8/libyolov8n.so"),
]


def find_npu_library() -> Path | None:
    for path in DEFAULT_LIB_CANDIDATES:
        if path.is_file():
            return path
    return None


class SimpleIoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 15):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.next_id = 1
        self.tracks: dict[int, tuple[tuple[int, int, int, int], int]] = {}

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        xx1 = max(a[0], b[0])
        yy1 = max(a[1], b[1])
        xx2 = min(a[2], b[2])
        yy2 = min(a[3], b[3])
        w = max(0, xx2 - xx1)
        h = max(0, yy2 - yy1)
        inter = w * h
        if inter == 0:
            return 0.0
        area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        return inter / float(area_a + area_b - inter + 1e-6)

    def update(self, boxes: list[tuple[int, int, int, int]]) -> list[int]:
        assigned: list[int | None] = [None] * len(boxes)
        used_tracks: set[int] = set()

        for idx, box in enumerate(boxes):
            best_tid = None
            best_iou = self.iou_threshold
            for tid, (tbox, _) in self.tracks.items():
                if tid in used_tracks:
                    continue
                score = self._iou(box, tbox)
                if score > best_iou:
                    best_iou = score
                    best_tid = tid
            if best_tid is not None:
                assigned[idx] = best_tid
                used_tracks.add(best_tid)
                self.tracks[best_tid] = (box, 0)

        for tid in list(self.tracks.keys()):
            if tid not in used_tracks:
                tbox, age = self.tracks[tid]
                if age + 1 > self.max_age:
                    del self.tracks[tid]
                else:
                    self.tracks[tid] = (tbox, age + 1)

        for idx, box in enumerate(boxes):
            if assigned[idx] is None:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = (box, 0)
                assigned[idx] = tid

        return [tid for tid in assigned if tid is not None]


class NPUYoloRunner:
    def __init__(self, bm_path: str, confidence: float = 0.25, iou: float = 0.45):
        lib_path = find_npu_library()
        if lib_path is None:
            raise FileNotFoundError("Не найдена NPU-библиотека libyolov8n.so")

        bm_file = Path(bm_path)
        if not bm_file.is_file():
            raise FileNotFoundError(f"NPU-модель не найдена: {bm_file}")

        cls_file = bm_file.with_suffix(".classes.txt")
        if cls_file.is_file():
            self.class_names = [
                ln.strip() for ln in cls_file.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
        else:
            self.class_names = [f"class_{i}" for i in range(100)]

        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.init_model.argtypes = [ctypes.c_char_p]
        self._lib.init_model.restype = ctypes.c_void_p
        self._lib.run_inference.argtypes = [
            ctypes.c_void_p,
            np.ctypeslib.ndpointer(dtype=np.uint8, ndim=3, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_int,
        ]
        self._lib.run_inference.restype = ctypes.c_int
        self._lib.yolo_set_thresholds.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
        self._lib.yolo_set_thresholds.restype = ctypes.c_int
        self._lib.yolo_warmup.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._lib.yolo_warmup.restype = ctypes.c_int

        self.conf = float(confidence)
        self.iou = float(iou)
        self.sess = self._lib.init_model(str(bm_file).encode("utf-8"))
        if not self.sess:
            raise RuntimeError(f"Ошибка инициализации NPU-графа: {bm_file}")

        self._lib.yolo_set_thresholds(self.sess, self.conf, self.iou)
        self._lib.yolo_warmup(self.sess, 1)
        self._out = np.zeros(MAX_BOXES * 6, dtype=np.float32)

    @staticmethod
    def _letterbox(frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h, w = frame.shape[:2]
        scale = min(INPUT_W / w, INPUT_H / h)
        nw, nh = int(scale * w), int(scale * h)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top = (INPUT_H - nh) // 2
        bottom = INPUT_H - nh - top
        left = (INPUT_W - nw) // 2
        right = INPUT_W - nw - left
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return np.ascontiguousarray(padded, dtype=np.uint8), scale, left, top

    def predict(
        self,
        frame: np.ndarray,
        conf: float | None = None,
        classes: list[int] | None = None,
    ) -> list[dict]:
        target_conf = float(conf) if conf is not None else self.conf
        if abs(target_conf - self.conf) > 1e-6:
            self.conf = target_conf
            self._lib.yolo_set_thresholds(self.sess, self.conf, self.iou)

        h, w = frame.shape[:2]
        padded, scale, dw, dh = self._letterbox(frame)
        count = self._lib.run_inference(self.sess, padded, self._out, MAX_BOXES)
        if count <= 0:
            return []

        raw = self._out[: count * 6].reshape(-1, 6)
        results = []
        for row in raw:
            score = float(row[4])
            cid = int(row[5])
            if score < target_conf:
                continue
            if classes is not None and cid not in classes:
                continue
            x1 = max(0, min(w, int((row[0] - dw) / scale)))
            y1 = max(0, min(h, int((row[1] - dh) / scale)))
            x2 = max(0, min(w, int((row[2] - dw) / scale)))
            y2 = max(0, min(h, int((row[3] - dh) / scale)))
            if x2 <= x1 or y2 <= y1:
                continue
            cname = self.class_names[cid] if 0 <= cid < len(self.class_names) else f"class_{cid}"
            results.append({
                "class_id": cid,
                "class_name": cname,
                "confidence": score,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })
        return results
