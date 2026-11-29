import time
from pathlib import Path

import numpy as np
import psutil
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PT_MODEL_PATH = PROJECT_ROOT / "models" / "person" / "yolo11n.pt"
ONNX_MODEL_PATH = PROJECT_ROOT / "models" / "person" / "yolo11n.onnx"


def benchmark_model(model_path: Path, runs: int = 50, warmup: int = 5) -> dict:
    process = psutil.Process()
    model = YOLO(str(model_path), task="detect")

    # Фиктивный кадр 640x480 (BGR), имитирующий вход с камеры.
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    for _ in range(warmup):
        model.predict(frame, imgsz=640, verbose=False)

    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.predict(frame, imgsz=640, verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    avg_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    max_ms = float(np.max(arr))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    size_mb = model_path.stat().st_size / (1024 ** 2)
    ram_mb = process.memory_info().rss / (1024 ** 2)

    return {
        "name": model_path.name,
        "size_mb": size_mb,
        "avg_ms": avg_ms,
        "p95_ms": p95_ms,
        "max_ms": max_ms,
        "fps": fps,
        "ram_mb": ram_mb
    }


def main():
    if not PT_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Модель не найдена: {PT_MODEL_PATH}")

    if not ONNX_MODEL_PATH.is_file():
        print("Экспорт YOLO11n в ONNX...")
        pt_model = YOLO(str(PT_MODEL_PATH))
        pt_model.export(format="onnx", imgsz=640, simplify=False)

    print("Запуск benchmark PyTorch (CPU)...")
    pt_res = benchmark_model(PT_MODEL_PATH)

    print("Запуск benchmark ONNX Runtime (CPU)...")
    onnx_res = benchmark_model(ONNX_MODEL_PATH)

    print("\n--- Edge AI Benchmark: PyTorch vs ONNX Runtime (CPU) ---")
    print(
        f"{'Model':<16} | {'Size MB':>8} | {'Avg ms':>8} | "
        f"{'P95 ms':>8} | {'Max ms':>8} | {'FPS':>7} | {'RAM MB':>8}"
    )
    print("-" * 80)
    for r in (pt_res, onnx_res):
        print(
            f"{r['name']:<16} | {r['size_mb']:>8.2f} | {r['avg_ms']:>8.2f} | "
            f"{r['p95_ms']:>8.2f} | {r['max_ms']:>8.2f} | {r['fps']:>7.2f} | "
            f"{r['ram_mb']:>8.1f}"
        )


if __name__ == "__main__":
    main()