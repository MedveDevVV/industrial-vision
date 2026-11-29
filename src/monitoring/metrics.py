from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import psutil


class LatencyTracker:
    STAGES = (
        "capture",
        "preprocess",
        "inference",
        "postprocess",
        "events",
        "total"
    )

    def __init__(self, max_samples: int = 1000):
        self.samples: dict[str, deque[float]] = {
            stage: deque(maxlen=max_samples)
            for stage in self.STAGES
        }

    def record(self, stage: str, duration_ms: float) -> None:
        if stage not in self.samples:
            self.samples[stage] = deque(maxlen=1000)
        self.samples[stage].append(float(duration_ms))

    def get_summary(self) -> dict[str, dict[str, float]]:
        summary: dict[str, dict[str, float]] = {}

        for stage, values in self.samples.items():
            if not values:
                summary[stage] = {
                    "avg_ms": 0.0,
                    "p95_ms": 0.0,
                    "max_ms": 0.0
                }
                continue

            arr = np.array(values, dtype=np.float64)
            summary[stage] = {
                "avg_ms": round(float(np.mean(arr)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "max_ms": round(float(np.max(arr)), 2)
            }

        return summary

    def format_table(self) -> str:
        summary = self.get_summary()
        lines = [
            "--- Benchmark Latency (ms) ---",
            f"{'Stage':<14} | {'Avg':>8} | {'P95':>8} | {'Max':>8}",
            "-" * 47
        ]

        for stage, stats in summary.items():
            lines.append(
                f"{stage:<14} | "
                f"{stats['avg_ms']:>8.2f} | "
                f"{stats['p95_ms']:>8.2f} | "
                f"{stats['max_ms']:>8.2f}"
            )

        return "\n".join(lines)


class SystemMonitor:
    def __init__(self, disk_path: str | Path | None = None):
        self.disk_path = str(disk_path or Path.cwd())
        # Первый вызов инициализирует счётчик CPU без блокировки потока.
        psutil.cpu_percent(interval=None)

    def _read_temperature(self) -> float | None:
        if not hasattr(psutil, "sensors_temperatures"):
            return None

        try:
            temps = psutil.sensors_temperatures()
        except Exception:
            return None

        if not temps:
            return None

        # Приоритет датчиков для AMD Ryzen (k10temp) и Intel (coretemp).
        for sensor_name in ("k10temp", "coretemp"):
            entries = temps.get(sensor_name)
            if entries:
                return round(float(entries[0].current), 1)

        # Если стандартных имён нет, берём первый доступный датчик.
        for entries in temps.values():
            if entries:
                return round(float(entries[0].current), 1)

        return None

    def collect(self) -> dict[str, Any]:
        vm = psutil.virtual_memory()
        disk = psutil.disk_usage(self.disk_path)

        return {
            "cpu_percent": round(float(psutil.cpu_percent(interval=None)), 1),
            "ram_percent": round(float(vm.percent), 1),
            "ram_used_gb": round(vm.used / (1024 ** 3), 2),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "disk_percent": round(float(disk.percent), 1),
            "temperature_c": self._read_temperature()
        }