import logging
import platform
from pathlib import Path

from src.inference.npu_detector import find_npu_library

logger = logging.getLogger("industrial_vision")


def resolve_model_path(model_path: str, backend: str = "auto") -> str:
    project_root = Path(__file__).resolve().parents[2]
    full_path = Path(model_path)
    if not full_path.is_absolute():
        full_path = project_root / full_path

    arch = platform.machine().lower()
    is_riscv = arch in ("riscv64", "riscv")

    if backend in ("auto", "npu") and is_riscv:
        bm_path = full_path.with_suffix(".bm")
        if bm_path.exists() and find_npu_library() is not None:
            resolved = str(bm_path)
            logger.info(f"Выбрана NPU-модель (arch={arch}, backend={backend}): {resolved}")
            return resolved

    if backend == "onnx" or (backend == "auto" and is_riscv):
        onnx_full_path = full_path.with_suffix(".onnx")
        if onnx_full_path.exists():
            resolved = str(onnx_full_path)
            logger.info(f"Выбрана ONNX-модель (arch={arch}, backend={backend}): {resolved}")
            return resolved

    resolved = str(full_path)
    logger.info(f"Выбрана модель (arch={arch}, backend={backend}): {resolved}")
    return resolved
