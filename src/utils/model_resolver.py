import logging
import platform
from pathlib import Path

logger = logging.getLogger("industrial_vision")


def resolve_model_path(model_path: str, backend: str = "auto") -> str:
    """Выбирает .pt на x86_64 и .onnx на RISC-V/ARM в режиме auto."""
    project_root = Path(__file__).resolve().parents[2]
    path = Path(model_path)
    full_path = path if path.is_absolute() else project_root / path

    arch = platform.machine().lower()
    if backend == "auto":
        use_onnx = arch not in ("x86_64", "amd64")
    else:
        use_onnx = backend.lower() == "onnx"

    if use_onnx:
        onnx_full_path = full_path.with_suffix(".onnx")
        if onnx_full_path.exists():
            resolved = str(onnx_full_path)
            logger.info(f"Выбрана ONNX-модель (arch={arch}, backend={backend}): {resolved}")
            return resolved
        logger.warning(
            f"ONNX-файл не найден ({onnx_full_path}), используется исходный путь: {full_path}"
        )

    resolved = str(full_path)
    logger.info(f"Выбрана модель (arch={arch}, backend={backend}): {resolved}")
    return resolved