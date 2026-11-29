
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logger(level: str = "INFO") -> logging.Logger:
    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    loggers = {
        "industrial_vision": "application.log",
        "industrial_vision.ai_events": "ai_events.log",
        "industrial_vision.camera": "camera_errors.log",
        "industrial_vision.monitoring": "system_monitoring.log"
    }

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    for logger_name, filename in loggers.items():
        logger = logging.getLogger(logger_name)
        logger.setLevel(level.upper())
        logger.propagate = False

        if logger.handlers:
            continue

        file_handler = RotatingFileHandler(
            log_dir / filename,
            maxBytes=5_000_000,
            backupCount=5,
            encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # Общий журнал также выводится в консоль.
        if logger_name == "industrial_vision":
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)

    return logging.getLogger("industrial_vision")
