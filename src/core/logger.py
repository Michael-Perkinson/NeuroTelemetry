import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

LOG_DIR = Path("logs")
_LOGGER = logging.getLogger("neurotelemetry")


def _get_logger() -> logging.Logger:
    """Configure and return the application logger on first use."""
    if not _LOGGER.handlers:
        LOG_DIR.mkdir(exist_ok=True)
        log_file = LOG_DIR / f"analysis_{datetime.now():%Y%m%d_%H%M%S}.log"
        handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s — %(levelname)s — %(message)s")
        )
        _LOGGER.addHandler(handler)
        _LOGGER.setLevel(logging.INFO)
        _LOGGER.propagate = False
    return _LOGGER


def log_info(message: str) -> None:
    _get_logger().info(message)


def resolve_log_callback(
    callback: Callable[[str], None] | None,
) -> Callable[[str], None]:
    """Return a caller callback or the application logger as a fallback."""
    return callback if callback else log_info


def log_error(message: str) -> None:
    _get_logger().error(message)


def log_warning(message: str) -> None:
    _get_logger().warning(message)


def log_exception(error: Exception) -> None:
    _get_logger().exception(str(error))
