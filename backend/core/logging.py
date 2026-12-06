import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging(data_root: Path, name="api"):
    logger = logging.getLogger("backend")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = RotatingFileHandler(data_root / "logs" / f"{name}.log", maxBytes=10 * 1024**2, backupCount=3)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
