"""Logging setup shared by the CLI bot and the GUI."""

import logging
from pathlib import Path

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
DATE_FORMAT = "%H:%M:%S"


def setup_logging(log_file="logs/bot.log", level=logging.INFO, extra_handlers=None):
    """Configure the "coc_bot" logger with console + file handlers.

    extra_handlers: optional iterable of additional logging.Handler instances
    (e.g. a handler that feeds a GUI log widget).
    """
    logger = logging.getLogger("coc_bot")
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    for handler in extra_handlers or []:
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
