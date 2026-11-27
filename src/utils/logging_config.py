"""
Structured logging configuration for the RAG project.

Usage::

    from src.utils.logging_config import setup_logging, get_logger

    setup_logging()          # call once at application startup
    logger = get_logger(__name__)
    logger.info("Pipeline started", extra={"experiment_id": "A1"})

Log output includes timestamps, module names, and optional structured
fields.  Logs are written to both the console (coloured via ``rich``)
and a rotating log file.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


_CONFIGURED = False


def setup_logging(
    level: str = "INFO",
    log_file: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> None:
    """
    Configure the root logger for the entire application.

    Parameters
    ----------
    level : str
        Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    log_file : Path, optional
        Path to a log file.  If relative, resolved against *project_root*.
    project_root : Path, optional
        Project root directory.  Defaults to two levels up from this file.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent.parent

    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # Format
    fmt = "%(asctime)s │ %(levelname)-8s │ %(name)-30s │ %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(fmt, datefmt=datefmt)

    # Root logger
    root = logging.getLogger()
    root.setLevel(numeric_level)
    root.handlers.clear()

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(numeric_level)
    console.setFormatter(formatter)
    root.addHandler(console)

    # File handler (optional)
    if log_file is not None:
        if not log_file.is_absolute():
            log_file = project_root / log_file
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    # Quiet noisy libraries
    for lib in ("httpx", "httpcore", "urllib3", "filelock", "sentence_transformers"):
        logging.getLogger(lib).setLevel(logging.WARNING)

    root.info("Logging initialised  level=%s  file=%s", level, log_file)


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger.

    Parameters
    ----------
    name : str
        Typically ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
    """
    return logging.getLogger(name)
