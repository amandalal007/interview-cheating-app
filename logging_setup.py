#!/usr/bin/env python3
"""
logging_setup.py — timestamped logging to ~/.cache/ai_assistant/assistant.log
and to stderr. Used by every component for observability.
"""

from __future__ import annotations

import logging
import sys

from config import LOG_PATH


def get_logger(name: str = "assistant") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler (append, all levels).
    try:
        fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError as exc:
        # If the log file can't be opened, don't crash — keep stderr only.
        print(f"[logging] cannot open log file {LOG_PATH}: {exc}", file=sys.stderr)

    # Stderr handler (info+ only, to avoid flooding the terminal).
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger
