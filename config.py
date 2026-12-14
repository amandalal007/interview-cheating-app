#!/usr/bin/env python3
"""
config.py — configuration + logging bootstrap.

Reads the Gemini API key from ~/.config/ai_assistant/config.ini
(section [API], key: gemini_api_key). If the config file is missing, a
template is written and the process exits with a helpful message.
"""

from __future__ import annotations

import configparser
import os
import sys
from pathlib import Path

CONFIG_DIR = Path.home() / ".config" / "ai_assistant"
CONFIG_PATH = CONFIG_DIR / "config.ini"

CACHE_DIR = Path.home() / ".cache" / "ai_assistant"
LOG_PATH = CACHE_DIR / "assistant.log"


def ensure_dirs() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def write_template_config() -> None:
    ensure_dirs()
    tmpl = (
        "[API]\n"
        "# Get a key at https://aistudio.google.com/app/apikey\n"
        "gemini_api_key = PASTE_YOUR_GEMINI_API_KEY_HERE\n"
    )
    CONFIG_PATH.write_text(tmpl, encoding="utf-8")


def load_api_key() -> str:
    """Return the Gemini API key, creating a template config if needed."""
    ensure_dirs()
    if not CONFIG_PATH.exists():
        write_template_config()
        print(
            "No config found. A template was created at:\n"
            f"  {CONFIG_PATH}\n"
            "Edit it and set gemini_api_key, then run start.sh again.",
            file=sys.stderr,
        )
        sys.exit(1)

    parser = configparser.ConfigParser()
    parser.read(CONFIG_PATH, encoding="utf-8")
    try:
        key = parser.get("API", "gemini_api_key").strip()
    except (configparser.NoSectionError, configparser.NoOptionError):
        # Section/key missing — rewrite template and bail with guidance.
        write_template_config()
        print(
            "config.ini is missing the [API] gemini_api_key entry.\n"
            f"  Template rewritten at: {CONFIG_PATH}\n"
            "Set gemini_api_key and run start.sh again.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not key or key == "PASTE_YOUR_GEMINI_API_KEY_HERE":
        print(
            f"gemini_api_key is not set in {CONFIG_PATH}.\n"
            "Add your key under [API] gemini_api_key and run start.sh again.",
            file=sys.stderr,
        )
        sys.exit(1)

    return key


def setup_logging() -> None:
    """Create the cache dir + log file path. Logging itself is configured
    in logging_setup() (called after we know we're staying alive)."""
    ensure_dirs()
    if not LOG_PATH.exists():
        LOG_PATH.touch()


# Re-export for convenience.
__all__ = [
    "CONFIG_DIR",
    "CONFIG_PATH",
    "CACHE_DIR",
    "LOG_PATH",
    "load_api_key",
    "setup_logging",
    "ensure_dirs",
    "write_template_config",
]
