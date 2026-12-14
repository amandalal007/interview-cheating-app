#!/usr/bin/env python3
"""
gemini_client.py — Gemini 3.5 Flash-Lite integration with interview context.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from google import genai
from google.genai import types

from logging_setup import get_logger

LOG = get_logger("gemini")

SYSTEM_INSTRUCTION = (
    "You are a helpful note-taking assistant during a conversation. "
    "Provide concise bullet-point notes and technical suggestions in "
    "well-formatted Markdown. Never mention you are an AI. "
    "If the user's context indicates a coding question, return properly "
    "fenced code blocks with a language hint (e.g. ```python). "
    "Keep answers tight: 2-4 bullets or a short code block unless the "
    "question clearly needs more."
)


class GeminiClient:
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite"):
        self._client = genai.Client(api_key=api_key)
        self._model_name = model
        self._config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        )
        self.context: str = ""
        self._lock = threading.Lock()

    def set_context(self, text: str) -> None:
        with self._lock:
            self.context = (text or "").strip()

    def generate(
        self,
        question: str,
        retries: int = 2,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> str:
        with self._lock:
            ctx = self.context

        parts = []
        if ctx:
            parts.append(
                "INTERVIEW CONTEXT (use for tailored, role-specific answers):\n"
                + ctx
            )
        parts.append("TRANSCRIBED QUESTION / STATEMENT:\n" + question)
        prompt = "\n\n".join(parts)

        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            t0 = time.time()
            LOG.info(
                "gemini call attempt %d/%d (model=%s)",
                attempt, retries, self._model_name,
            )
            try:
                stream = self._client.models.generate_content_stream(
                    model=self._model_name,
                    contents=prompt,
                    config=self._config,
                )
                collected: list[str] = []
                first_at: Optional[float] = None
                for chunk in stream:
                    text = getattr(chunk, "text", None)
                    if not text:
                        continue
                    if first_at is None:
                        first_at = time.time() - t0
                        LOG.info("gemini first token at %.2fs", first_at)
                    collected.append(text)
                    if on_chunk is not None:
                        try:
                            on_chunk(text)
                        except Exception as cb_exc:  # noqa: BLE001
                            LOG.warning("on_chunk raised: %s", cb_exc)
                out = "".join(collected).strip()
                total = time.time() - t0
                if out:
                    LOG.info("gemini done in %.2fs (%d chars)", total, len(out))
                    return out
                LOG.warning("gemini returned empty response (%.2fs)", total)
                last_err = RuntimeError("empty response")
            except Exception as exc:  # noqa: BLE001
                elapsed = time.time() - t0
                LOG.error(
                    "gemini attempt %d failed after %.2fs: %s",
                    attempt, elapsed, exc,
                )
                last_err = exc
        raise last_err if last_err else RuntimeError("unknown Gemini error")