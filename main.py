#!/usr/bin/env python3
"""
main.py — entry point launched by start.sh.

Wires together: config -> Gemini client -> Whisper/VAD pipeline -> PyQt6
overlay -> system tray. Starts only on manual launch; all clean teardown on Quit.

Streaming: answer chunks from gemini_client.generate(on_chunk=...) are marshalled
onto the GUI thread via QObject signals. The Gemini call runs synchronously on
the pipeline worker thread — this blocks the pipeline for ~1-2s during
generation, which is fine for sequential interview questions and avoids
google-genai's cross-thread hang.
"""

from __future__ import annotations

import sys

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication

from config import load_api_key, setup_logging
from logging_setup import get_logger
from gemini_client import GeminiClient
from pipeline import Pipeline
from overlay_qt import Overlay
from tray_icon import TrayIcon

LOG = get_logger("main")


class _Bridge(QObject):
    """Marshals streaming callbacks from worker threads onto the GUI thread."""
    transcript = pyqtSignal(str)   # begin a new answer bubble with this question
    chunk      = pyqtSignal(str)   # append partial text to the current bubble
    final      = pyqtSignal(str)   # finalize the current bubble with the full text
    error      = pyqtSignal(str)   # surface an error and log it


def main():
    setup_logging()
    api_key = load_api_key()
    LOG.info("starting AI meeting assistant")

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    gemini = GeminiClient(api_key)

    overlay = Overlay(on_context_change=gemini.set_context)
    overlay.set_status("Loading models…")
    overlay.resize(440, 360)
    overlay.show()

    bridge = _Bridge()

    streaming_supported = all(
        hasattr(overlay, m)
        for m in ("begin_answer", "append_answer_chunk", "finish_answer")
    )
    LOG.info("overlay streaming supported: %s", streaming_supported)

    if streaming_supported:
        bridge.transcript.connect(overlay.begin_answer)
        bridge.chunk.connect(overlay.append_answer_chunk)
        bridge.final.connect(overlay.finish_answer)

        def _on_stream_error(msg: str):
            LOG.error("gemini error: %s", msg)
            overlay.set_status(f"Gemini error — {msg}")
            overlay.show_error()

        bridge.error.connect(_on_stream_error)
    else:
        # Fallback path — accumulate and render once. Safe before overlay is patched.
        _buf = {"q": "", "parts": []}

        def _begin(q: str):
            _buf["q"] = q
            _buf["parts"].clear()
            overlay.set_status("Thinking…")

        def _chunk(p: str):
            _buf["parts"].append(p)

        def _final(full: str):
            overlay.add_qa(_buf["q"], full)
            overlay.set_status("Listening…")
            LOG.info("answer rendered (%d chars)", len(full))

        def _error(msg: str):
            LOG.error("gemini error: %s", msg)
            overlay.set_status("Gemini error — see log")
            overlay.show_error()

        bridge.transcript.connect(_begin)
        bridge.chunk.connect(_chunk)
        bridge.final.connect(_final)
        bridge.error.connect(_error)

    def on_transcript(text: str):
        # Synchronous — runs on the pipeline worker thread. Blocks for ~1-2s
        # during Gemini generation; safe and proven on this setup.
        if not isinstance(text, str):
            text = str(text)
        LOG.info("on_transcript: %r", text[:100])

        bridge.transcript.emit(text)

        try:
            answer = gemini.generate(
                text,
                on_chunk=lambda p: bridge.chunk.emit(p),
            )
            LOG.info("gemini answer: %d chars", len(answer or ""))
            bridge.final.emit(answer or "")
        except Exception as exc:  # noqa: BLE001
            LOG.error("gemini error: %s", exc)
            bridge.error.emit(str(exc))

    def on_error(kind: str, exc: Exception):
        LOG.error("pipeline error [%s]: %s", kind, exc)
        overlay.set_status(f"Error: {kind}")
        overlay.show_error()

    pipeline = Pipeline(on_transcript=on_transcript, on_error=on_error)
    pipeline.on_level = lambda peak, max_vad: (
        overlay.set_status("Listening…" if peak > 0.002 else "⚠ No audio on monitor")
    )
    pipeline.start()
    overlay.set_status("Listening…")

    state = {"paused": False, "overlay_visible": True}

    def toggle_overlay():
        state["overlay_visible"] = not state["overlay_visible"]
        overlay.setVisible(state["overlay_visible"])

    def quit_all():
        LOG.info("quit requested")
        pipeline.stop()
        overlay.hide()
        app.quit()

    tray = TrayIcon(
        app,
        overlay,
        callbacks={
            "start": lambda: (
                pipeline.set_paused(False),
                overlay.set_status("Listening…"),
            ),
            "pause": lambda paused: (
                pipeline.set_paused(paused),
                overlay.set_status("Paused" if paused else "Listening…"),
            ),
            "toggle_overlay": toggle_overlay,
            "toggle_ctx": overlay.toggle_context,
            "quit": quit_all,
        },
    )

    app.aboutToQuit.connect(lambda: pipeline.stop())
    sys.exit(app.exec())


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        LOG.exception("fatal: %s", exc)
        sys.exit(1)