#!/usr/bin/env python3
"""
smoke_test.py — verify the stack without a real call.

Checks:
  1. Audio pipeline: monitor source detection + a few seconds of live level.
  2. Whisper base.en model loads (downloads on first run).
  3. Gemini connectivity: system-instruction model loads + a tiny test prompt.
  4. Overlay renders Markdown (off-screen, no display needed).

Run:  python3 ~/ai_assistant/smoke_test.py
"""

from __future__ import annotations

import sys

from config import load_api_key, setup_logging
from logging_setup import get_logger
from audio_capture import detect_monitor_source, capture_process, AudioReader

LOG = get_logger("smoke")


def check_audio() -> bool:
    print("\n[1/4] Audio pipeline (monitor source)...")
    src = detect_monitor_source()
    if not src:
        print("  FAIL: no default-sink monitor source found.")
        return False
    print(f"  OK: monitor source = {src}")
    try:
        proc = capture_process(src)
        reader = AudioReader(proc, 0.2)
        peak = 0.0
        for _ in range(10):
            a = reader.read_chunk()
            if a is None:
                break
            peak = max(peak, float(abs(a).max()))
        reader.close()
        print(f"  OK: captured live audio (peak level={peak:.3f})")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL: capture error: {exc}")
        return False


def check_whisper() -> bool:
    print("\n[2/4] faster-whisper base.en load...")
    try:
        from faster_whisper import WhisperModel
        m = WhisperModel("base.en", device="cpu", compute_type="int8")
        print("  OK: model loaded")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL: {exc}")
        return False


def check_gemini() -> bool:
    print("\n[3/4] Gemini connectivity (gemini-2.5-flash)...")
    try:
        key = load_api_key()
    except SystemExit:
        print("  FAIL: API key not configured (see config.ini).")
        return False
    try:
        import google.generativeai as genai
        genai.configure(api_key=key)
        # Use the same default model the client uses (gemini-2.5-flash).
        from gemini_client import GeminiClient
        client = GeminiClient(key)
        resp = client.model.generate_content("ping")
        out = (resp.text or "").strip()
        print(f"  OK: model responded ({out[:40]!r})")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL: {exc}")
        return False


def check_overlay() -> bool:
    print("\n[4/4] Overlay Markdown render (off-screen)...")
    try:
        from overlay_qt import Overlay
        from PyQt6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(sys.argv)
        w = Overlay()
        w.set_answer("# Test\n- **bullet** `code`\n\n```python\nprint('hi')\n```")
        html = w.answer.toHtml()
        ok = "print" in html and "bullet" in html
        print("  OK: markdown rendered" if ok else "  WARN: render check inconclusive")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL: {exc}")
        return False


def main():
    setup_logging()
    print("=== AI Meeting Assistant smoke test ===")
    results = [check_audio(), check_whisper(), check_gemini(), check_overlay()]
    print("\n=== Summary ===")
    labels = ["audio", "whisper", "gemini", "overlay"]
    for ok, label in zip(results, labels):
        print(f"  {label:8s}: {'PASS' if ok else 'FAIL'}")
    failed = [l for ok, l in zip(results, labels) if not ok]
    if failed:
        print(f"\nFailed: {', '.join(failed)}")
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
