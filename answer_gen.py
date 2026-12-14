#!/usr/bin/env python3
"""
answer_gen.py — turn the live transcript into concise assistant notes.

Polls /tmp/transcription.txt. When new content appears, it sends the most
recent chunk of conversation to Google Gemini (gemini-1.5-flash) and writes
a concise, helpful note/reply to /tmp/ai_answer.txt.

Set GEMINI_API_KEY in your environment before starting.
"""

import os
import sys
import time

TRANSCRIPT_PATH = "/tmp/transcription.txt"
ANSWER_PATH = "/tmp/ai_answer.txt"
POLL_INTERVAL = 4.0          # seconds between checks
TRIGGER_NEW_CHARS = 120      # only call Gemini after this much new text
MAX_CONTEXT_CHARS = 4000     # cap what we send to the model


def log(msg: str) -> None:
    print(f"[answer_gen] {msg}", flush=True)


def build_prompt(recent_text: str) -> str:
    return (
        "You are a private, real-time meeting assistant for the user wearing "
        "headphones. The text below is a live transcript of the OTHER person "
        "on a video call (their spoken words). The user cannot always take "
        "notes while presenting.\n\n"
        "Produce a SHORT, concise, helpful note or suggested response "
        "(max ~3 bullets or 2 sentences). Focus on: action items, key facts, "
        "questions the user should consider answering, or a crisp suggested "
        "reply. Do NOT narrate. Be direct and useful.\n\n"
        "Recent transcript:\n" + recent_text
    )


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        log("ERROR: GEMINI_API_KEY is not set. Export it before running start.sh.")
        sys.exit(1)

    try:
        import google.generativeai as genai
    except ImportError:
        log("ERROR: google-generativeai not installed.")
        sys.exit(1)

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")
    log("Gemini configured (gemini-1.5-flash)")

    last_len = 0
    last_call_len = 0

    while True:
        try:
            with open(TRANSCRIPT_PATH, "r", encoding="utf-8") as fh:
                full = fh.read()
        except FileNotFoundError:
            time.sleep(POLL_INTERVAL)
            continue

        cur_len = len(full)
        if cur_len == last_len:
            time.sleep(POLL_INTERVAL)
            continue

        # New text arrived.
        new_chars = cur_len - last_call_len
        last_len = cur_len

        if new_chars < TRIGGER_NEW_CHARS:
            # Not enough new material yet; just bump the displayed answer
            # timestamp is not needed. Keep waiting.
            time.sleep(POLL_INTERVAL)
            continue

        # Take the tail of the transcript as context.
        context = full[-MAX_CONTEXT_CHARS:] if len(full) > MAX_CONTEXT_CHARS else full
        last_call_len = cur_len

        try:
            resp = model.generate_content(build_prompt(context))
            answer = (resp.text or "").strip()
        except Exception as exc:  # noqa: BLE001
            log(f"Gemini call failed: {exc}")
            answer = ""

        if answer:
            with open(ANSWER_PATH, "w", encoding="utf-8") as out:
                out.write(answer + "\n")
            log(f"answer updated ({len(answer)} chars)")

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("interrupted")
    except Exception as exc:  # noqa: BLE001
        log(f"FATAL: {exc}")
        sys.exit(1)
