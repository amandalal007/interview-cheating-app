#!/usr/bin/env python3
"""
overlay.py — borderless, always-on-top teleprompter window.

Reads /tmp/ai_answer.txt and /tmp/transcription.txt and displays them in a
small floating window: green text on black, pinned bottom-right, no title bar.
Pure Tkinter (X11). Show it only on YOUR screen — it is not part of any
application-specific screen share, so it stays private during calls.
"""

import os

import tkinter as tk

ANSWER_PATH = "/tmp/ai_answer.txt"
TRANSCRIPT_PATH = "/tmp/transcription.txt"
GEOMETRY = "+1300+600"
REFRESH_MS = 700


class Overlay:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.overrideredirect(True)          # borderless / no title bar
        root.wm_attributes("-topmost", True) # always on top
        root.geometry(GEOMETRY)
        root.configure(bg="black")

        # Frame for padding
        frame = tk.Frame(root, bg="black", padx=12, pady=10)
        frame.pack(fill="both", expand=True)

        self.answer = tk.Label(
            frame, text="(waiting for assistant…)",
            fg="#39FF14", bg="black", justify="left",
            anchor="nw", wraplength=420,
            font=("DejaVu Sans Mono", 13),
        )
        self.answer.pack(fill="both", expand=True)

        self.transcript = tk.Label(
            frame, text="", fg="#00C957", bg="black", justify="left",
            anchor="nw", wraplength=420,
            font=("DejaVu Sans Mono", 10),
        )
        self.transcript.pack(fill="x", side="bottom")

        self._last_answer = None
        self._last_transcript = None
        self.refresh()

    def _read(self, path: str) -> str:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return fh.read().strip()
        except FileNotFoundError:
            return ""

    def refresh(self):
        ans = self._read(ANSWER_PATH)
        trn = self._read(TRANSCRIPT_PATH)

        # Show only the last couple of transcript lines as context.
        trn_tail = ""
        if trn:
            lines = [l for l in trn.splitlines() if l.strip()]
            trn_tail = "\n".join(lines[-3:])

        if ans != self._last_answer:
            self.answer.config(text=ans if ans else "(waiting for assistant…)")
            self._last_answer = ans
        if trn_tail != self._last_transcript:
            self.transcript.config(text=trn_tail)
            self._last_transcript = trn_tail

        self.root.after(REFRESH_MS, self.refresh)


def main():
    root = tk.Tk()
    Overlay(root)
    root.mainloop()


if __name__ == "__main__":
    main()
