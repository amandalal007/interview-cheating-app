#!/usr/bin/env python3
"""
audio_capture.py — capture the default sink monitor via PipeWire/pw-cat.

We capture system OUTPUT (the remote party's voice) from the monitor of the
default sink. The user's own microphone is never routed through the speakers,
so there is no feedback loop and the user's own speech is not transcribed.

Output is raw float32 mono @ SAMPLE_RATE on stdout, meant to be piped into the
VAD/Whisper pipeline. No audio is ever written to disk — everything is in-memory.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np

SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = np.float32


def detect_monitor_source() -> str | None:
    """Return '<default-sink>.monitor' if it exists, else None."""
    try:
        out = subprocess.run(
            ["pactl", "get-default-sink"],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    sink = out.stdout.strip()
    source = f"{sink}.monitor"
    # Confirm the monitor source is actually present.
    try:
        lst = subprocess.run(
            ["pactl", "list", "short", "sources"],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:
        return None
    names = {line.split("\t")[1] for line in lst.stdout.splitlines() if line}
    return source if source in names else None


def capture_process(source: str) -> subprocess.Popen:
    """Spawn a capture process writing raw float32 mono @ SAMPLE_RATE to stdout.

    We prefer parec: on this PipeWire setup pw-cat's f32 output came through
    massively attenuated (~1e-11), while parec --format=float32le delivers
    correctly-scaled audio. parec talks to the pipewire-pulse layer and works
    reliably against the sink monitor. Falls back to pw-cat only if parec is
    missing. stderr is captured so failures surface instead of dying silently.
    """
    import shutil

    if shutil.which("parec") is not None:
        cmd = [
            "parec",
            "--device", source,
            "--format=float32le",
            "--rate", str(SAMPLE_RATE),
            "--channels", str(CHANNELS),
        ]
    else:
        cmd = [
            "pw-cat",
            "--record",
            "--format=f32",
            "--rate", str(SAMPLE_RATE),
            "--channels", str(CHANNELS),
            "--target", source,
            "--media-type", "Audio",
            "--media-category", "Capture",
            "-",
        ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class AudioReader:
    """Reads fixed-size float32 chunks from a capture subprocess stdout."""

    def __init__(self, proc: subprocess.Popen, chunk_seconds: float = 0.1):
        self.proc = proc
        self.frames = int(SAMPLE_RATE * chunk_seconds)
        self.bytes = self.frames * np.dtype(DTYPE).itemsize
        self._fh = proc.stdout

    def read_chunk(self) -> np.ndarray | None:
        raw = self._fh.read(self.bytes)
        if not raw:
            return None  # stream ended
        arr = np.frombuffer(raw, dtype=DTYPE)
        if arr.shape[0] < self.frames:
            arr = np.pad(arr, (0, self.frames - arr.shape[0]))
        return arr

    def close(self):
        try:
            self.proc.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    # Smoke test: print a few seconds of level stats.
    src = detect_monitor_source()
    print("monitor source:", src)
    if not src:
        print("no monitor source found")
        sys.exit(1)
    p = capture_process(src)
    r = AudioReader(p, 0.2)
    for _ in range(15):
        a = r.read_chunk()
        if a is None:
            break
        print("level:", round(float(np.abs(a).max()), 4))
    r.close()
