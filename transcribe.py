#!/usr/bin/env python3
"""
transcribe.py — real-time transcription of a PipeWire monitor sink.

Reads raw float32 mono audio from a named pipe (written by `parec`),
chunks it into 3-second windows, and runs faster-whisper on each chunk.
Append-only accumulation writes the full transcript to /tmp/transcription.txt.

This captures the *monitor of the default sink* (system output = the remote
party's voice). Your own microphone is never routed through the speakers,
so there is no feedback loop and your own speech is NOT transcribed.
"""

import os
import sys
import wave
import tempfile
import subprocess

import numpy as np
from faster_whisper import WhisperModel

PIPE_PATH = "/tmp/ai_assistant_audio"
TRANSCRIPT_PATH = "/tmp/transcription.txt"
SAMPLE_RATE = 16000
CHUNK_SECONDS = 3
DTYPE = np.float32


def log(msg: str) -> None:
    print(f"[transcribe] {msg}", flush=True)


def read_exact(fh, n_bytes: int) -> bytes:
    """Read exactly n_bytes from a pipe, blocking until available."""
    buf = b""
    while len(buf) < n_bytes:
        chunk = fh.read(n_bytes - len(buf))
        if not chunk:
            # Pipe closed (writer gone). Signal EOF to caller.
            if not buf:
                return b""
            break
        buf += chunk
    return buf


def transcribe() -> None:
    log("loading faster-whisper model base.en (this can take a few seconds)...")
    model = WhisperModel("base.en", device="cpu", compute_type="int8")
    log("model ready; waiting for audio on " + PIPE_PATH)

    # Append mode so the file grows as the conversation proceeds.
    with open(TRANSCRIPT_PATH, "a", encoding="utf-8") as out_f:
        # Open the pipe for binary reads. Blocks until a writer connects.
        try:
            pipe_fh = open(PIPE_PATH, "rb")
        except OSError as exc:
            log(f"ERROR: cannot open audio pipe {PIPE_PATH}: {exc}")
            sys.exit(1)

        frames_per_chunk = SAMPLE_RATE * CHUNK_SECONDS
        bytes_per_chunk = frames_per_chunk * np.dtype(DTYPE).itemsize

        with pipe_fh:
            while True:
                data = read_exact(pipe_fh, bytes_per_chunk)
                if not data:
                    log("audio pipe closed; exiting")
                    break

                audio = np.frombuffer(data, dtype=DTYPE)
                if audio.shape[0] < frames_per_chunk:
                    # Partial final chunk; pad so whisper gets a full window.
                    audio = np.pad(audio, (0, frames_per_chunk - audio.shape[0]))

                # Normalize a touch to avoid clipping artifacts.
                peak = np.max(np.abs(audio)) if audio.size else 0.0
                if peak > 1.0:
                    audio = audio / peak

                segments, _ = model.transcribe(
                    audio,
                    language="en",
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=500),
                )
                text = " ".join(seg.text for seg in segments).strip()
                if text:
                    line = text + "\n"
                    out_f.write(line)
                    out_f.flush()
                    log(f"transcribed: {text}")


if __name__ == "__main__":
    try:
        transcribe()
    except KeyboardInterrupt:
        log("interrupted")
    except Exception as exc:  # noqa: BLE001
        log(f"FATAL: {exc}")
        sys.exit(1)
