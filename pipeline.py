#!/usr/bin/env python3
"""
pipeline.py — speech detection (silero-vad) + faster-whisper, event-driven.

Flow: read 100ms chunks from AudioReader -> feed silero-vad -> when speech
starts, accumulate audio -> after >=SILENCE_SECONDS of silence, finalize the
buffered speech, run Whisper, and invoke on_transcript(text). No polling.

Latency optimizations (vs. the previous version):
  • beam_size=1 (greedy) — the single biggest Whisper speed win
  • condition_on_previous_text=False — avoids context carry-over stalls
  • cpu_threads pinned to physical cores — avoids scheduler thrash
  • warm-up transcription after load — kills the first-utterance cold start
  • SILENCE_SECONDS lowered 1.5 → 0.8 — finalize utterances sooner
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np

from audio_capture import AudioReader, detect_monitor_source, capture_process
from logging_setup import get_logger

SAMPLE_RATE = 16000
VAD_THRESHOLD = 0.3
SILENCE_SECONDS = 1       # was 1.5 — tradeoff: bump to 1.0 if cut-offs occur
MAX_BUFFER_SECONDS = 30.0
MIN_SPEECH_SECONDS = 0.3
MIN_UTTERANCE_SECONDS = 0.6
LEVEL_LOG_SECONDS = 2.0


def _physical_cores() -> int:
    """Physical core count for cpu_threads (HT oversubscription hurts Whisper)."""
    try:
        import psutil
        return psutil.cpu_count(logical=False) or os.cpu_count() or 4
    except Exception:
        return max(1, (os.cpu_count() or 4) // 2)


class Pipeline:
    def __init__(self, on_transcript, on_error=None, whisper_model="small.en"):
        self.on_transcript = on_transcript
        self.on_error = on_error or (lambda *a, **k: None)
        self.on_level = None
        self.whisper_model = whisper_model
        self._log = get_logger("pipeline")
        self._stop = threading.Event()
        self._pause = threading.Event()
        self.thread: threading.Thread | None = None
        self._whisper = None
        self._vad = None

    def _load_models(self):
        from faster_whisper import WhisperModel
        import torch

        threads = _physical_cores()
        self._log.info(
            "loading faster-whisper %s (cpu_threads=%d) ...",
            self.whisper_model, threads,
        )
        self._whisper = WhisperModel(
            self.whisper_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=threads,
        )

        self._log.info("loading silero-vad (local JIT) ...")
        jit_path = os.path.join(os.path.dirname(__file__), "models", "silero_vad.jit")
        if not os.path.exists(jit_path):
            self._log.error("missing %s — run the setup step that bundles it", jit_path)
            raise FileNotFoundError(jit_path)
        self._vad = torch.jit.load(jit_path).to("cpu").eval()
        self._log.info("models ready")

        # Warm-up decode: pay the first-decode cost now, not on the first utterance.
        try:
            warm = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
            self._whisper.transcribe(
                warm,
                language="en",
                beam_size=1,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            self._log.info("whisper warmed up")
        except Exception as exc:  # noqa: BLE001
            self._log.warning("warm-up failed (non-fatal): %s", exc)

    @staticmethod
    def _vad_prob(vad, chunk: np.ndarray) -> float:
        import torch
        c = chunk.astype(np.float32, copy=True)
        peak = float(np.abs(c).max())
        if peak > 0.005:
            c = c / (peak + 1e-9) * 0.9
        with torch.no_grad():
            t = torch.from_numpy(c).unsqueeze(0)
            return float(vad(t, SAMPLE_RATE).item())

    def start(self):
        self._stop.clear()
        self._pause.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self._stop.set()

    def set_paused(self, paused: bool):
        if paused:
            self._pause.set()
        else:
            self._pause.clear()

    def _run(self):
        try:
            self._load_models()
        except Exception as exc:  # noqa: BLE001
            self._log.error("model load failed: %s", exc)
            self.on_error("model_load", exc)
            return

        source = detect_monitor_source()
        if not source:
            self._log.error("no monitor source")
            self.on_error("no_source", RuntimeError("no monitor source"))
            return

        proc = capture_process(source)
        reader = AudioReader(proc, chunk_seconds=0.1)
        self._log.info("capturing from %s", source)

        vad_window = 512
        speech_buf = []
        silence_samples = 0
        speech_samples = 0
        in_speech = False
        last_log = 0.0
        win_peak = 0.0
        win_max_vad = 0.0

        while not self._stop.is_set():
            if self._pause.is_set():
                time.sleep(0.1)
                continue
            chunk = reader.read_chunk()
            if chunk is None:
                break

            cpeak = float(np.abs(chunk).max())
            win_peak = max(win_peak, cpeak)

            speech_now = False
            for i in range(0, len(chunk), vad_window):
                sub = chunk[i:i + vad_window]
                if sub.shape[0] < vad_window:
                    continue
                vp = self._vad_prob(self._vad, sub)
                win_max_vad = max(win_max_vad, vp)
                if vp >= VAD_THRESHOLD:
                    speech_now = True
                    break

            if speech_now:
                in_speech = True
                silence_samples = 0
                speech_samples += len(chunk)
                speech_buf.append(chunk)
            elif in_speech:
                silence_samples += len(chunk)
                speech_buf.append(chunk)
                if silence_samples >= int(SILENCE_SECONDS * SAMPLE_RATE):
                    self._finalize(speech_buf, speech_samples)
                    speech_buf = []
                    in_speech = False
                    silence_samples = 0
                    speech_samples = 0

            if in_speech and sum(len(c) for c in speech_buf) > int(MAX_BUFFER_SECONDS * SAMPLE_RATE):
                self._finalize(speech_buf, speech_samples)
                speech_buf = []
                in_speech = False
                silence_samples = 0
                speech_samples = 0

            now = time.time()
            if now - last_log >= LEVEL_LOG_SECONDS:
                last_log = now
                self._log.info(
                    "level peak=%.4f max_vad=%.3f in_speech=%s",
                    win_peak, win_max_vad, in_speech,
                )
                if self.on_level:
                    self.on_level(win_peak, win_max_vad)
                win_peak = 0.0
                win_max_vad = 0.0

        reader.close()
        self._log.info("pipeline stopped")

    def _finalize(self, buf, speech_samples=None):
        audio = np.concatenate(buf) if buf else np.array([], dtype=np.float32)
        if audio.shape[0] < int(MIN_SPEECH_SECONDS * SAMPLE_RATE):
            return
        if speech_samples is not None and speech_samples < int(MIN_UTTERANCE_SECONDS * SAMPLE_RATE):
            self._log.info(
                "skipped short utterance (%.2fs speech < %.2fs)",
                speech_samples / SAMPLE_RATE, MIN_UTTERANCE_SECONDS,
            )
            return
        peak = np.max(np.abs(audio))
        if peak > 1e-4:
            audio = (audio / peak * 0.95).astype(np.float32)
        try:
            segs, _ = self._whisper.transcribe(
                audio,
                language="en",
                beam_size=1,                       # was 5 — greedy is much faster
                condition_on_previous_text=False,  # no cross-utterance carry-over
                vad_filter=False,                  # already VAD-gated upstream
            )
            text = " ".join(s.text for s in segs).strip()
        except Exception as exc:  # noqa: BLE001
            self._log.error("whisper failed: %s", exc)
            self.on_error("whisper", exc)
            return
        if text and len(text.split()) >= 2:
            self._log.info("transcribed: %s", text[:120])
            self.on_transcript(text)
        elif text:
            self._log.info("skipped trivial transcript: %r", text)