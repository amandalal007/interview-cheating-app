# AI Meeting Assistant — Live Notes Overlay

A privacy-first desktop companion for interviews and meetings.
Transcribes system audio locally with Whisper and streams concise AI
answers into a translucent always-on-top overlay.

## Features

- **Privacy by design** — captures monitor audio, never the mic
- **Local VAD** — silero-vad JIT (`models/silero_vad.jit`)
- **Live transcription** — faster-whisper (`small.en`, int8 CPU)
- **Streaming answers** — Gemini 3.5 Flash-Lite via `google-genai`
- **Scrollback overlay** — PyQt6 borderless always-on-top
- **Launcher** — `aiassist` toggles start/stop

## Setup

    git clone https://github.com/amandalal007/interview-cheating-app.git
    cd interview-cheating-app
    uv venv --python 3.12 .venv && source .venv/bin/activate
    uv pip install -r requirements.txt
    ./start.sh

## Files

- `config.py` — API key + paths
- `audio_capture.py` — monitor capture
- `pipeline.py` — VAD → Whisper → callback
- `gemini_client.py` — Gemini streaming
- `overlay_qt.py` — PyQt6 overlay
- `tray_icon.py` — tray controls
- `main.py` — entry point

## License
MIT
