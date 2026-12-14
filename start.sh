#!/usr/bin/env bash
#
# start.sh — launch the AI meeting assistant (tray + overlay).
# Detaches and returns immediately; the tray icon controls the rest.
# Manual launch only; no auto-start, no systemd.

set -u

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE_PATH="/tmp/ai_assistant_audio"
TRANSCRIPT_PATH="/tmp/transcription.txt"
ANSWER_PATH="/tmp/ai_answer.txt"

echo "[start] cleaning up previous instances..."
pkill -f "$DIR/main.py"         2>/dev/null
pkill -f "$DIR/pipeline.py"    2>/dev/null
pkill -f "parec.*ai_assistant" 2>/dev/null
pkill -f "pw-cat.*ai_assistant" 2>/dev/null
sleep 1

# Remove stale temp files from old versions.
rm -f "$PIPE_PATH" "$TRANSCRIPT_PATH" "$ANSWER_PATH"

# Launch detached so this script (and the aiassist command) returns at once.
# stdout/stderr go to a log; real app logs already go to ~/.cache/ai_assistant/assistant.log.
PYTHON_BIN="${PYTHON_BIN:-python3}"
setsid "$PYTHON_BIN" "$DIR/main.py" >/tmp/ai_assistant_stdout.log 2>&1 </dev/null &
echo $! > /tmp/ai_assistant_pids

echo "[start] assistant launched (PID $(cat /tmp/ai_assistant_pids))."
echo "[start] look for the tray icon. Toggle again with: aiassist"
echo "[start] or quit from the tray / run: aiassist stop"
