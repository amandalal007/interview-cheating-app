#!/usr/bin/env bash
#
# stop.sh — stop the assistant and clean up temp files.

set -u

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE_PATH="/tmp/ai_assistant_audio"
TRANSCRIPT_PATH="/tmp/transcription.txt"
ANSWER_PATH="/tmp/ai_answer.txt"
PIDS_FILE="/tmp/ai_assistant_pids"

echo "[stop] killing assistant components..."

if [ -f "$PIDS_FILE" ]; then
    while read -r pid; do
        [ -n "$pid" ] && kill "$pid" 2>/dev/null
    done < "$PIDS_FILE"
    rm -f "$PIDS_FILE"
fi

pkill -f "$DIR/main.py"         2>/dev/null
pkill -f "$DIR/pipeline.py"    2>/dev/null
pkill -f "parec.*ai_assistant" 2>/dev/null
pkill -f "pw-cat.*ai_assistant" 2>/dev/null

rm -f "$PIPE_PATH" "$TRANSCRIPT_PATH" "$ANSWER_PATH"
echo "[stop] done."
