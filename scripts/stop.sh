#!/bin/bash
. "$(dirname "$0")/env.sh"
pkill -u "$USER" -f "$VENV/bin/" || { echo "not running"; exit 0; }
for _ in $(seq 1 30); do pgrep -u "$USER" -f "$VENV/bin/" >/dev/null || break; sleep 2; done
echo stopped
