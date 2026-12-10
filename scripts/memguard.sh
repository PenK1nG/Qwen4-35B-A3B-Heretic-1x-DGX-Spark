#!/bin/bash
# Runs while the server loads: keeps MemFree up by dropping our files from the page cache, and stops the server
# before the machine runs out of memory. start.sh ends it once the API answers.
. "$(dirname "$0")/env.sh"
while sleep 2; do
  read -r free avail < <(awk '/^MemFree:/{f=$2} /^MemAvailable:/{a=$2} END{printf "%d %d\n", f/1048576, a/1048576}' /proc/meminfo)
  [ "$free" -lt 6 ] && "$VENV/bin/python" "$REPO/scripts/evict.py" "$WORK"
  if [ "$avail" -lt 8 ]; then
    echo "$(date +%T) low memory (${avail} GiB available): stopping the server"
    pkill -u "$USER" -f "$VENV/bin/"
    pkill -u "$USER" -x cicc   # CUDA compilers a kernel build may have left running
    exit 1
  fi
done
