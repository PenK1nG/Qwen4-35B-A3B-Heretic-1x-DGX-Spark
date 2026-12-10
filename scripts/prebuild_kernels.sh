#!/bin/bash
# Compile flashinfer's fused-MoE kernels (96 CUDA files) BEFORE the model is loaded.
# Left to the first server start, they compile beside ~60 GB of weights with one compiler per core at 3-5 GB each,
# and the Spark runs out of memory.
set -euo pipefail
. "$(dirname "$0")/env.sh"
runtime_env

if pgrep -u "$USER" -f "$VENV/bin/hibana" >/dev/null; then echo "stop the server first: scripts/stop.sh"; exit 1; fi
avail=$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)
jobs=$(( (avail - 10) / 5 ))
[ "$jobs" -gt 12 ] && jobs=12
[ "$jobs" -lt 1 ] && { echo "only ${avail} GiB available: free some memory first"; exit 1; }
echo "compiling with $jobs jobs (${avail} GiB available)"
MAX_JOBS=${MAX_JOBS:-$jobs} "$VENV/bin/python" -c '
from flashinfer.fused_moe.core import get_cutlass_fused_moe_module
get_cutlass_fused_moe_module(backend="120")
print("PREBUILD_OK")'
