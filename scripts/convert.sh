#!/bin/bash
# Build the Heretic NVFP4 checkpoint with the venv's Python. Arguments go to convert_nvfp4.py.
set -euo pipefail
. "$(dirname "$0")/env.sh"
exec "$VENV/bin/python" "$REPO/scripts/convert_nvfp4.py" "$@"
