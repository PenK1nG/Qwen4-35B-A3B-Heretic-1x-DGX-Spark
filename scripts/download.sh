#!/bin/bash
# Weights: the NVFP4 base checkpoint, the DFlash2 draft, and only the tensors Heretic changed.
# BASE_SOURCE=modelscope (default, what was measured) or huggingface (not verified, see README).
set -euo pipefail
. "$(dirname "$0")/env.sh"
PY=$VENV/bin/python

case $BASE_SOURCE in
  modelscope)
    "$PY" "$REPO/scripts/fetch_modelscope.py" base "$WORK/base-nvfp4"      # ~47 GB
    "$PY" "$REPO/scripts/fetch_modelscope.py" draft "$WORK/dflash2"        # ~0.8 GB
    ;;
  huggingface)
    echo "NOTE: the Hugging Face copy of the base checkpoint has not been run with these scripts"
    "$VENV/bin/hf" download "$BASE_REPO" --revision "$BASE_REV" --local-dir "$WORK/base-nvfp4"
    "$VENV/bin/hf" download "$DRAFT_REPO" --revision "$DRAFT_REV" --local-dir "$WORK/dflash2"
    ;;
  *)
    echo "BASE_SOURCE must be modelscope or huggingface"; exit 1
    ;;
esac
"$PY" "$REPO/scripts/fetch_heretic.py" "$WORK/delta"                       # ~4.4 GB of the 70 GB Hugging Face repo
echo DOWNLOAD_OK
