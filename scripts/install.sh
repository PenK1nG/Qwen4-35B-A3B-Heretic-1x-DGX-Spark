#!/bin/bash
# Engine: Hibana at a pinned commit, in its own venv with the exact versions the numbers in README were measured on.
set -euo pipefail
. "$(dirname "$0")/env.sh"

[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "nvcc not found under $CUDA_HOME (DGX OS ships CUDA 13 there)"; exit 1; }
mkdir -p "$WORK"

if [ ! -d "$HIBANA_DIR/.git" ]; then git clone "$HIBANA_URL" "$HIBANA_DIR"; fi
git -C "$HIBANA_DIR" checkout -q "$HIBANA_REV"
# this repository's kernel changes (docs/kernels.md). KERNEL_PATCH=0 keeps the stock engine; to take the patch out of
# a tree that has it:  git -C "$HIBANA_DIR" apply -R "$REPO/patches/hibana-kernels.patch"
if [ "${KERNEL_PATCH:-1}" = 1 ]; then
  if git -C "$HIBANA_DIR" apply --reverse --check "$REPO/patches/hibana-kernels.patch" 2>/dev/null; then
    echo "kernel patch already applied"
  else
    git -C "$HIBANA_DIR" apply "$REPO/patches/hibana-kernels.patch"
  fi
fi

[ -d "$VENV" ] || python3 -m venv "$VENV"
# --no-deps: torch 2.13 declares triton==3.7.1 while Hibana pins 3.8.0, so a dependency resolver refuses the set.
# PIP_ARGS replaces the extra index, e.g. PIP_ARGS="--no-index --find-links /path/to/wheels"
"$VENV/bin/pip" install --no-deps ${PIP_ARGS:---extra-index-url https://download.pytorch.org/whl/cu130} \
  -r "$REPO/requirements.txt"
"$VENV/bin/pip" install --no-deps --no-index --no-build-isolation -e "$HIBANA_DIR"

# Hibana compiles CUDA kernels against Python's headers
inc=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
if [ ! -f "$inc/Python.h" ] && [ ! -d "$WORK/pyhdr" ]; then
  ver=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
  tmp=$(mktemp -d)
  if (cd "$tmp" && apt-get download "libpython$ver-dev"); then
    dpkg -x "$tmp"/libpython*.deb "$WORK/pyhdr"
    echo "Python headers unpacked to $WORK/pyhdr (no root needed)"
  else
    echo "Python headers are missing. Either:  sudo apt install python$ver-dev"
    echo "or, without root (also when the apt index is stale), fetch libpython$ver-dev_*_arm64.deb from"
    echo "  https://ports.ubuntu.com/ubuntu-ports/pool/main/p/python$ver/"
    echo "and run:  dpkg -x <file>.deb $WORK/pyhdr   then run this script again."
    exit 1
  fi
  rm -rf "$tmp"
fi

"$VENV/bin/python" -c 'import torch; assert torch.cuda.is_available(); print("torch", torch.__version__, torch.cuda.get_device_name())'
echo INSTALL_OK
