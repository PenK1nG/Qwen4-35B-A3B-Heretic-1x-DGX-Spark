# Sourced by the other scripts. Every value can be overridden from the environment.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${WORK:-$HOME/qwen4-spark}          # everything large lives here: weights, venv, engine, caches, logs
VENV=$WORK/venv
HIBANA_DIR=$WORK/hibana
HIBANA_URL=${HIBANA_URL:-https://github.com/prestonlogan/hibana.git}
HIBANA_REV=4073e1ff7abb5bf0632420f66b09fe9a9e75f5a0
# where download.sh takes the base checkpoint and draft from: modelscope or huggingface
export BASE_SOURCE=${BASE_SOURCE:-modelscope}
# Hugging Face names and revisions: what Hibana's model cache expects, whatever the files came from
BASE_REPO=RadixArk/Qwen4-35B-A3B-NVFP4
BASE_REV=7d83fac3c8f038eebf69d6373e332853fb5001a7
DRAFT_REPO=RadixArk/Qwen4-35B-A3B-Dflash2
DRAFT_REV=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
HOST=${HOST:-127.0.0.1}                  # the API has no authentication: keep it on loopback
PORT=${PORT:-18080}
export HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}
export WORK

# Environment for compiling kernels and for serving (not for downloading: it turns the hub offline).
runtime_env() {
  export PATH=$VENV/bin:$CUDA_HOME/bin:$PATH CUDA_HOME
  export HF_HOME=$WORK/hfcache HIBANA_HF_CACHE=$WORK/hfcache HF_HUB_OFFLINE=1
  export TRITON_CACHE_DIR=$WORK/triton TORCH_EXTENSIONS_DIR=$WORK/torch_ext FLASHINFER_WORKSPACE_BASE=$WORK
  export HIBANA_CONFIG_FILE=${HIBANA_CONFIG_FILE:-$REPO/config/hibana.env}
  # Python headers unpacked by install.sh when the system has none
  if [ -d "$WORK/pyhdr/usr/include" ]; then
    export CPATH=$(ls -d "$WORK"/pyhdr/usr/include/python3.* | head -1):$WORK/pyhdr/usr/include
  fi
}
