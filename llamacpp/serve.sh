#!/bin/bash
# The simpler route: the original GGUF on llama.cpp, no conversion. ~106 tok/s mean on tools/bench.py.
#
# Build (commit measured: 0bc838c75ca2daedab8791077f954a0b8eff0c15):
#   git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 0bc838c7
#   cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
# Files, all in $MODELS:
#   OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF : both parts of the UD-Q4_K_XL quant
#   unsloth/Qwen4-35B-A3B-GGUF                           : MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf (the draft)
set -euo pipefail
MODELS=${MODELS:?set MODELS to the directory holding the GGUF files}
LLAMA=${LLAMA:-llama-server}

exec "$LLAMA" \
  -m "$MODELS/Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-Q4_K_XL-00001-of-00002.gguf" \
  -ngl 99 -fa on -lm none -c 131072 -np 1 -b 4096 -ub 2048 --jinja \
  -md "$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf" -ngld 99 \
  --spec-type ngram-mod,draft-mtp --spec-draft-n-max 2 --spec-ngram-mod-n-match 16 \
  --alias qwen4-35b-heretic --host "${HOST:-127.0.0.1}" --port "${PORT:-18080}"
