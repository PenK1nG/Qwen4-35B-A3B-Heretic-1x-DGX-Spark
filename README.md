# Qwen4-35B-A3B Uncensored Heretic v2 on one DGX Spark

**English** · [中文](README.zh-CN.md)

Serve [Qwen4-35B-A3B-Uncensored-Heretic-v2](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2)
from a single NVIDIA DGX Spark through an OpenAI-compatible API, at **120–500 tok/s decode** (mean 228 on four test
prompts) and **about 5,000–6,000 tok/s prefill**, with tool calling and thinking.

- **Engine:** [Hibana](https://github.com/sharar-project/hibana) (GB10-specific CUDA kernels), the
  [prestonlogan fork](https://github.com/prestonlogan/hibana) at a pinned commit.
- **Drafting:** RadixArk's DFlash2 draft model (up to 12 tokens a step) plus n-gram drafts.
- **Weights:** NVFP4, built on your Spark by putting the Heretic edit into
  [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4), taken from
  **ModelScope** ([Hugging Face is the alternative](#where-the-base-checkpoint-comes-from), not verified). Only the
  ~4.4 GB of tensors Heretic changed are downloaded from its 70 GB BF16 repository on Hugging Face.
- **Also here:** the simpler [llama.cpp route](#the-simpler-route-llamacpp) for the original GGUF (~106 tok/s mean).

No model weights are stored in this repository, and nothing needs root.

## Performance

One Spark, one request at a time. Decode in tok/s, temperature 0, 700 tokens per prompt ([`tools/bench.py`](tools/bench.py)):

| Prompt | llama.cpp (GGUF Q4_K_XL, MTP + n-gram) | **Hibana, NVFP4 (these scripts)** |
| --- | --- | --- |
| Write code | 85 | **161** |
| Rename in a file (mostly repeats the input) | 180 | **501** |
| Essay, English | 79 | **121** |
| Long answer, Chinese | 79 | **128** |
| Mean | 106 | **228** |

The mean is pulled up by the rename prompt, which is the best case for drafting and moves between runs (450–530); a
rebuild from scratch with these scripts gave means of 214 and 236. Over 1,500 tokens, wall clock for the whole request:
code 166 / Chinese 131–132 at temperature 0, and 139–156 / 110–121 at temperature 0.7.

| Cold prefill, prompt tokens | 2,042 | 7,564 | 29,873 | 101,406 |
| --- | --- | --- | --- | --- |
| Time to first token | 0.41 s | 1.23 s | 5.0 s | 17.4 s |
| tok/s | 4,966 | 6,174 | 5,978 | 5,817 |

llama.cpp's prefill was ~2,700 tok/s in `llama-bench` (ubatch 2048). The first long prompt after a start is slower once
(8,006 tokens took 6.1 s). Every run, the llama.cpp settings sweep and a 3-bit speed probe are in
[docs/results.md](docs/results.md).

## Requirements

- **One DGX Spark** (or another GB10 system with 128 GB unified memory), DGX OS with CUDA 13 under `/usr/local/cuda`
  (measured: driver 580.178.04, Python 3.12).
- **Nothing else large on it.** After loading, the server holds about 65 GB of GPU memory, and CPU and GPU share one pool.
- **Disk:** about 80 GB under `~/qwen4-spark` (base checkpoint 47 GB, rewritten shards 15 GB, changed tensors 5 GB,
  venv and kernels).
- **Downloads:** ~47 GB base, ~4.4 GB changed tensors, ~0.8 GB draft model, a few GB of Python packages.
- `git`, `python3` with `venv`, access to ModelScope, Hugging Face and GitHub (mirrors work, see
  [troubleshooting](#troubleshooting)).

## Quick start

```bash
git clone https://github.com/PenK1nG/Qwen4-35B-A3B-Heretic-1x-DGX-Spark.git
cd Qwen4-35B-A3B-Heretic-1x-DGX-Spark

./scripts/install.sh           # engine at a pinned commit, venv with pinned packages
./scripts/download.sh          # base checkpoint, draft model, the changed Heretic tensors
./scripts/convert.sh           # build the NVFP4 Heretic checkpoint and check its SHA-256
./scripts/prebuild_kernels.sh  # compile the MoE kernels while the model is not loaded (about 5 minutes)
./scripts/start.sh             # returns when the API answers (first time about 8 minutes)
python3 tools/verify.py        # speed, prefill, an exact-edit test, a tool call
```

Then any OpenAI client works with `base_url = "http://127.0.0.1:18080/v1"` and model `qwen4-35b-heretic`:

```bash
curl http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-heretic",
  "messages": [{"role": "user", "content": "Write a haiku about unified memory."}],
  "max_tokens": 800
}'
```

The model thinks before it answers, so give replies enough `max_tokens`.

```bash
./scripts/stop.sh                        # stop the server and free the GPU
./scripts/start.sh                       # start again (about 2-3 minutes after the first)
tail -f ~/qwen4-spark/logs/server.log
```

The server does not start by itself after a reboot.

### Reaching it from another computer

The API listens on loopback only and has **no authentication**. Use an SSH tunnel:

```bash
ssh -N -L 18080:127.0.0.1:18080 you@your-spark
```

`HOST=0.0.0.0 ./scripts/start.sh` exposes it to the network; do that only on a network you trust.

## What the steps do

**`install.sh`** clones Hibana at commit `4073e1f` and installs [`requirements.txt`](requirements.txt), the exact versions
measured, with `--no-deps`: torch 2.13 declares `triton==3.7.1` while Hibana pins 3.8.0, so a resolver refuses the set.
Hibana compiles CUDA kernels against Python's headers; if the system has none, the script unpacks them without root.

**`download.sh`** fetches the base checkpoint and draft model from ModelScope, pinned by commit and checked against the
SHA-256 of every file ([`data/modelscope.json`](data/modelscope.json)). Then
[`fetch_heretic.py`](scripts/fetch_heretic.py) reads only the changed byte ranges of the Heretic BF16 repository on
Hugging Face and checks each result's SHA-256. Everything resumes if interrupted.

**`convert.sh`** runs [`convert_nvfp4.py`](scripts/convert_nvfp4.py):

- Heretic v2 changes 35 dense tensors and, in each of layers 18–31, 128 of the 256 experts' down projections
  (a different 128 in each layer). [`data/heretic-delta.json`](data/heretic-delta.json) lists them.
- The dense tensors are BF16 in the NVFP4 checkpoint too, so they are copied.
- The 1,792 experts are re-quantized to NVFP4, picking each 16-weight block scale for the least squared error.
- Everything else is the base checkpoint byte for byte (unchanged shards are hard links).
- At the end every shard is compared with [`data/checkpoint.sha256`](data/checkpoint.sha256).

To check the quantizer itself, `./scripts/convert.sh --validate` re-quantizes experts Heretic left alone and compares them
with RadixArk's bytes (measured: same tensor scale, cosine to the BF16 weights 0.997 against 0.996 for the official bytes).

**`prebuild_kernels.sh`** compiles flashinfer's 96 fused-MoE kernel files. Left to the first server start they compile
beside ~60 GB of weights, one compiler per core at 3–5 GB each, and the Spark runs out of memory.

**`start.sh`** points Hibana's model cache at the converted directory (Hibana loads by repository id and revision, so the
API's `root` field still names RadixArk), drops the page cache, runs a memory watchdog while loading, and waits for
`/health`. Hibana's own smaller kernels compile on the first start.

## Where the base checkpoint comes from

**ModelScope (default).** What every Hibana number here was measured with: `RadixArk/Qwen4-35B-A3B-NVFP4` at commit
`a2dcfef2` and `RadixArk/Qwen4-35B-A3B-Dflash2` at `a8af1e1f`.

**Hugging Face (alternative, not verified).**

```bash
BASE_SOURCE=huggingface ./scripts/download.sh
```

These scripts have **not** been run end to end on that copy. What was compared (base revision `7d83fac3`): the draft
model is the same file; shards 1-9 of the base are identical; shards 10-11 differ, and in the tensors sampled only the
`mtp.*` ones (the checkpoint's built-in MTP layer, which this setup does not use). So expect `convert.sh` to report
9 of 11 checksums matching.

## Settings

Everything large goes under `WORK` (default `~/qwen4-spark`); removing that directory removes the installation.

| Variable | Default | |
| --- | --- | --- |
| `WORK` | `~/qwen4-spark` | weights, venv, engine, kernel caches, logs |
| `HOST`, `PORT` | `127.0.0.1`, `18080` | where the API listens |
| `BASE_SOURCE` | `modelscope` | where the base checkpoint and draft come from; `huggingface` is not verified |
| `HF_ENDPOINT` | `https://huggingface.co` | a Hugging Face mirror (for the changed tensors) |
| `PIP_ARGS` | PyTorch's cu130 index | replaces pip's extra index, e.g. a mirror or `--no-index --find-links DIR` |
| `HIBANA_URL` | the fork on GitHub | a local clone or git bundle of it |
| `MAX_JOBS` | up to 12 (prebuild), 4 (start) | compilers at once, 3–5 GB each |

Engine settings are in [`config/hibana.env`](config/hibana.env); a variable set in the shell overrides the file.

| Setting | Value | |
| --- | --- | --- |
| `HIBANA_KV_POOL_TOKENS` | 300000 | context cache shared by all requests (one request: up to 262,144) |
| `HIBANA_HOST_FLOOR_GIB` | 10 | memory left to the rest of the system |
| `HIBANA_SPEC` | 12 | longest draft per step |
| `HIBANA_VISION` | 0 | image input is off, and has not been tried |
| `HIBANA_MAX_BATCH` | 4 (default) | requests at once; **below 3 the server cannot start** |

## The simpler route: llama.cpp

[`llamacpp/serve.sh`](llamacpp/serve.sh) serves the original
[GGUF](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF) (`UD-Q4_K_XL`) without conversion:
106 tok/s mean, against 58 without any drafting. What helped was `--spec-type ngram-mod,draft-mtp` with
`--spec-draft-n-max 2`; longer drafts and the DFlash2 draft were slower there, and engine switches changed nothing
([numbers](docs/results.md#llamacpp-speculative-decoding-settings)).

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Memory runs out, or SSH drops, during the first start | kernels compiling beside the model: `./scripts/stop.sh`, `./scripts/prebuild_kernels.sh`, then start |
| `draft request capacity exceeded` at start | `HIBANA_MAX_BATCH` below 3: the warm-up holds three requests |
| A start hangs at compiling after a killed build | a lock file was left behind: delete `~/qwen4-spark/torch_ext/**/*.lock` |
| `Python.h` missing and `apt-get download` fails | stale apt index: `sudo apt update`, or fetch `libpython3.12-dev_*_arm64.deb` from ports.ubuntu.com and `dpkg -x it.deb ~/qwen4-spark/pyhdr` |
| Hugging Face slow or unreachable | `HF_ENDPOINT=https://hf-mirror.com ./scripts/download.sh` (add `HF_HUB_DISABLE_XET=1` with `BASE_SOURCE=huggingface`) |
| GitHub unreachable from the Spark | `git bundle create hibana.bundle --all` elsewhere, then `HIBANA_URL=/path/hibana.bundle ./scripts/install.sh` |
| Out of memory with page cache full | `~/qwen4-spark/venv/bin/python scripts/evict.py ~/qwen4-spark` |

## Limits: what has not been checked

- **Parts of the install path.** The from-scratch test installed packages from a local wheel cache (`PIP_ARGS`) and
  cloned Hibana from a git bundle, because that Spark could not reach GitHub; the default online install was not run.
  `fetch_modelscope.py` checked base shards already on disk and downloaded only the small files; the large shards
  themselves had come from ModelScope earlier. `llamacpp/serve.sh` carries the measured flags but was not run as committed.
- Long-running stability. Hibana is young (alpha) software.
- Several requests at once: all numbers are for one.
- Model quality: no perplexity or benchmark scores for the NVFP4 build. Checked were an exact-edit test, a tool call,
  and the quantizer comparison above.
- Image input.
- **3-bit experts.** Hibana can serve 3-bit expert copies; a probe was 15–40% faster, but with the *original* model's
  experts, so without part of the Heretic edit. These scripts do not set it up.

## Responsible use

Heretic removes the model's refusals. You are responsible for what you do with it and for following the law where you
are. Do not expose the API without authentication.

## License and credits

Scripts and documentation: [Apache-2.0](LICENSE). Model weights and engine are not included and keep their own licenses
([NOTICE](NOTICE)).

- [Qwen team](https://huggingface.co/Qwen): Qwen4-35B-A3B
- [OS-Software](https://huggingface.co/OS-Software): the Heretic v2 edit
- [RadixArk](https://huggingface.co/RadixArk): the NVFP4 checkpoint and the DFlash2 draft
- [sharar-project/hibana](https://github.com/sharar-project/hibana) and [prestonlogan](https://github.com/prestonlogan):
  the engine, and the [single-Spark recipe](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) the settings
  come from
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Unsloth](https://huggingface.co/unsloth) (the GGUF base and MTP draft)
- [MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks), whose recipe layout this follows
