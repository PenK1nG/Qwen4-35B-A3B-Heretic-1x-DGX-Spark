# Qwen4-35B-A3B Uncensored Heretic v2 on one DGX Spark

**English** · [中文](README.zh-CN.md)

Serve [Qwen4-35B-A3B-Uncensored-Heretic-v2](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2)
from a single NVIDIA DGX Spark through an OpenAI-compatible API, at **89–283 tok/s decode for one request** (mean about
140 on four test prompts), **about 1,000 tok/s in total across 128 requests** and **6,500–7,000 tok/s prefill**, with
tool calling and thinking. The default configuration [does not trade accuracy for speed](#accuracy).

- **Engine:** [Hibana](https://github.com/sharar-project/hibana) (GB10-specific CUDA kernels), the
  [prestonlogan fork](https://github.com/prestonlogan/hibana) at a pinned commit.
- **Drafting:** RadixArk's DFlash2 draft model (up to 12 tokens a step) plus n-gram drafts.
- **Weights:** an NVFP4 checkpoint (its trunk run in FP8 by default), built on your Spark by putting the Heretic edit into
  [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4), taken from
  **ModelScope** ([Hugging Face is the alternative](#where-the-base-checkpoint-comes-from), not verified). Only the
  ~4.4 GB of tensors Heretic changed are downloaded from its 70 GB BF16 repository on Hugging Face.
- **Also here:** the simpler [llama.cpp route](#the-simpler-route-llamacpp) for the original GGUF (~106 tok/s mean).

No model weights are stored in this repository, and nothing needs root.

## Performance

One Spark, default configuration ([`config/hibana.env`](config/hibana.env)), engine with this repository's
[kernel changes](docs/kernels.md): indistinguishable from the checkpoint's own precision in the test under
[Accuracy](#accuracy).

**One request**, decode in tok/s, temperature 0, 700 tokens per prompt ([`tools/bench.py`](tools/bench.py)):

| Prompt | llama.cpp (GGUF Q4_K_XL) | **Hibana, default** | Hibana, [speed profile](#speed-profile) (loses accuracy) |
| --- | --- | --- | --- |
| Write code | 85 | **105** | 161 |
| Rename in a file (mostly repeats the input) | 180 | **267–283** | 501 |
| Essay, English | 79 | **94** | 121 |
| Long answer, Chinese | 79 | **89** | 128 |
| Mean | 106 | **139–143** | 228 |

The speed-profile column was measured on the stock engine. `bench.py` readings differ by several percent between
sessions; [compare engines only within one session](docs/results.md#hibana-with-the-kernel-changes-default-configuration).

Over 1,500 tokens, wall clock for the whole request (default): code 110 / Chinese 92 at temperature 0, and 110–121 /
92–93 at temperature 0.7. **Plain long answers decode slightly below 100 tok/s for a single request** on these prompts.
Over 36 mixed prompts (code, math, essays and 8 in Chinese, up to 384 tokens each) the average was 106 tok/s, and
100 for the Chinese ones ([draft depth runs](docs/results.md#draft-depth-over-36-prompts)).

**Concurrent requests**, default, 400 tokens each ([`tools/concurrency.py`](tools/concurrency.py)):

| Requests at once | 1 | 4 | 8 | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Total tok/s | 92 | 238 | 348 | 488 | 640 | 784 | **1,033** |
| Median per request | 94 | 63 | 47 | 34 | 22 | 14 | 9 |

Draft depth by batch size is what matters here: at 64 requests, 7 drafts a step give 512 tok/s and 3 give about 800.

| Cold prefill, prompt tokens | 2,045 | 7,564 | 29,873 | 101,408 |
| --- | --- | --- | --- | --- |
| Time to first token | 0.31 s | 1.07 s | 4.3 s | 15.6 s |
| tok/s | 6,505 | 7,081 | 6,908 | 6,480 |
| tok/s, stock engine, same requests | 6,387 | 6,546 | 6,404 | 6,112 |

Medians of repeated requests. The first long prompt after a start can take a second or two longer.

A repeated prefix is not computed again: a 27,001-token prompt took 4.0 s to its first token cold, and 0.10 s when sent
again with a different question (26,944 tokens came from the cache).

Every run is in [docs/results.md](docs/results.md).

## Accuracy

The reference is the converted checkpoint run as it is (BF16 trunk, NVFP4 experts, every routed expert evaluated). Each
configuration greedily generates 256 tokens for each of the engine's 28 frozen prompts, and the reference then scores
the generated tokens one by one:

| Configuration | Matches the reference's top token | NLL (lower is better) |
| --- | --- | --- |
| The reference itself (not 100%: scoring and generation round differently) | 92.12% | 0.243 |
| **Default**: FP8 trunk, full routing | **92.21%** | **0.249** |
| FP8 trunk, budgeted experts | 90.35% | 0.283 |
| NVFP4 trunk, full routing | 88.22% | 0.354 |
| Speed profile: NVFP4 trunk, budgeted experts | 88.46% | 0.354 |

Two caveats: the reference is **not** the original BF16 Heretic model, so the experts' own 4-bit quantization error is
outside this comparison; and it compares next-token distributions, not benchmark scores. Speculative decoding accepts a
drafted token only when it is the verify pass's own choice. That pass rounds a little differently at different draft
depths, so the same prompt can give slightly different text under different drafting settings.

### Speed profile

NVFP4 trunk and budgeted experts: 25-90% faster per request, at the cost in the last row above. Run `./scripts/stop.sh`,
then:

```bash
HIBANA_CONFIG_FILE=$PWD/config/hibana-speed.env ./scripts/start.sh
```

It serves up to 4 requests at once; it has not been measured at large batch sizes here.

## How far from the hardware limits

Measured on the Spark: 253 GB/s of GPU memory bandwidth; matrix multiply peaks of 81 TFLOPS (BF16) and 328 TFLOPS
(NVFP4 x NVFP4).

| | Measured | Estimated ceiling | Bound by |
| --- | --- | --- | --- |
| One request, no drafting | 61 tok/s | 86 (2.93 GB read per step) | memory bandwidth |
| 64 requests, no drafting | 560 tok/s | about 900 (about 18 GB per step, nearly all experts) | memory bandwidth |
| Prefill | 6,500–7,000 tok/s | about 10,000 (every kernel at its own floor) | the kernels, and moving intermediate results |

Decode runs at 60-70% of the bandwidth ceiling, and drafting lifts a single request above the no-drafting ceiling.
With drafting, a verify pass of 13 rows reads the weights of about 67 distinct experts in every layer (119 MB); the
expert multiply takes 561 µs against 470 µs for that read alone, so the kernels have little left to give there.
Prefill is about 1.4× from its ceiling by our estimate. The GPU is busy 99% of an 8,192-token prefill, so the engine's
dispatch costs next to nothing; trunk matrix multiplies already run at the chip's FP8 rate, and much of the
hyper-connection and expert time is moving intermediate results at close to memory bandwidth
([by kernel](docs/kernels.md#where-the-time-still-goes)). [Rewriting some kernels](docs/kernels.md) bought 2–8%.

## Requirements

- **One DGX Spark** (or another GB10 system with 128 GB unified memory), DGX OS with CUDA 13 under `/usr/local/cuda`
  (measured: driver 580.178.04, Python 3.12).
- **Nothing else large on it.** At full concurrency the default holds about 87 GiB of GPU memory (about 71 with
  `HIBANA_MAX_BATCH=64`, 62 with 4), and CPU and GPU share one pool.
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

**`install.sh`** clones Hibana at commit `4073e1f`, applies this repository's [kernel changes](docs/kernels.md)
(`KERNEL_PATCH=0` skips them) and installs [`requirements.txt`](requirements.txt), the exact versions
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
| `KERNEL_PATCH` | `1` | `install.sh` applies [the kernel changes](docs/kernels.md); `0` installs the stock engine |
| `MAX_JOBS` | up to 12 (prebuild), 4 (start) | compilers at once, 3–5 GB each |

Engine settings are in [`config/hibana.env`](config/hibana.env); a variable set in the shell overrides the file.

| Setting | Value | |
| --- | --- | --- |
| `HIBANA_KV_POOL_TOKENS` | 300000 | context cache shared by all requests (one request: up to 262,144) |
| `HIBANA_HOST_FLOOR_GIB` | 10 | memory left to the rest of the system |
| `HIBANA_SPEC` | 12 | longest draft per step |
| `HIBANA_VISION` | 0 | image input is off, and has not been tried |
| `HIBANA_MAX_BATCH` | 128 (the engine's limit) | requests at once; lower it to save memory; **below 3 the server cannot start** |
| `HIBANA_SPEC_DEPTHS` | `1:12,2:7,4:3,…:3` | draft tokens verified per step at each batch size |
| `HIBANA_FLASHNEXT_TRUNK` | `fp8` | `nvfp4` is faster and less faithful; `bf16` is the reference |
| `HIBANA_MOE_KEEP`, `HIBANA_MOE_BUDGET` | 0, 0 | 0: no budgeted expert selection |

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
- Under concurrency, temperature 0 outputs can differ from one server start to the next (the stock engine does this
  too; a single request repeats).
- Model quality: no benchmark scores. Checked were the comparison under [Accuracy](#accuracy), an exact-edit test, a
  tool call, and the quantizer comparison above.
- The default configuration was measured on the existing installation; the from-scratch run of these scripts used the
  speed profile.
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
