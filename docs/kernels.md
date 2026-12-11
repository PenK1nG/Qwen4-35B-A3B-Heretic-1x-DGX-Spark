# Kernel changes

[`patches/hibana-kernels.patch`](../patches/hibana-kernels.patch) changes the pinned engine (`4073e1f`).
`scripts/install.sh` applies it; `KERNEL_PATCH=0 ./scripts/install.sh` installs the stock engine.

No precision is traded: the same weights, activation formats, expert selection and draft acceptance, with each sum taken
in the same order.

## Effect

The server on one Spark, restarted for each engine and sent the same requests (all numbers:
[results](results.md#hibana-with-the-kernel-changes-default-configuration)):

| | Stock | Patched |
| --- | --- | --- |
| Prefill, about 2,000 tokens (tok/s) | 6,387 | 6,505 (+2%) |
| Prefill, about 7,600 tokens | 6,546 | 7,081 (+8%) |
| Prefill, about 30,000 tokens | 6,404 | 6,908 (+8%) |
| Prefill, about 101,000 tokens | 6,112 | 6,480 (+6%) |
| Decode, one request, code / Chinese | 109.1 / 91.5 | 110.1 / 92.2 (+1%) |
| Decode, 8 requests and more | | same kernels as stock |

In-process, the GPU kernel time of an 8,192-token prefill went from 1,204 to 1,108 ms.

The gain is small. It is what rewriting these kernels bought, and it does not close the gap to the hardware limits.

## What changed

| Change | Where | 8,192-token prefill, GPU time |
| --- | --- | --- |
| Sparse attention over the NVFP4 cache: a CUDA kernel that computes the 8 query heads of a KV head alone, where the Triton one pads them to 16 | `kernels/qsa/csrc/sparse_nvfp4.cu` | 135 → 94 ms |
| Sparse page scoring: one launch per 1,024 rows with one group tile a block, so fewer SMs idle | `kernels/qsa/score_exact.py` | 35 → 10 ms |
| DeltaNet: causal convolution, SiLU and the q/k L2 norms in one launch | `kernels/csrc/gdn_conv.cu` | 53 → 36 ms |
| The gate kernels record their output maxima, so the FP8 quantization that follows needs no pass of its own | `kernels/fla/layernorm_gated.py`, `flashnext_fused.py` | removes a 13 ms pass |
| Hyper-connection up projection: the activations loaded once for the four streams; it also records maxima | `kernels/hyper_prefill.py` | +8 ms (the kernel with the gate mean) |
| Decode: the small trunk matrix multiply keeps several weight steps in flight; GDN `in_qkv` and `in_z` in one launch | `kernels/csrc/inkling.cu` | decode only |
| Decode: the down projection's weights stream while the producing kernel still runs | `kernels/csrc/hyper_mix_tc.cu` | decode only |

## How it was checked

Each check records what the stock engine computes on this Spark and compares the patched engine with it, both built
exactly as `hibana serve` builds them with [`config/hibana.env`](../config/hibana.env).

| Check | Result |
| --- | --- |
| One request: prefill log-probabilities (prompts of 300 to 20,000 tokens) and greedy outputs | identical |
| One request: the final hidden state of every position, prefilled in chunks of 33 to 8,192 rows | bit-identical |
| Several requests prefilled in one forward (continued chunks, 1-token prompts, 16,000 rows at once) | bit-identical |
| 28 prompts × 256 generated tokens, speculative decoding | identical token for token |

Decoding many requests at once cannot be compared output for output: restarted, the **stock** engine reproduced only 10
of 64 outputs of its own (within one process it repeats exactly). Above 24 rows, decoding computes exactly as the stock
engine does: the changed paths are prefill-only, start above 512 rows, or serve 5 to 24 rows, which the single-request
checks go through.

## Tried and left out

- **Own NVFP4 expert (MoE) kernels.** Bit-exact, but inside the engine an 8,192-token prefill spent about 600 ms in them
  against about 320 ms in FlashInfer's, and ran 14% slower than stock overall. The experts still run FlashInfer's kernels.
- **Sharing decoded KV pages between rows** in sparse attention: 8.0 against 9.0 ms a layer, but 1.5% of its outputs
  differed by one BF16 step.
- **A larger chunk for a request prefilling alone.** A 32,768-token prompt, patched engine in-process: 4,096-row chunks
  6,932 tok/s, 8,192 (the engine's) 7,229, 16,384 7,252, one forward of 32,768 7,046. Left at 8,192.
- **Other tile shapes, or reading the streams first, in the hyper-connection up projection:** same output bits, none
  faster than the kernel as it is (0.885 ms a call alone on the GPU; reading its inputs takes about 0.68 ms).
- **Two kernels at once.** BF16 matrix multiplies and 256 MiB elementwise passes launched on two streams took 27.2 ms
  against 27.5 ms one after the other; with the GPU's 48 SMs split between the streams (green contexts), 33.5 ms (32 + 16)
  and 29.6 ms (40 + 8). So running the layers of two chunks side by side was not built.

## Where the time still goes

One 8,192-token prefill chunk of the patched engine took 1,118 ms, 1,106 ms of it kernel time, with the GPU busy for
1,104 ms. The engine's own dispatch costs next to nothing; what is left is in the kernels.

| Part | ms | How close it is to the hardware |
| --- | --- | --- |
| Routed experts: grouped NVFP4 matrix multiply (FlashInfer) | 156 | about 106 TFLOPS; reading the weights once would take 50 ms |
| Routed experts: gathering inputs, activation, weighted sum, shared-expert combine | 162 | mostly moving data, near memory bandwidth |
| Hyper-connections: combine and norm | 123 | at memory bandwidth |
| Hyper-connections: down projection, up projection and gate mean | 149 | up projection and mean take about 2× what reading their inputs does |
| Trunk FP8 matrix multiplies | 160 | 158–176 TFLOPS, about what the chip does in FP8 |
| Sparse attention, with page selection | 140 | |
| DeltaNet: convolution, gated norm, recurrence | 97 | about 1.5–2× their memory traffic |
| FP8 quantization passes, PLE, routing, the rest | 120 | |

By our estimate, taking every part to its own bandwidth or compute floor would leave about 800 ms, near 10,000 tok/s:
about 1.4×, with no multiple beyond that unless the data formats change. The largest saving left would be in the experts'
grouped multiply, which means replacing FlashInfer's kernel (the attempt above was slower).
