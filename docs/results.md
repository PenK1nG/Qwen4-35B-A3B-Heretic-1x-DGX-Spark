# Measurements

One DGX Spark (GB10, 128 GB), driver 580.178.04, CUDA 13.0, one request at a time. Decode in tokens per second.
Each row is one run of `tools/bench.py` (four prompts, temperature 0, 700 tokens each) unless said otherwise.

## llama.cpp: speculative decoding settings

GGUF `UD-Q4_K_XL`, llama.cpp `0bc838c7`. `llama-bench` without a draft: prefill ~2,480 (ubatch 512) and
~2,700 (ubatch 2048), decode 59.4. `mtp` is the MTP draft model, `ngram` is `ngram-mod`, `nK` is
`--spec-draft-n-max K`, `pX` is the draft's minimum probability.

| Settings | mean | code | edit | prose | zh |
| --- | --- | --- | --- | --- | --- |
| no drafting | 57.5 | 57.9 | 56.6 | 57.8 | 57.7 |
| mtp-n2 | 85.0 | 85.3 | 97.5 | 78.7 | 78.7 |
| mtp-n3 | 84.3 | 80.0 | 104.8 | 73.8 | 78.8 |
| mtp-n4 | 84.7 | 76.9 | 115.0 | 72.0 | 74.8 |
| mtp-n5 | 82.0 | 73.7 | 119.9 | 65.2 | 69.3 |
| mtp-n4-p0.6 | 84.3 | 81.0 | 113.1 | 69.0 | 74.1 |
| DFlash2 draft, n3 | 79.1 | 78.1 | 97.6 | 70.0 | 70.7 |
| DFlash2 draft, n5 | 77.6 | 79.6 | 101.6 | 67.8 | 61.3 |
| DFlash2 draft, n7 | 71.6 | 72.3 | 96.4 | 62.2 | 55.4 |
| ngram + mtp-n3 | 99.2 | 80.3 | 162.7 | 74.2 | 79.8 |
| ngram + mtp-n2 | 100.9 | 85.0 | 161.5 | 78.1 | 79.0 |
| ngram + mtp-n3-p0.5 | 98.8 | 83.8 | 163.0 | 71.1 | 77.5 |
| ngram + mtp-n4-p0.6 | 96.8 | 81.0 | 164.6 | 69.4 | 72.1 |
| ngram + mtp-n6-p0.75 | 94.1 | 79.7 | 158.1 | 68.2 | 70.5 |
| **ngram (n-match 16) + mtp-n2** | **105.7** | 84.6 | 179.5 | 79.2 | 79.3 |

Engine switches on top of the best row did not help:

| Switch | mean |
| --- | --- |
| none (repeat of the best row) | 105.4 |
| pinned to the big cores | 105.5 |
| `GGML_CUDA_GRAPH_OPT=1` | 105.1 |
| `GGML_CUDA_PDL=0` | 99.3 |
| poll 100, priority 2 | 106.3 |

A second chat turn on a 5,443-token conversation reprocessed 22 tokens (prompt cache works).

## Hibana, NVFP4 trunk and experts (the speed profile)

| Run | mean | code | edit | prose | zh |
| --- | --- | --- | --- | --- | --- |
| first | 227.3 | 160.7 | 499.6 | 121.3 | 127.8 |
| second | 218.5 | 160.3 | 464.8 | 121.0 | 127.7 |
| after a restart | 227.9 | 160.8 | 501.4 | 121.3 | 128.0 |

`tools/verify.py`, 1,500 tokens, wall clock for the whole request:

| | code | zh |
| --- | --- | --- |
| temperature 0 | 166.1 | 132.2 |
| temperature 0.7 | 139.0 | 121.0 |

Cold prefill (a new first line each time, time to the first token):

| Prompt tokens | 2,042 | 7,564 | 29,873 | 101,406 |
| --- | --- | --- | --- | --- |
| seconds | 0.41 | 1.23 | 5.00 | 17.43 |
| tokens/s | 4,966 | 6,174 | 5,978 | 5,817 |

The first long prompt after a start is slower once (an 8,006-token one took 6.1 s).

### Rebuilt from scratch with these scripts

A new directory on the same Spark, speed profile; the converted checkpoint was byte-identical.

| Run | mean | code | edit | prose | zh |
| --- | --- | --- | --- | --- | --- |
| first | 214.4 | 161.2 | 451.9 | 121.7 | 122.8 |
| second | 235.6 | 161.1 | 531.9 | 121.4 | 128.0 |

In that session `tools/verify.py` gave, over 1,500 tokens: temperature 0 code 166.5, zh 131.3; temperature 0.7 code
155.7, zh 110.3; the rename reply matched a plain rename line for line; the tool call was correct; cold prefill
4,834 (2,042 tokens), 6,258 (7,562), 6,153 (29,872) and 5,845 (101,406) tokens/s. Kernel prebuild took about 5.5
minutes with 9 jobs, the first start about 8 minutes.

## Hibana, default configuration (FP8 trunk, full routing, up to 128 requests)

Single request: `tools/bench.py` means 143.8 and 141.6 (code 111.5/112.4, edit 277.2/266.6, prose 95.7/95.7, zh
90.7/91.6). `tools/verify.py`, 1,500 tokens: temperature 0 code 109.0, zh 90.9; temperature 0.7 code 111.5, zh 93.0;
exact edit 305 tok/s with no differing line; tool call correct.

Concurrency (`tools/concurrency.py 1 4 8 16 32 64 128`):

| Requests | 1 | 4 | 8 | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| total tok/s | 92.5 | 232.8 | 301.4 | 468.6 | 637.6 | 798.4 | 1,034.3 |
| each, median | 93.6 | 63.2 | 45.3 | 34.3 | 22.6 | 14.3 | 9.1 |
| first token, s | 0.06 | 0.08 | 0.94 | 0.50 | 0.37 | 0.55 | 1.03 |

Long prompts at once (all succeeded, no low-memory event): 16 totalling 96,709 tokens in 17.2 s, 64 totalling 162,862 in
30.3 s, 128 totalling 159,365 in 29.4 s.

The speed profile as first served (up to 4 requests, the rest queued): 1 / 2 / 4 / 8 requests gave 133 / 172 / 218 /
237 tok/s on the same prompts.

### Draft depth over 36 prompts

One request at a time, the engine built as the server builds it: the 28 prompts of the engine's test set plus 8 Chinese
ones, up to 384 tokens each (about 13,400 tokens a run), temperature 0. The step cost is what the adaptive depth charges
for one more drafted token (`HIBANA_SPEC_STEP_COST`).

| Step cost | all, tok/s | the 28, tok/s | Chinese, tok/s | tokens per round |
| --- | --- | --- | --- | --- |
| **0.05** (configured) | 105.7 | 107.6 | 100.0 | 2.68 |
| 0.08 | 105.5 | 107.9 | 98.3 | 2.58 |
| 0.12 | 104.6 | 106.7 | 98.1 | 2.46 |

No setting is better, so it stays. (On the four benchmark prompts alone 0.08 looked 4% faster; the generated text
differs between settings, and four prompts are too few to compare.) The draft's reduced vocabulary
(`HIBANA_DRAFT_VOCAB=98304`) leaves out 0.4% of the tokens of a Chinese answer, so it stays too.

### Draft depth by batch size (FP8 trunk, full routing)

| Drafts verified a step | 7 | 4 | 3 | 2 | 0 |
| --- | --- | --- | --- | --- | --- |
| 16 requests | 355 | 477 | 471 | | 278 |
| 64 requests | 512 | 801 | 797 | 806 | 438 (560 with `HIBANA_SPEC=0`) |
| 128 requests | | | 1,041 | 1,058 | 550 |

Other drafting settings at one request, 28 prompts x 256 tokens (101.6 tok/s as configured): fixed depth
(`HIBANA_SPEC_STEP_COST=0`) 80.6; step cost 0.14 98.0; 7 or 15 drafts the same as 12 (the adaptive depth decides); no
prompt lookup the same on these prompts. The MTP head starts only with prompt lookup off: 1 / 16 / 128 requests gave 98 /
481 / 1,083 tok/s, close to DFlash2, which keeps the fast file edits.

### Deeper drafts and an 8-bit recurrent state under load

Measured in process, the patched engine built as the server builds it, with every request still decoding (so these rates
are higher than the server's concurrency table, which counts the whole run).

| | 64 requests | 128 requests |
| --- | --- | --- |
| Configured: draft depth up to 3, FP32 state | 1,154 tok/s | 1,491 tok/s |
| Draft depth up to 6 | 1,023 | 1,219 |
| Draft depth up to 12 | 719 | 916 |
| `HIBANA_SSM_STATE=int8` | 1,448 | 2,018 |

Deeper drafts raised the tokens accepted a step only from 2.8 to 3.1–3.2, while every request in a forward is padded to
the deepest draft. The 8-bit state is faster under load, about the same for one request, and lossy: on the 28 prompts of
[Accuracy](#accuracy-against-the-checkpoints-own-precision), top-1 agreement with the reference fell from 92.21% to
90.93% (NLL 0.249 to 0.277), and on six prompts of 2,000 to 16,000 tokens from 91.02% to 90.04%. It is left off.

## Hibana with the kernel changes (default configuration)

The server restarted for each engine and sent the same requests. Prefill is the median of repeated cold prompts in
tok/s; decode is 1,500 tokens at temperature 0.

| | Stock | Patched |
| --- | --- | --- |
| prefill, about 2,000 tokens | 6,387 | 6,505 |
| prefill, about 7,600 | 6,546 | 7,081 |
| prefill, about 30,000 | 6,404 | 6,908 |
| prefill, about 101,000 | 6,112 | 6,480 |
| decode, code | 109.1 | 110.1 |
| decode, Chinese | 91.5 | 92.2 |
| `tools/bench.py` mean, three runs | 141.7, 137.7, 137.7 | 142.8, 138.7, 138.8 |
| code / edit / prose / zh | 104 / 265–281 / 93 / 88 | 105 / 267–283 / 94 / 89 |

`tools/bench.py` read lower in this session than in the one above (stock code 104 against 112), so compare engines only
within one table.

Patched engine, `tools/verify.py`: temperature 0 code 110.1, zh 92.0; temperature 0.7 code 120.6, zh 93.1; exact edit
302 tok/s with no differing line; tool call correct.

Patched engine, concurrency:

| Requests | 1 | 4 | 8 | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| total tok/s | 92.5 | 237.9 | 347.5 | 487.7 | 639.7 | 783.7 | 1,032.8 |
| each, median | 94.0 | 63.0 | 47.2 | 34.2 | 22.0 | 14.0 | 9.1 |
| first token, s | 0.08 | 0.12 | 0.18 | 0.19 | 0.35 | 0.58 | 0.99 |

From 8 requests up, decode runs the same kernels as the stock engine; the gaps at 8 and 16 against the table above come
from that run waiting longer for its first tokens. Long prompts at once (all succeeded): 16 in 15.8 s, 64 in 28.6 s, 128
in 29.2 s.

## Accuracy against the checkpoint's own precision

Method: README, "Accuracy". About 6,800 generated tokens per row.

| Generating configuration | reference top-1 share | NLL | tok/s (this test) | tok/round |
| --- | --- | --- | --- | --- |
| BF16 trunk, full routing (the reference) | 92.12% | 0.2426 | 68.7 | 2.44 |
| FP8 trunk, full routing | 92.21% | 0.2494 | 101.6 | 2.48 |
| FP8 trunk, budgeted experts | 90.35% | 0.2828 | 105.3 | 2.44 |
| NVFP4 trunk, full routing | 88.22% | 0.3542 | 126.8 | 2.37 |
| NVFP4 trunk, budgeted experts | 88.46% | 0.3544 | 137.8 | 2.43 |

Keeping one group of matrices in BF16 inside an NVFP4 trunk (`HIBANA_TRUNK_KEEP_BF16`) recovered little: `lm_head`
88.56% / 0.342, `linear_attn` 89.34% / 0.328, attention, shared experts and router 88.92% / 0.338.

The engine's own distance gate, which scores prefill forwards (so budgeted selection does not act there): NVFP4 trunk
against the BF16 trunk gave top-1 agreement 89.22% and KL 0.193; the reference against itself at another chunk size gave
92.33% and 0.097.

## Hardware limits and where the time goes

Measured: GPU copy 246 GB/s, read 253 GB/s; matrix multiply 81 TFLOPS (BF16), 17.6 (FP32), 328 (NVFP4 x NVFP4,
CUTLASS). Weight bytes read per decode token: BF16 trunk 5.20 GB, FP8 2.93, NVFP4 2.08.

An 8,192-token prefill (default configuration, 1.20 s of kernel time, GPU 99% busy): matrix multiplies about 30%,
hyper-connection combine and mean 18%, sparse attention 15%, expert routing, gather and scatter 13%, DeltaNet norms,
convolution and recurrence 11%. With the [kernel changes](kernels.md) (1.11 s): trunk matrix multiplies 19%, routed
experts 29% (half of it their grouped multiply), hyper-connection 20%, sparse attention 11%, DeltaNet 10%
([by kernel](kernels.md#where-the-time-still-goes)).

## Hibana with 3-bit experts: a speed probe, not a Heretic result

Weights: `prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana` (`4c786e3e`), which holds the **original** model's
experts, so the Heretic edit to 14 layers' experts was absent. Only the speed is meaningful. These scripts do not set
this mode up.

| Run | mean | code | edit | prose | zh |
| --- | --- | --- | --- | --- | --- |
| first | 272.3 | 185.2 | 603.7 | 153.3 | 146.9 |
| second | 283.6 | 184.8 | 650.3 | 152.8 | 146.7 |

1,500 tokens: temperature 0 code 205, zh 151; temperature 0.7 code 196, zh 147.
