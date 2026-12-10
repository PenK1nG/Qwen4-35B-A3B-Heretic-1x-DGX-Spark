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

## Hibana, NVFP4 trunk and experts (what the scripts serve)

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

A new directory on the same Spark; the converted checkpoint was byte-identical.

| Run | mean | code | edit | prose | zh |
| --- | --- | --- | --- | --- | --- |
| first | 214.4 | 161.2 | 451.9 | 121.7 | 122.8 |
| second | 235.6 | 161.1 | 531.9 | 121.4 | 128.0 |

In that session `tools/verify.py` gave, over 1,500 tokens: temperature 0 code 166.5, zh 131.3; temperature 0.7 code
155.7, zh 110.3; the rename reply matched a plain rename line for line; the tool call was correct; cold prefill
4,834 (2,042 tokens), 6,258 (7,562), 6,153 (29,872) and 5,845 (101,406) tokens/s. Kernel prebuild took about 5.5
minutes with 9 jobs, the first start about 8 minutes.

## Hibana with 3-bit experts: a speed probe, not a Heretic result

Weights: `prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana` (`4c786e3e`), which holds the **original** model's
experts, so the Heretic edit to 14 layers' experts was absent. Only the speed is meaningful. These scripts do not set
this mode up.

| Run | mean | code | edit | prose | zh |
| --- | --- | --- | --- | --- | --- |
| first | 272.3 | 185.2 | 603.7 | 153.3 | 146.9 |
| second | 283.6 | 184.8 | 650.3 | 152.8 | 146.7 |

1,500 tokens: temperature 0 code 205, zh 151; temperature 0.7 code 196, zh 147.
