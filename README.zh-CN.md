# 单台 DGX Spark 部署 Qwen4-35B-A3B Uncensored Heretic v2

[English](README.md) · **中文**

在一台 NVIDIA DGX Spark 上以 OpenAI 兼容接口提供
[Qwen4-35B-A3B-Uncensored-Heretic-v2](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2)：
**单路生成约 89–283 token/s**（4 个测试题目平均约 140），**128 路并发总计约 1,000 token/s**，
**prefill 约 6,500–7,000 token/s**，支持工具调用和思考。默认配置[不为速度牺牲精度](#精度)。

- **引擎：** [Hibana](https://github.com/sharar-project/hibana)（针对 GB10 写的 CUDA 内核），固定使用
  [prestonlogan 的分支](https://github.com/prestonlogan/hibana) 的某个提交。
- **投机解码：** RadixArk 的 DFlash2 草稿模型（每步最多 12 个 token），加 n-gram 草稿。
- **权重：** NVFP4 检查点（默认把主干以 FP8 运行）。在你的 Spark 上现场把 Heretic 的改动写进
  [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4)，基础权重从
  **ModelScope** 下载（[Hugging Face 为备选](#基础权重的来源)，未验证）；Heretic 改动过的约 4.4 GB 从它在
  Hugging Face 上 70 GB 的 BF16 仓库里按需读取。
- **另附：** 直接跑原始 GGUF 的 [llama.cpp 简单路线](#简单路线llamacpp)（平均约 106 token/s）。

本仓库不含任何模型权重，全程不需要 root。

## 性能

单台 Spark，默认配置（[`config/hibana.env`](config/hibana.env)），引擎打了本仓库的[内核补丁](docs/kernels.md)：
精度测试中与检查点本身的精度无法区分，见[精度](#精度)。

**单个请求**，生成速度 token/s，`temperature` 0，每题 700 token（[`tools/bench.py`](tools/bench.py)）：

| 题目 | llama.cpp（GGUF Q4_K_XL） | **Hibana 默认配置** | Hibana [速度档](#速度档)（有精度损失） |
| --- | --- | --- | --- |
| 写代码 | 85 | **105** | 161 |
| 改文件里的名字（大部分是复述输入） | 180 | **267–283** | 501 |
| 英文短文 | 79 | **94** | 121 |
| 中文长回答 | 79 | **89** | 128 |
| 平均 | 106 | **139–143** | 228 |

速度档一列是在原版引擎上测的。`bench.py` 的读数在不同场次之间会有百分之几的出入，
[引擎之间只在同一场测试内比较](docs/results.md#hibana-with-the-kernel-changes-default-configuration)。

1500 token、按整个请求的墙钟时间算（默认配置）：`temperature` 0 时代码 110 / 中文 92，`temperature` 0.7 时
110–121 / 92–93。
**普通中英文长回答在这组题目上的单路速度略低于 100 token/s。**
换成 36 条混合提示词（代码、数学、短文和 8 条中文，每条最多 384 token），平均 106 token/s，其中中文平均 100
（[草稿深度测试](docs/results.md#draft-depth-over-36-prompts)）。

**并发**，默认配置，每个请求生成 400 token（[`tools/concurrency.py`](tools/concurrency.py)）：

| 同时请求数 | 1 | 4 | 8 | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 总吞吐 token/s | 92 | 238 | 348 | 488 | 640 | 784 | **1,033** |
| 每路中位数 token/s | 94 | 63 | 47 | 34 | 22 | 14 | 9 |

起草深度按批量分档是关键：64 路时，每步 7 个草稿只有 512 token/s，3 个是约 800。

| 冷启动 prefill，prompt token 数 | 2,045 | 7,564 | 29,873 | 101,408 |
| --- | --- | --- | --- | --- |
| 首 token 时间 | 0.31 s | 1.07 s | 4.3 s | 15.6 s |
| token/s | 6,505 | 7,081 | 6,908 | 6,480 |
| token/s，原版引擎、相同请求 | 6,387 | 6,546 | 6,404 | 6,112 |

均为多次请求的中位数。服务启动后的第一个长提示词可能多花一两秒。

重复的前缀不会重算：一段 27,001 token 的提示词，第一次出首字要 4.0 秒；换个问题再发一次只要 0.10 秒（26,944 token 来自缓存）。

全部原始数据见 [docs/results.md](docs/results.md)。

## 精度

参照是本仓库转换出的检查点按原样运行（BF16 主干、NVFP4 专家、专家完整路由）。让每个配置在引擎自带的 28 个固定提示词上
贪心生成各 256 token，再把生成出的 token 交给参照模型逐个打分：

| 配置 | 与参照首选一致 | NLL（越低越好） |
| --- | --- | --- |
| 参照自身（打分路径与生成路径舍入不同，所以不是 100%） | 92.12% | 0.243 |
| **默认**：FP8 主干、完整路由 | **92.21%** | **0.249** |
| FP8 主干、裁剪专家 | 90.35% | 0.283 |
| NVFP4 主干、完整路由 | 88.22% | 0.354 |
| 速度档：NVFP4 主干、裁剪专家 | 88.46% | 0.354 |

两点要注意：参照**不是**原始的 BF16 Heretic 模型，专家本身的 4 bit 量化误差不在这项比较里；这只是下一 token 分布的比较，
不是题库评测。投机解码只接受与验证前向自身选择一致的草稿 token；验证前向在不同草稿深度下舍入略有差异，
所以同一提示词在不同起草设置下可能生成略有不同的文本。

### 速度档

NVFP4 主干加专家裁剪：单路快 25–90%，代价是上表最后一行。先 `./scripts/stop.sh`，然后：

```bash
HIBANA_CONFIG_FILE=$PWD/config/hibana-speed.env ./scripts/start.sh
```

它最多同时处理 4 个请求；本仓库没有测过它在大批量下的表现。

## 离硬件极限还有多远

在 Spark 上实测：GPU 内存带宽 253 GB/s；矩阵乘峰值 BF16 81、NVFP4×NVFP4 328 TFLOPS。

| | 实测 | 估算的上限 | 瓶颈 |
| --- | --- | --- | --- |
| 单路生成，不投机 | 61 token/s | 86（每步读 2.93 GB） | 内存带宽 |
| 64 路生成，不投机 | 560 token/s | 约 900（每步读约 18 GB，几乎全部专家） | 内存带宽 |
| prefill | 6,500–7,000 token/s | 约 1 万（每个内核都做到各自的极限） | 内核本身和中间结果的搬运 |

生成离带宽上限约 60–70%，投机解码让单路超过不投机的上限。起草时，13 行的验证前向在每一层要读约 67 个不同专家的权重
（119 MB），专家矩阵乘耗时 561 µs，单是读这些权重就要 470 µs，内核这里已没有多少余量。按我们的估计，prefill 离上限约 1.4 倍。8,192 token 的 prefill 里 GPU 有 99% 的时间在忙，引擎调度几乎不花时间；主干矩阵乘
已经跑到芯片的 FP8 速率，超连接和专家部分的时间大多花在以接近内存带宽的速度搬运中间结果上
（[按内核细分](docs/kernels.md#where-the-time-still-goes)）。[改写其中一部分内核](docs/kernels.md)换来 2–8%。

## 硬件与环境要求

- **一台 DGX Spark**（或其他 128 GB 统一内存的 GB10 机器），DGX OS，CUDA 13 位于 `/usr/local/cuda`
  （实测环境：驱动 580.178.04，Python 3.12）。
- **机器上不要有别的大任务。** 默认配置满并发时服务占约 87 GiB 显存（`HIBANA_MAX_BATCH=64` 约 71，4 约 62），CPU 和 GPU 共用同一块内存。
- **磁盘：** `~/qwen4-spark` 下约 80 GB（基础权重 47 GB，改写出的分片 15 GB，改动张量 5 GB，虚拟环境和内核）。
- **下载量：** 基础权重约 47 GB，改动张量约 4.4 GB，草稿模型约 0.8 GB，Python 包数 GB。
- 需要 `git`、带 `venv` 的 `python3`，能访问 ModelScope、Hugging Face 和 GitHub（可用镜像，见[常见问题](#常见问题)）。

## 快速开始

```bash
git clone https://github.com/PenK1nG/Qwen4-35B-A3B-Heretic-1x-DGX-Spark.git
cd Qwen4-35B-A3B-Heretic-1x-DGX-Spark

./scripts/install.sh           # 固定版本的引擎、本仓库的内核补丁和依赖（KERNEL_PATCH=0 用原版引擎）
./scripts/download.sh          # 基础权重、草稿模型、Heretic 改动的张量
./scripts/convert.sh           # 生成 NVFP4 版 Heretic 权重并核对 SHA-256
./scripts/prebuild_kernels.sh  # 在不加载模型时编译 MoE 内核（约 5 分钟）
./scripts/start.sh             # 接口可用后返回（首次约 8 分钟）
python3 tools/verify.py        # 速度、prefill、精确改写测试、工具调用
```

之后任何 OpenAI 客户端都可以用：`base_url = "http://127.0.0.1:18080/v1"`，模型名 `qwen4-35b-heretic`。

```bash
curl http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-heretic",
  "messages": [{"role": "user", "content": "用一首绝句写统一内存。"}],
  "max_tokens": 800
}'
```

模型会先思考再回答，`max_tokens` 要给够。

```bash
./scripts/stop.sh                        # 停止服务，释放显存
./scripts/start.sh                       # 再次启动（首次之后约 2–3 分钟）
tail -f ~/qwen4-spark/logs/server.log
```

机器重启后服务不会自动启动。

### 从别的电脑访问

接口只监听本机回环地址，且**没有任何鉴权**。用 SSH 隧道：

```bash
ssh -N -L 18080:127.0.0.1:18080 you@your-spark
```

`HOST=0.0.0.0 ./scripts/start.sh` 会开放到网络，仅限可信网络。

## 各步骤做了什么

**`install.sh`** 克隆 Hibana 的 `4073e1f` 提交，打上本仓库的[内核补丁](docs/kernels.md)（`KERNEL_PATCH=0` 跳过），
按 [`requirements.txt`](requirements.txt)（实测版本）以 `--no-deps` 安装：torch 2.13 声明需要 `triton==3.7.1`，
而 Hibana 固定 3.8.0，依赖解析器会拒绝这组版本。Hibana 编译内核需要 Python 头文件，系统没有时脚本会免 root 解包。

**`download.sh`** 从 ModelScope 下载基础权重和草稿模型，按提交号固定版本，并逐文件核对 SHA-256
（[`data/modelscope.json`](data/modelscope.json)）。再由 [`fetch_heretic.py`](scripts/fetch_heretic.py)
只读取 Hugging Face 上 Heretic BF16 仓库里改动过的字节区间，同样逐个核对。全部支持断点续传。

**`convert.sh`** 运行 [`convert_nvfp4.py`](scripts/convert_nvfp4.py)：

- Heretic v2 改了 35 个稠密张量，以及第 18–31 层每层 256 个专家中的 128 个的 down projection（各层改的不是同一批）。
  清单见 [`data/heretic-delta.json`](data/heretic-delta.json)。
- 稠密张量在 NVFP4 权重里本来就是 BF16，直接复制。
- 1792 个专家重新量化为 NVFP4，每 16 个权重的 block scale 按最小平方误差挑选。
- 其余部分与基础权重逐字节一致（未改动的分片用硬链接）。
- 最后把每个分片和 [`data/checkpoint.sha256`](data/checkpoint.sha256) 比对。

想单独检查量化器：`./scripts/convert.sh --validate` 会把 Heretic 没动过的专家重新量化，与 RadixArk 的原始字节比较
（实测：tensor scale 相同，与 BF16 权重的余弦相似度 0.997，官方字节为 0.996）。

**`prebuild_kernels.sh`** 编译 flashinfer 的 96 个 fused-MoE 内核文件。如果留到第一次启动时编译，它们会和约 60 GB
的权重同时占内存，每个核心一个编译器、每个 3–5 GB，机器会内存耗尽。

**`start.sh`** 把 Hibana 的模型缓存指向转换后的目录（Hibana 按仓库名和版本号加载，所以接口返回的 `root` 字段仍是
RadixArk），清掉页缓存，加载期间开内存守护，等 `/health` 返回。Hibana 自己的小内核在第一次启动时编译。

## 基础权重的来源

**ModelScope（默认）。** 本文所有 Hibana 数字都是用它测的：`RadixArk/Qwen4-35B-A3B-NVFP4` 的提交 `a2dcfef2`，
`RadixArk/Qwen4-35B-A3B-Dflash2` 的提交 `a8af1e1f`。

**Hugging Face（备选，未验证）。**

```bash
BASE_SOURCE=huggingface ./scripts/download.sh
```

这套脚本**没有**在 Hugging Face 这份权重上完整跑过。只做过比对（基础权重版本 `7d83fac3`）：草稿模型是同一个文件；
基础权重第 1–9 号分片完全一致；第 10–11 号分片不同，抽查到的差异只在 `mtp.*` 张量（权重自带的 MTP 层，本方案用不到）。
因此 `convert.sh` 预期会报告 11 个校验和中有 9 个吻合。

## 配置

所有大文件都在 `WORK`（默认 `~/qwen4-spark`）下，删掉这个目录就等于卸载。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `WORK` | `~/qwen4-spark` | 权重、虚拟环境、引擎、内核缓存、日志 |
| `HOST`、`PORT` | `127.0.0.1`、`18080` | 接口监听地址 |
| `BASE_SOURCE` | `modelscope` | 基础权重和草稿模型的来源；`huggingface` 未验证 |
| `HF_ENDPOINT` | `https://huggingface.co` | Hugging Face 镜像（用于下载改动张量） |
| `PIP_ARGS` | PyTorch cu130 源 | 替换 pip 的附加源，如镜像或 `--no-index --find-links DIR` |
| `HIBANA_URL` | GitHub 上的分支 | 本地克隆或 git bundle |
| `KERNEL_PATCH` | `1` | `install.sh` 打上[内核补丁](docs/kernels.md)；`0` 安装原版引擎 |
| `MAX_JOBS` | 预编译最多 12，启动时 4 | 同时编译数，每个 3–5 GB |

引擎参数在 [`config/hibana.env`](config/hibana.env)，shell 里设置的同名变量优先。

| 参数 | 值 | 说明 |
| --- | --- | --- |
| `HIBANA_KV_POOL_TOKENS` | 300000 | 所有请求共享的上下文缓存（单请求最长 262,144） |
| `HIBANA_HOST_FLOOR_GIB` | 10 | 留给系统其他部分的内存 |
| `HIBANA_SPEC` | 12 | 每步最长草稿 |
| `HIBANA_VISION` | 0 | 图片输入关闭，未试过 |
| `HIBANA_MAX_BATCH` | 128（引擎上限） | 同时处理的请求数；调小可省内存；**小于 3 时无法启动** |
| `HIBANA_SPEC_DEPTHS` | `1:12,2:7,4:3,…:3` | 各批量下每步验证的草稿数 |
| `HIBANA_FLASHNEXT_TRUNK` | `fp8` | `nvfp4` 更快但有精度损失，`bf16` 即参照 |
| `HIBANA_MOE_KEEP`、`HIBANA_MOE_BUDGET` | 0、0 | 0 表示不裁剪专家 |

## 简单路线：llama.cpp

[`llamacpp/serve.sh`](llamacpp/serve.sh) 直接跑原始
[GGUF](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF)（`UD-Q4_K_XL`），无需转换：
平均 106 token/s，不开投机解码是 58。起作用的是 `--spec-type ngram-mod,draft-mtp` 配 `--spec-draft-n-max 2`；
更长的草稿和 DFlash2 草稿在 llama.cpp 上反而更慢，引擎层面的开关没有效果
（[数据](docs/results.md#llamacpp-speculative-decoding-settings)）。

## 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| 第一次启动时内存耗尽或 SSH 断开 | 内核和模型同时占内存：`./scripts/stop.sh`，`./scripts/prebuild_kernels.sh`，再启动 |
| 启动时报 `draft request capacity exceeded` | `HIBANA_MAX_BATCH` 小于 3：启动自检要同时挂 3 个请求 |
| 编译被杀掉后，下次启动卡在编译 | 残留锁文件：删除 `~/qwen4-spark/torch_ext/**/*.lock` |
| 缺 `Python.h` 且 `apt-get download` 失败 | apt 索引过期：`sudo apt update`，或从 ports.ubuntu.com 下载 `libpython3.12-dev_*_arm64.deb` 后 `dpkg -x it.deb ~/qwen4-spark/pyhdr` |
| Hugging Face 慢或连不上 | `HF_ENDPOINT=https://hf-mirror.com ./scripts/download.sh`（用 `BASE_SOURCE=huggingface` 时再加 `HF_HUB_DISABLE_XET=1`） |
| Spark 连不上 GitHub | 在别处 `git bundle create hibana.bundle --all`，然后 `HIBANA_URL=/path/hibana.bundle ./scripts/install.sh` |
| 页缓存占满导致内存不足 | `~/qwen4-spark/venv/bin/python scripts/evict.py ~/qwen4-spark` |

## 尚未验证的部分

- **安装链路的一部分。** 从零复现时，Python 包来自本地 wheel 缓存（`PIP_ARGS`），Hibana 从 git bundle 克隆（那台
  Spark 连不上 GitHub），默认的联网安装没有跑过。`fetch_modelscope.py` 对磁盘上已有的基础权重分片做了校验、只实际
  下载了小文件（大分片是更早时从 ModelScope 下的）。`llamacpp/serve.sh` 用的是实测参数，但脚本本身没有按提交版本运行过。
- 长时间运行的稳定性。Hibana 还是早期（alpha）软件。
- 并发时，`temperature` 0 的输出可能在两次启动服务之间不一样（原版引擎同样如此；单个请求可复现）。
- 模型质量：没有做榜单评测，做了的是[精度](#精度)里的对比、精确改写测试、工具调用和量化器对比。
- 默认配置是在现有安装上实测的；本仓库脚本的从零复现是用速度档做的。
- 图片输入。
- **3 bit 专家层。** Hibana 支持 3 bit 专家副本，试测快 15–40%，但用的是**原版**模型的专家，缺了一部分 Heretic
  改动。本仓库脚本没有启用它。

## 合理使用

Heretic 去掉了模型的拒答行为。使用后果由你自己负责，并遵守所在地法律。不要在没有鉴权的情况下对外开放接口。

## 许可证与致谢

脚本和文档：[Apache-2.0](LICENSE)。模型权重和引擎不包含在内，各自适用原许可证（见 [NOTICE](NOTICE)）。

- [Qwen 团队](https://huggingface.co/Qwen)：Qwen4-35B-A3B
- [OS-Software](https://huggingface.co/OS-Software)：Heretic v2 改动
- [RadixArk](https://huggingface.co/RadixArk)：NVFP4 权重和 DFlash2 草稿模型
- [sharar-project/hibana](https://github.com/sharar-project/hibana) 与 [prestonlogan](https://github.com/prestonlogan)：
  推理引擎，以及引擎参数所参考的[单机部署方案](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [Unsloth](https://huggingface.co/unsloth)（GGUF 基础量化和 MTP 草稿）
- [MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks)：本仓库的组织方式参考了它
