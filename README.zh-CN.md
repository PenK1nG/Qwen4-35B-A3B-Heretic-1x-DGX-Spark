# 单台 DGX Spark 部署 Qwen4-35B-A3B Uncensored Heretic v2

[English](README.md) · **中文**

在一台 NVIDIA DGX Spark 上以 OpenAI 兼容接口提供
[Qwen4-35B-A3B-Uncensored-Heretic-v2](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2)：
**生成 120–500 token/s**（4 个测试题目平均 228），**prefill 约 5000–6000 token/s**，支持工具调用和思考。

- **引擎：** [Hibana](https://github.com/sharar-project/hibana)（针对 GB10 写的 CUDA 内核），固定使用
  [prestonlogan 的分支](https://github.com/prestonlogan/hibana) 的某个提交。
- **投机解码：** RadixArk 的 DFlash2 草稿模型（每步最多 12 个 token），加 n-gram 草稿。
- **权重：** NVFP4。在你的 Spark 上现场把 Heretic 的改动写进
  [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4)，基础权重从
  **ModelScope** 下载（[Hugging Face 为备选](#基础权重的来源)，未验证）；Heretic 改动过的约 4.4 GB 从它在
  Hugging Face 上 70 GB 的 BF16 仓库里按需读取。
- **另附：** 直接跑原始 GGUF 的 [llama.cpp 简单路线](#简单路线llamacpp)（平均约 106 token/s）。

本仓库不含任何模型权重，全程不需要 root。

## 性能

单台 Spark，单个请求。生成速度单位 token/s，`temperature` 0，每题 700 token（[`tools/bench.py`](tools/bench.py)）：

| 题目 | llama.cpp（GGUF Q4_K_XL，MTP + n-gram） | **Hibana，NVFP4（本仓库脚本）** |
| --- | --- | --- |
| 写代码 | 85 | **161** |
| 改文件里的名字（大部分是复述输入） | 180 | **501** |
| 英文短文 | 79 | **121** |
| 中文长回答 | 79 | **128** |
| 平均 | 106 | **228** |

平均值被“改名字”那题拉高了，那是投机解码最有利的情形，而且各次测试波动较大（450–530）；用本仓库脚本从零重建后两轮平均
为 214 和 236。1500 token、按整个请求的墙钟时间算：`temperature` 0 时代码 166 / 中文 131–132，`temperature` 0.7 时
139–156 / 110–121。

| 冷启动 prefill，prompt token 数 | 2,042 | 7,564 | 29,873 | 101,406 |
| --- | --- | --- | --- | --- |
| 首 token 时间 | 0.41 s | 1.23 s | 5.0 s | 17.4 s |
| token/s | 4,966 | 6,174 | 5,978 | 5,817 |

llama.cpp 的 prefill 在 `llama-bench` 里约 2700 token/s（ubatch 2048）。启动后的第一个长 prompt 会慢一次
（8006 token 用了 6.1 秒）。全部原始数据、llama.cpp 参数扫描和 3 bit 测速见 [docs/results.md](docs/results.md)。

## 硬件与环境要求

- **一台 DGX Spark**（或其他 128 GB 统一内存的 GB10 机器），DGX OS，CUDA 13 位于 `/usr/local/cuda`
  （实测环境：驱动 580.178.04，Python 3.12）。
- **机器上不要有别的大任务。** 加载后服务占约 65 GB 显存，CPU 和 GPU 共用同一块内存。
- **磁盘：** `~/qwen4-spark` 下约 80 GB（基础权重 47 GB，改写出的分片 15 GB，改动张量 5 GB，虚拟环境和内核）。
- **下载量：** 基础权重约 47 GB，改动张量约 4.4 GB，草稿模型约 0.8 GB，Python 包数 GB。
- 需要 `git`、带 `venv` 的 `python3`，能访问 ModelScope、Hugging Face 和 GitHub（可用镜像，见[常见问题](#常见问题)）。

## 快速开始

```bash
git clone https://github.com/PenK1nG/Qwen4-35B-A3B-Heretic-1x-DGX-Spark.git
cd Qwen4-35B-A3B-Heretic-1x-DGX-Spark

./scripts/install.sh           # 固定版本的引擎和依赖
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

**`install.sh`** 克隆 Hibana 的 `4073e1f` 提交，按 [`requirements.txt`](requirements.txt)（实测版本）以 `--no-deps`
安装：torch 2.13 声明需要 `triton==3.7.1`，而 Hibana 固定 3.8.0，依赖解析器会拒绝这组版本。Hibana 编译内核需要
Python 头文件，系统没有时脚本会免 root 解包。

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
| `MAX_JOBS` | 预编译最多 12，启动时 4 | 同时编译数，每个 3–5 GB |

引擎参数在 [`config/hibana.env`](config/hibana.env)，shell 里设置的同名变量优先。

| 参数 | 值 | 说明 |
| --- | --- | --- |
| `HIBANA_KV_POOL_TOKENS` | 300000 | 所有请求共享的上下文缓存（单请求最长 262,144） |
| `HIBANA_HOST_FLOOR_GIB` | 10 | 留给系统其他部分的内存 |
| `HIBANA_SPEC` | 12 | 每步最长草稿 |
| `HIBANA_VISION` | 0 | 图片输入关闭，未试过 |
| `HIBANA_MAX_BATCH` | 4（默认） | 同时处理的请求数；**小于 3 时无法启动** |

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
- 多请求并发：以上数字全部是单请求。
- 模型质量：没有对 NVFP4 版做困惑度或榜单评测，只做了精确改写测试、工具调用和上面的量化器对比。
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
