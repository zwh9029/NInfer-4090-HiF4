# NInfer-4090-HiF4

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![CUDA: sm_89](https://img.shields.io/badge/CUDA-sm__89-green.svg)](https://developer.nvidia.com/cuda-zone)
![Branch: NInfer-4090-HiF4](https://img.shields.io/badge/branch-NInfer--4090--HiF4-purple.svg)

> 语言：中文 | [English](README_EN.md)

本仓库是 [sergiuszm/ninfer-4090](https://github.com/sergiuszm/ninfer-4090) 的 fork，在 `NInfer-4090-HiF4`
分支上为 **Qwen3.8-27B** 增加了 **HiF4（HiFloat4, G=64）+ FP8 + MTP/DFlash2** 权重路径，并针对
大 token prefill 调整了 HiF4 Tensor Core 管线。引擎主体沿用上游：paged KV、兼容前缀复用、
CUDA Graphs、推测解码、推理强度控制、OpenAI / Anthropic 兼容 API、ReplaySSM 等能力均来自上游版本。

> 仓库只包含源码与转换工具，不包含模型权重或量化中间产物。上游引擎的完整文档与基准请以
> [上游 README](https://github.com/sergiuszm/ninfer-4090#readme) 为准。

## 目录

- [分支内容](#分支内容)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [从源码构建](#从源码构建)
- [模型与量化](#模型与量化)
- [模型权重包与评测](#模型权重包与评测)
- [性能数据](#性能数据)
- [已知限制](#已知限制)
- [参考资料与引用](#参考资料与引用)
- [致谢与许可证](#致谢与许可证)

## 分支内容

本分支基于上游 `7f47a622`（`origin/rtx4090-port`），在其上叠加三个提交：

| Commit | 内容 |
|---|---|
| `9f43dde2` | HiF4 FP8 MTP DFlash2 基线移植：新增 HiF4 G64 kernel、artifact 布局、绑定与转换脚本 |
| `2bcab133` | 大 token prefill 优化：调整 large-T MMA tile schedule，并用 `cp_async` 预取 weight meta |
| `1d4d3ef8` | 修复 MSVC 17.4 对 constexpr lambda 捕获的严格检查，仅影响编译 |

主要实现位于 `src/ops/linear/hif4/`：HiF4 权重以 `hif4-g64-v1` 布局存放在 NInfer v2 artifact 中，
kernel 在寄存器中把每 64 个权重解包为**位精确的 FP8 E4M3**，以 `mma.sync.m16n8k32` 在
sm89 Tensor Core 上执行，并折叠 E6M2 scale；激活按 token 量化为 FP8 E4M3，输出为 BF16。
该路径已接入 linear、linear_add、linear_swiglu、attn_input_proj 和 gdn_input_proj。

配套的转换脚本位于 `tools/convert/qwen3.8-27b/`：

- `pack_hif4_fp8.py` — 打包 HiF4 + FP8 基础 artifact
- `pack_hif4_fp8_mtp.py` — 打包带 MTP 的版本
- `append_dflash2_hif4.py` — 追加 DFlash2 companion 权重

**版本说明**：Windows 发布包 `ninfer-qwen38-hif4-windows-x64-0.6.1-hif4-sm89.zip` 中的可执行文件
是在 `2bcab133` 状态下构建的（构建时间早于 `1d4d3ef8`）；后者只修复编译问题，不改变推理数值。
仓库根目录的 `VERSION` 文件仍沿用上游的 `0.6.1-rtx3090`，发布包命名以 `-0.6.1-hif4-sm89` 为准。

## 环境要求

- **GPU**：RTX 4090 / 4090D / 4080 等 Ada 架构显卡，24 GB 显存，计算能力 `sm_89`。CUDA 架构硬性锁定为 89。
- **系统**：Windows 11 x64（发布包路径）；Linux / Docker 路径沿用上游说明。
- **源码构建**：CMake、Ninja、vcpkg（`x64-windows`）、Visual Studio 2022 + CUDA 12.9。
  本分支的 Windows 发布包即在该组合下编译（MSVC 14.34 / CUDA 12.9）；上游基线与 VS 2026 + CUDA 13.3 兼容。
- **模型**：约 21 GB 的 `qwen38_hif4_fp8_mtp_dflash2.ninfer`，需自行准备，不随仓库或发布包分发。
- **运行库**：Windows 上需安装 [VC++ 2022 x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)；
  发布包已附带 curl / ffmpeg / zlib 等 DLL。

## 快速开始

### Windows 发布包

解压发布包，把 `qwen38_hif4_fp8_mtp_dflash2.ninfer` 放在同一目录，然后双击：

- `run-qwen38-hif4.bat` — 174,848 token 上下文，单并发
- `run-qwen38-hif4-8k.bat` — 8K 上下文 × 4 并发

也可以把 `.ninfer` 文件拖到脚本上运行。服务启动后，OpenAI 兼容 API 地址为
`http://127.0.0.1:8080/v1`，加载 21 GB 权重并建立 CUDA Graph 通常需要 1–2 分钟。

脚本实际执行的命令如下，便于自定义：

```bat
ninfer-serve.exe qwen38_hif4_fp8_mtp_dflash2.ninfer ^
  --host 127.0.0.1 --port 8080 --model-id qwen3.8-27b ^
  --max-context 174848 --kv-capacity 174848 ^
  --max-concurrency 1 --max-pending-requests 2 --pending-timeout-ms 86400000 ^
  --prefill-chunk 2048 --kv-dtype rk4v4-e8 --spec dflash2 --draft-tokens 7
```

```bat
ninfer-serve.exe qwen38_hif4_fp8_mtp_dflash2.ninfer ^
  --host 127.0.0.1 --port 8080 --model-id qwen3.8-27b ^
  --max-context 8192 --kv-capacity 32768 ^
  --max-concurrency 4 --max-pending-requests 32 ^
  --prefill-chunk 2048 --kv-dtype rk4v4-e8 --spec dflash2 --draft-tokens 7
```

`--kv-dtype rk4v4-e8` 是压缩 KV 格式；遇到兼容性问题可退回 `--kv-dtype int8`，但显存占用会明显上升。
显存不足时优先降低 `--max-context` 和 `--kv-capacity`。

### CLI 与 API

```bat
ninfer.exe qwen38_hif4_fp8_mtp_dflash2.ninfer --spec dflash2 --draft-tokens 7
ninfer-perplexity.exe --help
```

服务端点、请求字段、推理强度与流式响应约定见上游文档：
[HTTP serving](https://github.com/sergiuszm/ninfer-4090/blob/rtx4090-port/docs/serving.md)、
[CLI](https://github.com/sergiuszm/ninfer-4090/blob/rtx4090-port/docs/cli.md)。

## 从源码构建

Windows（PowerShell）：

```powershell
$vcpkgToolchain = 'C:\path\to\vcpkg\scripts\buildsystems\vcpkg.cmake'

cmake -S . -B build-windows -G 'Visual Studio 17 2022' -A x64 `
  -DCMAKE_TOOLCHAIN_FILE="$vcpkgToolchain" `
  -DVCPKG_TARGET_TRIPLET=x64-windows `
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-windows --config Release --parallel
```

根目录的 `build-win.bat`、`ninja-build.bat`、`test-*.bat` 是开发时使用的本地辅助脚本，
内含本机绝对路径，直接运行前请按你的环境修改。Linux / Docker 构建说明见
[上游 README](https://github.com/sergiuszm/ninfer-4090#readme)。

## 模型与量化

HiF4 artifact 由外部量化流程生成：先得到每层权重的 HiF4 codes/meta 与 FP8 scale，再由转换脚本
封装为 NInfer v2 容器。脚本中的 `MODEL_DIR`、`QUANT_DIR`、`OUT_PATH` 目前是示例绝对路径
（如 `/root/autodl-tmp/...`），使用前需要按实际目录修改；仓库不提供量化输入或成品模型。

运行 HiF4 权重时请显式指定 `--kv-dtype rk4v4-e8` 与 `--spec dflash2 --draft-tokens 7`；
DFlash2 支持 1–15 个 draft token，7 是发布配置。上游的 INT8 / E8 KV 与 MTP3 配置针对原始
artifact，与本分支的 HiF4 artifact 不可直接互换。

## 模型权重包与评测

量化后的成品权重发布在 ModelScope：
[Qwen3.8-27B-HiF4-FP8-MTP-DFlash2](https://www.modelscope.cn/models/zwh9029/Qwen3.8-27B-HiF4-FP8-MTP-DFlash2)。
该单文件 artifact 内置 tokenizer、聊天模板、64 层主体权重和 DFlash2 / MTP 草稿模型；
**模型原生上下文上限为 262,144 tokens**。

量化方法：使用 320×8192 校准集，按敏感度在 17 GiB 预算内混合分配 HiF4 G64 与 FP8 E4M3
（71 个 FP8 张量 + 187 个 HiF4 张量）；HiGPTQ 做 G=64 groupwise Cholesky 误差补偿，
相对误差均值由 RTN 的 0.0705 降至 0.0454；DFlash2 草稿权重保留更高精度，
最终打包为 NInfer v512 容器（约 20.9 GB，SHA256 `7d927b46…38aaec42f`）。

### GPQA-Diamond 结果

在本地 RTX 4090（24 GB）上用 NInfer 服务完成 **GPQA-Diamond 全量 198 题**评测；
每题**仅计一次有效结果**，不做多次采样或投票，KV cache 使用量化 `rk4v4-e8`：

| 项目 | 本量化模型 | 原版 Qwen3.8-27B（官方） |
|---|---|---|
| 数据集 | GPQA-Diamond（198 题） | GPQA Diamond（官方榜单） |
| 完成 / 计分 | **198 / 198** | — |
| 正确 | **180 题** | — |
| 准确率 | **90.91%（180/198）** | **89.2** |
| KV cache | **量化：`rk4v4-e8`** | 未量化（BF16） |
| 推理硬件 | 本地 RTX 4090（24 GB） | 官方集群 |
| 评测方式 | 每题仅计一次有效结果，单样本 | 官方 pass@1 |

原版 89.2 来自 [Qwen 官方博客/模型卡](https://qwen.ai/blog?id=qwen3.8-flash-next&ref=cms.llms.blog)。
两者在推理引擎、硬件、KV 精度与评测设置上均不同，**不是等条件对比**；略高分数不代表能力超越原版。
评测协议：zero-shot CoT，选项随机打乱，提示词要求最后一行输出 `ANSWER: [LETTER]`；
`temperature=1.0`、`top_p=0.95`、`top_k=20`、`min_p=0`、`seed=42`、`enable_thinking=true`、
`max_tokens=122880`，单并发流式请求。198 题中 18 题答错、1 题长度截断、3 题未解析出答案，
共生成 3,060,950 tokens。评测脚本与逐题结果见 ModelScope 仓库 `eval/gpqa-diamond/`。

### 不同显存下的最大 KV 容量

| GPU 显存 | 推荐 KV 格式 | 最大可部署 KV 容量 | 依据 |
|---|---|---:|---|
| 24 GB（RTX 4090 / 4090D / 4080） | `rk4v4-e8` | **262,144 tokens** | 本地实测：KV runtime 5.08 GiB、启动余量 1.37 GiB，见 `docs/udp-fork-comparison.md` |
| 32 GB（如 RTX 5090） | `int8` 或 `rk4v4-e8` | **262,144 tokens** | 32 GB 可在 `int8` 下跑满原生上限，见 `docs/udp-fork-comparison.md`、`docs/maintainer/port-ledger.md` |

262,144 是模型自身的位置编码上限，`rk2v4-e8` 只换取更多启动余量而不增加可用上下文。
发布包中的 `run-qwen38-hif4.bat` 保守使用 174,848 tokens；如需用满 262,144，
把 `--max-context` 与 `--kv-capacity` 同时设为 `262144`。

## 性能数据

以下数字来自本分支 Windows 发布包 README 中记录的实测，非本 README 重新测量：

- 大 token prefill 相比 `9f43dde2` 基线提升约 **4%–8%**（kernel 级 15%–18%），输出与基线**位级一致**。
- AutoDL RTX 4090D、174,848 context 配置：744 token 短输入 prefill 约 **1,952 tok/s**，
  decode 约 **76–104 tok/s**（随上下文深度变化）。

上游 README 另给出原始 Qwen3.8-27B artifact 在 RTX 4090 上的结果，例如 MTP3 代码生成
148.6 tok/s、128K 大海捞针 1,561 tok/s prefill。两者模型 artifact 与量化格式不同，
不能直接横向比较；复现实验时请保持 `--prefill-chunk`、`--kv-dtype`、并发数和上下文长度一致。
基准工具与更详细的配置见 [bench/README.md](bench/README.md) 与
[上游性能文档](https://github.com/sergiuszm/ninfer-4090/blob/rtx4090-port/docs/performance.md)。

## 已知限制

- 仅支持 `sm_89`；3090（sm_86）、5090（sm_120）等显卡无法运行本分支发布的 Windows 二进制。
- 沿用单进程、单 GPU、单模型的设计；长上下文 profile 使用单并发，prefill 在各 lane 间串行。
- 发布包不包含模型文件；`tools/convert/...` 脚本需要外部量化输入，且路径为示例值。
- 上游引擎的问题请反馈到 [sergiuszm/ninfer-4090](https://github.com/sergiuszm/ninfer-4090/issues)；
  HiF4 分支特有的问题请在本 fork 中提出，并附上 commit、构建环境与完整启动参数。

## 参考资料与引用

HiF4 相关的格式定义与量化方法来自以下论文和开源项目，本分支在其基础上适配到 NInfer 的
sm89 FP8 / `mma.sync` 推理路径：

- **论文**：Yuanyong Luo et al., *HiFloat4 Format for Language Model Inference*, arXiv:2602.11287, 2026.
  本分支使用的 G=64 分组、E6M2 基础 scale、E1_8 / E1_16 两级微指数、S1P2 元素编码，以及
  HiGPTQ 量化校准方法，均出自该论文。
  [arXiv](https://arxiv.org/abs/2602.11287) · [PDF](https://arxiv.org/pdf/2602.11287)
- **官方量化库**：[GCC-HiFloat/HiFloat4-Quantization_Library](https://github.com/GCC-HiFloat/HiFloat4-Quantization_Library)
  （Apache-2.0），提供 HiFloat4 在 CUDA / Ascend 上的量化与伪量化参考实现。
- **同一实现的另一入口**：[global-computing-consortium/HiFloat4](https://github.com/global-computing-consortium/HiFloat4)
  （含 `hif4_gpu` / `hifx4_npu` 目录），用于核对编码语义与转换流程。
- **HiGPTQ**：论文中面向 HiF4 层次化块浮点结构的 GPTQ 改造；本分支不内置校准器，
  转换脚本处理的是由该方法产出的量化权重。

<details>
<summary>BibTeX</summary>

```bibtex
@misc{luo2026hifloat4formatlanguagemodel,
      title={HiFloat4 Format for Language Model Inference},
      author={Yuanyong Luo and Jing Huang and Yu Cheng and Ziwei Yu and Kaihua Tang and Xinda Ma and Xin Wang and Anping Tong and Guipeng Hu and Yun Xu and Mehran Taghian and Peng Wu and Guanglin Li and Yunke Peng and Tianchi Hu and Minqi Chen and Michael Bi Mi and Hu Liu and Xiping Zhou and Junsong Wang and Qiang Lin and Heng Liao},
      year={2026},
      eprint={2602.11287},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2602.11287},
}
```

</details>

如果还有其他被借鉴的仓库，请补充链接，我会一并写入本节。

## 致谢与许可证

本分支建立在上游工作之上，保持其贡献链：

- [Neroued/ninfer](https://github.com/Neroued/ninfer) — 原始引擎（RTX 5090 / sm_120a）
- [Don-Chad/ninfer-3090](https://github.com/Don-Chad/ninfer-3090) — SM86 兼容层、ReplaySSM 与 Qwen3.8 运行时
- [sergiuszm/ninfer-4090](https://github.com/sergiuszm/ninfer-4090) — 本 fork 的直接上游（sm_89 移植）
- [UDPSendToFailed/ninfer-4090](https://github.com/UDPSendToFailed/ninfer-4090) — 上游已合入的 E8 KV 等贡献

本仓库沿用上游许可证：Apache License 2.0，详见 [LICENSE](LICENSE)。
