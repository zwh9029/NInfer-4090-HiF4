# NInfer-4090-HiF4

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![CUDA: sm_89](https://img.shields.io/badge/CUDA-sm__89-green.svg)](https://developer.nvidia.com/cuda-zone)
![Branch: NInfer-4090-HiF4](https://img.shields.io/badge/branch-NInfer--4090--HiF4-purple.svg)

> Language: [中文](README.md) | English

This repository is a fork of [sergiuszm/ninfer-4090](https://github.com/sergiuszm/ninfer-4090).
On the `NInfer-4090-HiF4` branch it adds a **HiF4 (HiFloat4, G=64) + FP8 + MTP/DFlash2** weight path
for **Qwen3.8-27B**, along with a HiF4 Tensor Core pipeline tuned for large-token prefill.
The engine core is inherited from upstream: paged KV, compatible-prefix reuse, CUDA Graphs,
speculative decoding, reasoning-effort control, OpenAI/Anthropic-compatible APIs, and ReplaySSM.

> This repository contains source code and conversion tools only. Model weights and quantized
> intermediates are not distributed. For full upstream engine documentation and benchmarks, see the
> [upstream README](https://github.com/sergiuszm/ninfer-4090#readme).

## Contents

- [What this branch adds](#what-this-branch-adds)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Build from source](#build-from-source)
- [Model and quantization](#model-and-quantization)
- [Model weights and evaluation](#model-weights-and-evaluation)
- [Performance](#performance)
- [Known limitations](#known-limitations)
- [References and citation](#references-and-citation)
- [Credits and license](#credits-and-license)

## What this branch adds

This branch is based on upstream `7f47a622` (`origin/rtx4090-port`), with three commits on top:

| Commit | Description |
|---|---|
| `9f43dde2` | Baseline HiF4 FP8 MTP DFlash2 port: HiF4 G64 kernels, artifact layout, bindings, and conversion scripts |
| `2bcab133` | Large-token prefill optimization: retuned large-T MMA tile schedule and `cp_async` prefetch of weight metadata |
| `1d4d3ef8` | Fix for MSVC 17.4 strict constexpr lambda capture; build-only change |

The main implementation is in `src/ops/linear/hif4/`: HiF4 weights are stored in NInfer v2 artifacts
using the `hif4-g64-v1` layout. The kernel unpacks every 64 weights into **bit-exact FP8 E4M3**
in registers, executes `mma.sync.m16n8k32` on sm89 Tensor Cores, and folds in the E6M2 scale.
Activations are quantized per token to FP8 E4M3 and outputs are BF16. The path is wired into
linear, linear_add, linear_swiglu, attn_input_proj, and gdn_input_proj.

Conversion scripts live in `tools/convert/qwen3.8-27b/`:

- `pack_hif4_fp8.py` — pack a base HiF4 + FP8 artifact
- `pack_hif4_fp8_mtp.py` — pack a version with MTP weights
- `append_dflash2_hif4.py` — append DFlash2 companion weights

**Version note**: the executables in the Windows release package
`ninfer-qwen38-hif4-windows-x64-0.6.1-hif4-sm89.zip` were built at `2bcab133` (before `1d4d3ef8`);
the latter only fixes a build issue and does not change inference numerics. The `VERSION` file at the
repository root still carries the upstream value `0.6.1-rtx3090`; the release package naming
uses `-0.6.1-hif4-sm89`.

## Requirements

- **GPU**: RTX 4090 / 4090D / 4080 or another Ada card with 24 GB VRAM and compute capability `sm_89`.
  The CUDA architecture is locked to 89.
- **OS**: Windows 11 x64 for the release package; the Linux / Docker path follows upstream instructions.
- **Source build**: CMake, Ninja, vcpkg (`x64-windows`), Visual Studio 2022, and CUDA 12.9.
  The Windows release of this branch was built with exactly this combination (MSVC 14.34 / CUDA 12.9);
  the upstream base is also compatible with VS 2026 + CUDA 13.3.
- **Model**: `qwen38_hif4_fp8_mtp_dflash2.ninfer` (~21 GB), which you must prepare yourself; it is not
  distributed with the repository or release package.
- **Runtime**: install the [VC++ 2022 x64 redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)
  on Windows. The release package already bundles curl / ffmpeg / zlib DLLs.

## Quick start

### Windows release package

Extract the release package, put `qwen38_hif4_fp8_mtp_dflash2.ninfer` in the same directory, then run:

- `run-qwen38-hif4.bat` — 174,848-token context, single concurrency
- `run-qwen38-hif4-8k.bat` — 8K context with 4 concurrent slots

You can also drag a `.ninfer` file onto either script. Once the server starts, the OpenAI-compatible
API is available at `http://127.0.0.1:8080/v1`. Loading 21 GB of weights and building CUDA Graphs
typically takes 1–2 minutes.

These are the exact commands the scripts run, for customization:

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

`--kv-dtype rk4v4-e8` is a compressed KV format. If you hit compatibility issues, fall back to
`--kv-dtype int8`, which uses noticeably more VRAM. If VRAM is tight, lower `--max-context` and
`--kv-capacity` first.

### CLI and API

```bat
ninfer.exe qwen38_hif4_fp8_mtp_dflash2.ninfer --spec dflash2 --draft-tokens 7
ninfer-perplexity.exe --help
```

See the upstream docs for endpoints, request fields, reasoning effort, and streaming behavior:
[HTTP serving](https://github.com/sergiuszm/ninfer-4090/blob/rtx4090-port/docs/serving.md) and
[CLI](https://github.com/sergiuszm/ninfer-4090/blob/rtx4090-port/docs/cli.md).

## Build from source

Windows (PowerShell):

```powershell
$vcpkgToolchain = 'C:\path\to\vcpkg\scripts\buildsystems\vcpkg.cmake'

cmake -S . -B build-windows -G 'Visual Studio 17 2022' -A x64 `
  -DCMAKE_TOOLCHAIN_FILE="$vcpkgToolchain" `
  -DVCPKG_TARGET_TRIPLET=x64-windows `
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-windows --config Release --parallel
```

`build-win.bat`, `ninja-build.bat`, and `test-*.bat` in the repository root are local development
helpers with hardcoded absolute paths; edit them for your environment before running. For Linux /
Docker build instructions, see the [upstream README](https://github.com/sergiuszm/ninfer-4090#readme).

## Model and quantization

The HiF4 artifact is produced by an external quantization pipeline: first obtain HiF4 codes/meta
and FP8 scales for each layer, then let the conversion scripts wrap them into a NInfer v2 container.
`MODEL_DIR`, `QUANT_DIR`, and `OUT_PATH` in the scripts are currently example absolute paths
(e.g. `/root/autodl-tmp/...`), so update them before use. Neither quantization inputs nor a finished
model are provided here.

When running HiF4 weights, explicitly set `--kv-dtype rk4v4-e8` and `--spec dflash2 --draft-tokens 7`.
DFlash2 accepts 1–15 draft tokens; 7 is the release configuration. The upstream INT8 / E8 KV and
MTP3 profiles target the original artifact and are not interchangeable with this branch's HiF4 artifact.

## Model weights and evaluation

The quantized artifact is published on ModelScope:
[Qwen3.8-27B-HiF4-FP8-MTP-DFlash2](https://www.modelscope.cn/models/zwh9029/Qwen3.8-27B-HiF4-FP8-MTP-DFlash2).
This single file bundles the tokenizer, chat template, 64-layer target model, and the DFlash2 / MTP
drafter. **The model's native context limit is 262,144 tokens.**

Quantization: a 320×8192 calibration set drives sensitivity-based mixed precision (HiF4 G64 + FP8
E4M3) under a 17 GiB weight budget — 71 FP8 tensors and 187 HiF4 tensors. HiGPTQ applies G=64
groupwise Cholesky error compensation, reducing mean relative error from 0.0705 (RTN) to 0.0454.
DFlash2 draft weights keep higher precision. The result is packed as an NInfer v512 container
(~20.9 GB, SHA256 `7d927b46…38aaec42f`).

### GPQA-Diamond results

The full **198-question GPQA-Diamond** set was evaluated locally on an RTX 4090 (24 GB) through
NInfer. Each question has **one scored pass**; the KV cache uses quantized `rk4v4-e8`.

| Item | This quantized model | Original Qwen3.8-27B (official) |
|---|---|---|
| Dataset | GPQA-Diamond (198 questions) | GPQA Diamond (official leaderboard) |
| Completed / scored | **198 / 198** | — |
| Correct | **180** | — |
| Accuracy | **90.91% (180/198)** | **89.2** |
| KV cache | **quantized `rk4v4-e8`** | unquantized (BF16) |
| Hardware | local RTX 4090 (24 GB) | official cluster |
| Protocol | one scored pass per question | official pass@1 |

The 89.2 figure comes from the [Qwen official blog/model card](https://qwen.ai/blog?id=qwen3.8-flash-next&ref=cms.llms.blog).
Engine, hardware, KV precision, and evaluation settings differ, so this is **not a controlled
comparison**; the slightly higher score does not mean the quantized model surpasses the original.
Evaluation protocol: zero-shot CoT, shuffled choices, final line `ANSWER: [LETTER]`,
`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0`, `seed=42`, `enable_thinking=true`,
`max_tokens=122880`, single-concurrency streaming. Of the 198 questions, 18 were answered
incorrectly, 1 hit the length limit, and 3 had no parseable answer; 3,060,950 tokens were generated.
The evaluation script and per-question results are in the ModelScope repo under `eval/gpqa-diamond/`.

### Maximum KV capacity by VRAM

| GPU VRAM | Recommended KV format | Max deployable KV capacity | Evidence |
|---|---|---:|---|
| 24 GB (RTX 4090 / 4090D / 4080) | `rk4v4-e8` | **262,144 tokens** | Local measurement: 5.08 GiB KV runtime, 1.37 GiB startup slack; see `docs/udp-fork-comparison.md` |
| 32 GB (e.g. RTX 5090) | `int8` or `rk4v4-e8` | **262,144 tokens** | 32 GB fits the native limit even with `int8`; see `docs/udp-fork-comparison.md` and `docs/maintainer/port-ledger.md` |

262,144 is the model's own position-encoding ceiling; `rk2v4-e8` only buys more slack, not more
context. The shipped `run-qwen38-hif4.bat` conservatively uses 174,848 tokens. To use the full
262,144, set both `--max-context` and `--kv-capacity` to `262144`.

## Performance

The numbers below are from the Windows release README of this branch; they were not re-measured
for this document:

- Large-token prefill improves by roughly **4%–8%** over the `9f43dde2` baseline (15%–18% at the
  kernel level), with **bit-identical** outputs.
- On an AutoDL RTX 4090D with a 174,848-token context: a 744-token short-input prefill is about
  **1,952 tok/s**, and decode is roughly **76–104 tok/s** depending on context depth.

The upstream README also reports results for the original Qwen3.8-27B artifact on an RTX 4090,
such as 148.6 tok/s for MTP3 code generation and 1,561 tok/s prefill for a 128K needle-in-a-haystack
test. The two artifacts and quantization formats differ, so the numbers are not directly comparable.
When reproducing, keep `--prefill-chunk`, `--kv-dtype`, concurrency, and context length consistent.
See [bench/README.md](bench/README.md) and the
[upstream performance docs](https://github.com/sergiuszm/ninfer-4090/blob/rtx4090-port/docs/performance.md)
for benchmarking tools and detailed configurations.

## Known limitations

- Only `sm_89` is supported; the released Windows binaries will not run on 3090 (sm_86), 5090
  (sm_120), or other architectures.
- The single-process, single-GPU, single-model design is inherited; long-context profiles use one
  concurrency slot and prefill is serialized across lanes.
- The release package does not include a model file, and the `tools/convert/...` scripts require
  external quantization inputs with example paths.
- Report upstream engine issues to
  [sergiuszm/ninfer-4090](https://github.com/sergiuszm/ninfer-4090/issues). For HiF4-branch-specific
  issues, open an issue in this fork and include the commit, build environment, and full launch arguments.

## References and citation

The HiF4 format definition and quantization methods come from the following paper and open-source
projects; this branch adapts them to NInfer's sm89 FP8 / `mma.sync` inference path:

- **Paper**: Yuanyong Luo et al., *HiFloat4 Format for Language Model Inference*, arXiv:2602.11287, 2026.
  The G=64 grouping, E6M2 base scale, E1_8 / E1_16 micro-exponents, S1P2 element encoding, and the
  HiGPTQ calibration method used here all come from this paper.
  [arXiv](https://arxiv.org/abs/2602.11287) · [PDF](https://arxiv.org/pdf/2602.11287)
- **Official quantization library**:
  [GCC-HiFloat/HiFloat4-Quantization_Library](https://github.com/GCC-HiFloat/HiFloat4-Quantization_Library)
  (Apache-2.0), providing CUDA / Ascend reference implementations for HiFloat4 quantization and
  pseudo-quantization.
- **Another entry point to the same implementation**:
  [global-computing-consortium/HiFloat4](https://github.com/global-computing-consortium/HiFloat4)
  (with `hif4_gpu` / `hifx4_npu` directories), used to cross-check encoding semantics and conversion flow.
- **HiGPTQ**: the paper's GPTQ adaptation for HiF4's hierarchical block-floating-point structure.
  This branch does not embed the calibrator; the conversion scripts consume weights produced by that method.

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

If other repositories should be credited here, please send their links and they will be added.

## Credits and license

This branch builds on upstream work and preserves its contribution chain:

- [Neroued/ninfer](https://github.com/Neroued/ninfer) — original engine (RTX 5090 / sm_120a)
- [Don-Chad/ninfer-3090](https://github.com/Don-Chad/ninfer-3090) — SM86 compatibility layer, ReplaySSM, and Qwen3.8 runtime
- [sergiuszm/ninfer-4090](https://github.com/sergiuszm/ninfer-4090) — direct upstream of this fork (sm_89 port)
- [UDPSendToFailed/ninfer-4090](https://github.com/UDPSendToFailed/ninfer-4090) — E8 KV and other contributions merged upstream

This repository keeps the upstream license: Apache License 2.0. See [LICENSE](LICENSE).
