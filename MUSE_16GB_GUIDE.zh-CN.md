# Muse-Glimmer 1.5 30B · 16 GB 显存 256K 完整指南

**简体中文** · [English](MUSE_16GB_GUIDE.md) · [配置模板与工具](examples/muse-16gb-256k/) · [返回 README](README.md)

本分支（`muse-16gb-256k`）基于上游 [`Niko1221/Strata`](https://github.com/Niko1221/Strata)（`v0.2.41` / Engine `0.1.93`），针对 **16 GB NVIDIA 显卡（Ada / SM89+，尤其 Windows WDDM）** 运行 **Muse-Glimmer 1.5 30B** 做了多项 **opt-in CUDA 优化**，在不损失模型质量（严格 `0.000000` KLD）的前提下，把 **256K 长上下文 + 0 显存 CPU Vision + 动态草稿换出** 真正跑到了日常可用状态。

---

## 1. 一句话效果与硬件门槛

- **核心收益**：
  - 启动显存由 `14.54 GiB`（仅 `6/13` 层 KV 在显存，且存在 WDDM 溢出）降至 **`13.45 GiB`**（**`13/13` 层 `Q8_0` 全局 KV 全显存驻留，0 MiB WDDM 溢出**）。
  - 支持 **`--ctx 262144`（256K）+ `--mmproj ... --vision-mode cpu`（0 额外显存 CPU 视觉）**，短/中上下文保留 DFlash-2 投机加速，超过阈值后在 `~5–9 ms` 内零拷贝卸载草稿显存以跑满 256K。
  - 修复 Strata Web UI 对 `family === "muse"` 隐藏 `Max` 按钮、强制发送 `high (256)` 而非 `xhigh (512)` 的问题（已单独向上游提交 [PR #11573](https://github.com/Niko1221/Strata/pull/11573)）。
  - 与上游官方 `0.1.93` 在严格无损配置下达到 **`mean_KLD = 0.000000`、`max|dLogit| = 0.00000`**。
- **实测环境**：NVIDIA GeForce RTX 4070 Ti SUPER 16 GB（SM89）、32 GB 系统内存、Intel Core i5-14600KF、Windows 11（WDDM）、驱动 621.47、CUDA 13.0.88、MSVC 19.41。
- **适用范围**：推荐 **16 GB 及以上 NVIDIA GPU（SM89+ Ada 架构收益最大）**，Windows WDDM 下改善最明显；默认路径与上游完全一致，所有引擎优化均需显式开启。

### 1.2 测试模型与下载地址

本指南全部实测与 [2.3 节鹈鹕 SVG 展示](#23-生成效果展示纯-svg-鹈鹕骑自行车单发原始输出) 使用的是社区后训练模型 **`Muse-Glimmer-1.5-30B-Coder393-EfficientThink`**（Apache-2.0，基于 [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)）：

- **Hugging Face**：[`nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink)（`GGUF/` 目录）
- **ModelScope（魔搭社区）**：[`Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`](https://modelscope.cn/models/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink)（`GGUF/` 目录）

| 用途 | `GGUF/` 目录下的精确文件名 | 大小 |
| --- | --- | ---: |
| 主模型（3-bit 混合量化） | `Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf` | `12.87 GiB` (`3.964 bpw`) |
| DFlash-2 草稿（方案 A 直接用 / 方案 B 转换输入） | `dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-Q4_K_M.gguf` | `1.53 GiB` |
| 视觉投影（`--vision-mode cpu`，0 额外显存） | `mmproj-Muse-Glimmer-1.5-30B-Coder393-EfficientThink-BF16.gguf` | `3.59 GiB` |

> **通用性说明**：本分支全部引擎算子与显存优化面向整个 **Muse-Glimmer 1.5 30B** 架构系列（不局限于 `Coder393`），同样兼容以下官方与社区 GGUF 权重：
> - [`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)（Strata 官方推荐：`IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S`）
> - [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
> - [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

---

## 2. 实测性能与质量对比

测试固定条件：
- 主模型：`Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf`
- 推理强度：`xhigh`（Reasoning strength `512`）
- KV 缓存：全局 KV `q8_0`，滑动窗口 KV（SWA）FP16
- 单并发（`--parallel 1`）

### 2.1 速度与显存对比（RTX 4070 Ti SUPER 16 GB）

| 指标 / 场景 | 上游原版 (`0.1.91` / `0.1.93`) | 本分支 V0.6（`Q4_K_M` 草稿, `swap=32K`） | 本分支 V0.6（`Q2_K` 草稿, `swap=100K`） |
| --- | ---: | ---: | ---: |
| **启动显存** | `14.54 GiB`（`6/13` KV 在显存，有 WDDM 溢出） | 弹性 VMM，0 溢出 | **`13.45 GiB`**（`13/13` KV 在显存，净省 `1.09 GiB`） |
| **短代码 / 2.4K Decode** | `51–59 tok/s` | **`168–180 tok/s`**（草稿常驻） | **`168–180 tok/s`**（草稿常驻，256/256 逐字一致） |
| **64K Prefill / Decode** | — | 切至 Mode B | **`1,582 tok/s (41s)` / `80–322 tok/s`**（草稿常驻） |
| **96K Prefill / Decode** | `~10 tok/s` | 切至 Mode B | **`1,464 tok/s (67s)` / `77.2 tok/s`**（草稿常驻） |
| **128K Prefill / Decode** | `178 tok/s (~12 min)` / `7.98 tok/s` | `1,403.8 tok/s (93.4s)` / `52.04 tok/s` (`c512`)* | **`1,359 tok/s (96.4s)` / `40.2–47.4 tok/s`**（`5.1 ms` 换出） |
| **245K 大海捞针 (`245,063` tok, `--suffix 0`)** | 不可用 / 极慢 | — | **`1,103.4 tok/s` Prefill / `33.07 tok/s` 纯 `T=1` Decode**（`PASS_NEEDLE: True`, 0 NaN） |

> \* 注：单独开启 `--prefill-chunk 512`（不加 `GLIMMER_FP8_MICROCHUNK=256`）会产生 FP8 激活缩放漂移（`KLD ≈ 0.0245`）。**强烈建议搭配 `GLIMMER_FP8_MICROCHUNK=256`** 以保持严格 `0.000000` KLD 无损。

### 2.2 质量与跨引擎对账验证

| 检查项 | 结果 | 说明 |
| --- | --- | --- |
| **S1 多长度 KLD 体检（300–136K，共 7 档）** | `mean_KLD = 0.000000`, `max\|dLogit\| = 0.00000` | `GLIMMER_SWA_SPLITS_T1=8` 下与上游 `0.1.93` 严格逐位等价（`V0.6+Q4` 与 `V0.6+Q2` 一致） |
| **S3 `mid_gen` 102K 卸载与双次往返重载** | `100%` 逐 Token 一致（`exact=True`），`0 B` 泄漏 | 显存严格回落 `13.45 → 13.14 → 13.45 → 12.53 → 13.45 GiB` |
| **S4 非贪心分布检验（N=120 种子）** | `p = 1.000`（无统计差异） | `V0.6+Q2_K` vs 上游 `0.1.93+Q4_K_M`，16-token TVD `0.0500 / 0.1380` |
| **S6 `Q8_MAGIC` 全 4 字节穷举校验** | `67,108,864 / 67,108,864`（100.000000%） | SM89 GPU 实测零 ULP 差异 |
| **10 题高难编程 A/B vs `llama.cpp b13638`** | 双方均为 **`8 / 10`**（未截断题 **`8 / 8 = 100%`**） | 同 `Q3_LynnStyle`、`xhigh`、`min_p=0.05`、`max_tokens=12288`：Strata V0.6 @ 256K 均速 **`85.3 tok/s`**；`llama.cpp` @ 32K 均速 `64.0 tok/s`（192K `-ngl 50` 仅 `14.6 tok/s`） |

### 2.3 生成效果展示：纯 SVG 鹈鹕骑自行车（单发原始输出）

![鹈鹕骑自行车 SVG 动画预览](examples/muse-16gb-256k/showcase/pelican-preview.gif)

- **在线动态预览**：[点击打开交互式动画（htmlpreview）](https://htmlpreview.github.io/?https://github.com/cyx0215/Strata/blob/muse-16gb-256k/examples/muse-16gb-256k/showcase/pelican-riding-bicycle.html)
- **原始单文件 HTML（未人工修改）**：[`examples/muse-16gb-256k/showcase/pelican-riding-bicycle.html`](examples/muse-16gb-256k/showcase/pelican-riding-bicycle.html)（552 行，纯离线 HTML/SVG/CSS/JS，含两段骨骼 IK 脚踏联动、`requestAnimationFrame`、速度滑杆、车铃互动与空格暂停/播放）
- **生成来源**：由 `Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle` 在本分支 Strata V0.6（`256K` 上下文 + `Q2_K` 草稿 + Web UI `xhigh (512)`）上**单发直出**（连续 3 组独立种子 **3/3 成功**，生成速度 `86.3–95.7 tok/s`）。

---

## 3. 核心优化与 opt-in 开关速查

不传以下参数/环境变量时，引擎默认行为与上游 `0.1.93` 完全一致。

| 参数 / 环境变量 | 推荐值（无损） | 分类 | 作用说明 |
| --- | --- | --- | --- |
| `--draft-swap-ctx` | `32768` (`Q4_K_M`) / `102400` (`Q2_K`) | **推荐** | 超过该上下文时零拷贝卸载 DFlash-2 草稿权重以腾出显存给 KV（支持解码中途 `mid_gen` 卸载） |
| `GLIMMER_DRAFT_RELOAD_CTX` | `28672` (`Q4_K_M`) / `94208` (`Q2_K`) | **推荐** | 回到短会话且低于该阈值时重载草稿权重，形成滞回区间避免抖动 |
| `--prefill-chunk 512` | `512` | **推荐** | 更大预填充块以提升长文本 Prefill 吞吐（**必须**搭配下一行 `GLIMMER_FP8_MICROCHUNK=256`） |
| `GLIMMER_FP8_MICROCHUNK` | `256` | **必开（配合 `chunk=512`）** | 每 256 行独立计算 Ada FP8 激活缩放系数、仅复用权重面板，消除 `c512` 数值漂移（恢复 `0.000000` KLD） |
| `GLIMMER_KV_LDG` | `1` | **推荐（无损）** | `Q8_0` KV 读取改用只读缓存 `__ldg` 替代 `__ldcs` |
| `GLIMMER_Q8_MAGIC` | `1` | **推荐（无损）** | Split-K 中的 FP16 魔数 `Q8_0` 反量化（全 4 字节 6,710 万组逐位一致） |
| `GLIMMER_FAST_SPLIT_REDUCE` | `1` | **推荐（无损）** | Split 归约阶段 0-ULP warp 并行 max 与 64 线程并行 `expf` |
| `GLIMMER_SWA_SPLITS_T1` | `8`（默认） | **推荐（保持 8）** | `T=1` 时保持 8 路 SWA 分片以严格对齐上游 `0.1.93`（设为 `32` 略快 `0.35 ms/轮` 但会引入 `~2e-3` FP16 Split-K 舍入差） |
| `GLIMMER_SPLITK_ROWTILE` | `4`（默认） | 保持默认 / 实验 | `8` / `16` 为实验项，可减少常驻草稿下部分重复扫描，但会改变 FP16 累加顺序 |
| `GLIMMER_WIDE_SPLITK` | `0`（默认） | 实验 / 关闭 | 将 Split-K 扩展到 `T<=64` 校验路径，默认关闭以保严格对齐 |
| `GLIMMER_WDDM_RESERVE_FIX` | `0`（默认） | 实验 / 关闭 | 修复 WDDM 预留抵消的历史开关；在启用 M1 弹性 VMM + `--draft-swap-ctx` 时保持 `0` |
| `GLIMMER_ADAPTIVE_DRAFT` | `0`（默认） | 实验 / 关闭 | 基于 EWMA 接受率的自适应草稿旁路；线上配置保持关闭 |

> [!WARNING]
> **重要避坑**：上游和本分支在单独使用 `--prefill-chunk 512`（未设置 `GLIMMER_FP8_MICROCHUNK=256`）时，都会因整个 512 行块共享 FP8 激活缩放而产生数值漂移（`mean_KLD ≈ 0.0245`、`max|dLogit| ≈ 3.64`）。使用 `--prefill-chunk 512` 时请务必同时设置 `GLIMMER_FP8_MICROCHUNK=256`。

---

## 4. 三步从源码编译与运行

### 步骤 1：准备环境
- **Windows x64**：
  - Visual Studio 2022（MSVC，启动 **x64 Native Tools Command Prompt** 或先调用 `vcvars64.bat`）
  - **CUDA 13.0+**（注意：Windows 上 CUDA 12.5 的 `cudafe++` 会崩溃，请使用 CUDA 13.0+）
  - CMake 与 Ninja
- **Linux x64**：GCC + CUDA 13.0+ + CMake + Ninja

### 步骤 2：编译 `strata-glimmer`

```powershell
# RTX 40 系 (Ada) 用 89；RTX 30 系 (Ampere) 用 86；RTX 50 系 (Blackwell) 用 120
cmake -S engine/src/glimmer -B build/sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/sm89 --target strata-glimmer -j 4
```

编译产物位于 `build/sm89/strata-glimmer.exe`（Linux 为 `build/sm89/strata-glimmer`）。

### 步骤 3：选择方案并启动服务

提供两套已脱敏配置模板，均位于 [`examples/muse-16gb-256k/`](examples/muse-16gb-256k/)：

- **方案 A（零额外转换，直接开箱）**：使用官方 `DFlash-2 Q4_K_M` 草稿 + [`config.q4-draft.example.json`](examples/muse-16gb-256k/config.q4-draft.example.json)（`--draft-swap-ctx 32768`）。
- **方案 B（16 GB 强推，草稿常驻直达 100K）**：先用仓库自带的 Cleanroom 工具 [`examples/muse-16gb-256k/quant_dflash.cpp`](examples/muse-16gb-256k/quant_dflash.cpp) 把你本机下载的 `DFlash-2 Q4_K_M` 转成 `Q2_K`（`1,501.5 MiB → 836.7 MiB`，净省 `664.8 MiB` 显存），再配合 [`config.q2-draft.example.json`](examples/muse-16gb-256k/config.q2-draft.example.json)（`--draft-swap-ctx 102400`）。编译与量化命令见 [`examples/muse-16gb-256k/README.md`](examples/muse-16gb-256k/README.md)。

复制对应模板并把所有 `<PATH_TO_...>` 占位符替换为你本机的实际路径后，启动服务：

```powershell
# 方式 1：直接通过 Python server 启动
cd terminal
python -m serve.server --engine strata --config <你的配置路径>.json --host 127.0.0.1 --port 8097

# 方式 2：通过 Strata Control CLI 创建 profile 并启动
strata profile create muse-256k --from-config <你的配置路径>.json
strata runtime start --profile muse-256k --wait 180
```

> 安全提示：请保持监听 `127.0.0.1`，除非你明确需要局域网/公网访问并配置了 API Key。

---

## 5. 客户端与 Coding Harness 接入建议

启动后默认提供：
- **Web UI**：`http://127.0.0.1:8097`
- **OpenAI 兼容接口**：`/v1/chat/completions`、`/v1/responses`
- **Anthropic 兼容接口**：`/v1/messages`

三个实用避坑建议：
1. **挂上 CPU Vision（`--mmproj ... --vision-mode cpu`）**：实测 **0 字节额外显存**，避免 Coding Harness 传入截图时被服务端静默替换为 `[image omitted: this server has no image encoder]`。
2. **设置 `"answer_room": false`**：服务端默认 `answer_room: true` 会在 `max_tokens=8192` 时把思考上限硬切到 `6144`，关闭可避免长思考被截断。
3. **推荐采样参数**：`temperature=1.0, top_p=0.95, top_k=64, min_p=0.05`，`reasoning_effort="xhigh"`（与 `llama.cpp` 基准对齐；Web UI 默认保留原有 `high`，在设置抽屉中手动选择 `Max` 即可发送 `xhigh (512)`）。

---

## 6. 已知限制、Cleanroom 与致谢

- **已知限制**：
  - 仅修改 CUDA `strata-glimmer` 引擎与 Web UI；HIP / SYCL / Metal 后端未改动。
  - 实测仅覆盖 Windows 11 + RTX 4070 Ti SUPER（SM89）；Linux 与其他 SM 架构（`86` / `120` 等）尚未在本分支真机验证。
  - 当前未提供预编译二进制与派生权重文件，请按第 4 节自行编译与转换。
- **Cleanroom 校验**：`python tools/check_no_ggml.py --sources` 与 `python tools/check_no_mmq.py` 均通过（`0 problem(s)`，zero `ggml`/`llama.cpp`/`MMQ`/`MITNC-1.0`）。
- **致谢与上游**：
  - 推理框架基于 [`Niko1221/Strata`](https://github.com/Niko1221/Strata)（MIT 许可证）；Web UI `xhigh (512)` 修复已提交上游 [PR #11573](https://github.com/Niko1221/Strata/pull/11573)。
  - 实测底座模型为 [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)（Apache-2.0），`Coder393-EfficientThink` 后训练与 `Q3_LynnStyle` 量化来自 [`nerkyor`](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink) / [`Merkyor`](https://modelscope.cn/models/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink)。
  - 完整 V0.1–V0.6 研发与审计过程见 [`HANDOFF.md`](HANDOFF.md)。
