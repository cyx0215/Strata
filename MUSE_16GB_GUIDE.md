# Muse-Glimmer 1.5 30B · 16 GB / 256K Guide

[简体中文](MUSE_16GB_GUIDE.zh-CN.md) · **English** · [Templates & Tool](examples/muse-16gb-256k/) · [Back to README](README.md)

This branch (`muse-16gb-256k`) is based on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.41` / Engine `0.1.93`). It adds **opt-in CUDA optimizations** for running **Muse-Glimmer 1.5 30B** on **16 GB NVIDIA GPUs (Ada / SM89+, especially Windows WDDM)**, making **256K context + 0-VRAM CPU Vision + dynamic DFlash-2 draft swapping** practical with strict `0.000000` KLD lossless parity vs upstream.

---

## 1. Summary & Hardware Requirements

- **Key gains**:
  - Startup VRAM reduced from `14.54 GiB` (only `6/13` global KV layers in VRAM with WDDM spill) to **`13.45 GiB`** (**`13/13` full-VRAM `Q8_0` global KV, `0 MiB` WDDM overflow**).
  - Enables **`--ctx 262144` (256K) + `--mmproj ... --vision-mode cpu` (0 extra VRAM)**: keeps DFlash-2 speculative decoding resident for short/mid contexts, then offloads draft weights in `~5–9 ms` (zero-copy) past the threshold to fit the full 256K KV cache.
  - Fixes the Strata Web UI bug where `family === "muse"` hid the `Max` button and sent `high (256)` instead of `xhigh (512)` (also submitted upstream as [PR #11573](https://github.com/Niko1221/Strata/pull/11573)).
  - Matches upstream `0.1.93` with **`mean_KLD = 0.000000` and `max|dLogit| = 0.00000`** in the recommended lossless configuration.
- **Measured hardware**: NVIDIA GeForce RTX 4070 Ti SUPER 16 GB (SM89), 32 GB RAM, Intel Core i5-14600KF, Windows 11 (WDDM), driver 621.47, CUDA 13.0.88, MSVC 19.41.
- **Target audience**: 16 GB+ NVIDIA GPUs (biggest gains on Ada SM89+ and Windows WDDM). All engine optimizations are **opt-in**; omitting the flags preserves upstream default behavior.

### 1.2 Models Used & Download Links

All benchmarks and the [Section 2.3 Pelican SVG showcase](#23-output-showcase-pure-svg-pelican-riding-a-bicycle-single-shot-raw-output) in this guide use the community post-trained model **`Muse-Glimmer-1.5-30B-Coder393-EfficientThink`** (Apache-2.0, based on [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)):

- **Hugging Face**: [`nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink) (`GGUF/` folder)
- **ModelScope**: [`Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`](https://modelscope.cn/models/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink) (`GGUF/` folder)

| Role | Exact Filename under `GGUF/` | Size |
| --- | --- | ---: |
| Main model (3-bit mixed quant) | `Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf` | `12.87 GiB` (`3.964 bpw`) |
| DFlash-2 draft (Option A directly / Option B input) | `dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-Q4_K_M.gguf` | `1.53 GiB` |
| Vision projector (`--vision-mode cpu`, 0 extra VRAM) | `mmproj-Muse-Glimmer-1.5-30B-Coder393-EfficientThink-BF16.gguf` | `3.59 GiB` |

> **Broader compatibility**: All engine kernels and VRAM optimizations on this branch target the **Muse-Glimmer 1.5 30B** architecture family as a whole (not just `Coder393`), so they also work with official and community GGUFs:
> - [`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (Strata's default recommendation: `IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S`)
> - [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
> - [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

---

## 2. Measured Benchmarks & Quality Audit

Fixed test setup:
- Main model: `Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf`
- Reasoning effort: `xhigh` (Reasoning strength `512`)
- KV cache: global KV `q8_0`, sliding-window attention (SWA) KV FP16
- Concurrency: single slot (`--parallel 1`)

### 2.1 Speed & VRAM (RTX 4070 Ti SUPER 16 GB)

| Metric / Workload | Upstream (`0.1.91` / `0.1.93`) | This Branch V0.6 (`Q4_K_M` draft, `swap=32K`) | This Branch V0.6 (`Q2_K` draft, `swap=100K`) |
| --- | ---: | ---: | ---: |
| **Startup VRAM** | `14.54 GiB` (`6/13` KV in VRAM, WDDM spill) | Elastic VMM, `0` spill | **`13.45 GiB`** (`13/13` KV in VRAM, saves `1.09 GiB`) |
| **Short code / 2.4K Decode** | `51–59 tok/s` | **`168–180 tok/s`** (draft resident) | **`168–180 tok/s`** (draft resident, 256/256 exact vs upstream) |
| **64K Prefill / Decode** | — | Switches to Mode B | **`1,582 tok/s (41s)` / `80–322 tok/s`** (draft resident) |
| **96K Prefill / Decode** | `~10 tok/s` | Switches to Mode B | **`1,464 tok/s (67s)` / `77.2 tok/s`** (draft resident) |
| **128K Prefill / Decode** | `178 tok/s (~12 min)` / `7.98 tok/s` | `1,403.8 tok/s (93.4s)` / `52.04 tok/s` (`c512`)* | **`1,359 tok/s (96.4s)` / `40.2–47.4 tok/s`** (`5.1 ms` offload) |
| **245K NIAH (`245,063` tok, `--suffix 0`)** | Unusable / very slow | — | **`1,103.4 tok/s` prefill / `33.07 tok/s` pure `T=1` decode** (`PASS_NEEDLE: True`, 0 NaN) |

> \* Note: enabling `--prefill-chunk 512` alone (without `GLIMMER_FP8_MICROCHUNK=256`) causes FP8 activation-scale drift (`KLD ≈ 0.0245`). **Always pair it with `GLIMMER_FP8_MICROCHUNK=256`** for strict `0.000000` KLD lossless parity.

### 2.2 Quality & Cross-Engine Audit

| Check | Result | Details |
| --- | --- | --- |
| **S1 Multi-length KLD (300 to 136K, 7 lengths)** | `mean_KLD = 0.000000`, `max\|dLogit\| = 0.00000` | With `GLIMMER_SWA_SPLITS_T1=8`, bit-exact vs upstream `0.1.93` (for both `Q4_K_M` and `Q2_K` drafts) |
| **S3 `mid_gen` 102K offload & double reload** | `100%` token-exact (`exact=True`), `0 B` leak | VRAM returns cleanly: `13.45 → 13.14 → 13.45 → 12.53 → 13.45 GiB` |
| **S4 Non-greedy distribution (N=120 seeds)** | `p = 1.000` (no significant diff) | `V0.6+Q2_K` vs upstream `0.1.93+Q4_K_M`, 16-token TVD `0.0500 / 0.1380` |
| **S6 `Q8_MAGIC` full 4-byte exhaustive check** | `67,108,864 / 67,108,864` (100.000000%) | Verified on SM89 GPU with 0 ULP difference |
| **10-problem hard coding A/B vs `llama.cpp b13638`** | Both **`8 / 10`** (`8 / 8 = 100%` non-truncated) | Same `Q3_LynnStyle`, `xhigh`, `min_p=0.05`, `max_tokens=12288`: Strata V0.6 @ 256K averaged **`85.3 tok/s`** vs `llama.cpp` `64.0 tok/s` @ 32K (`14.6 tok/s` @ 192K `-ngl 50`) |

### 2.3 Output Showcase: Pure SVG Pelican Riding a Bicycle (Single-Shot Raw Output)

![Pelican Riding a Bicycle SVG animation preview](examples/muse-16gb-256k/showcase/pelican-preview.gif)

- **Live interactive preview**: [Open animated preview via htmlpreview](https://htmlpreview.github.io/?https://github.com/cyx0215/Strata/blob/muse-16gb-256k/examples/muse-16gb-256k/showcase/pelican-riding-bicycle.html)
- **Raw standalone HTML (unmodified)**: [`examples/muse-16gb-256k/showcase/pelican-riding-bicycle.html`](examples/muse-16gb-256k/showcase/pelican-riding-bicycle.html) (552 lines, pure offline HTML/SVG/CSS/JS with 2-segment leg IK, `requestAnimationFrame`, speed slider, clickable bell, and Spacebar pause/resume)
- **Provenance**: Generated in a single shot (no hand editing) by `Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle` on Strata V0.6 (`256K` context + `Q2_K` draft + Web UI `xhigh (512)`); **3/3 consecutive independent seeds succeeded** at `86.3–95.7 tok/s`.

---

## 3. Core Optimizations & Opt-In Flags

When these flags/env vars are omitted, the engine runs the exact upstream `0.1.93` default path.

| Flag / Env Var | Recommended (Lossless) | Category | Purpose |
| --- | --- | --- | --- |
| `--draft-swap-ctx` | `32768` (`Q4_K_M`) / `102400` (`Q2_K`) | **Recommended** | Offloads DFlash-2 draft weights zero-copy past this context (supports `mid_gen` offload during decode) |
| `GLIMMER_DRAFT_RELOAD_CTX` | `28672` (`Q4_K_M`) / `94208` (`Q2_K`) | **Recommended** | Reloads draft weights when returning below this threshold (hysteresis prevents thrashing) |
| `--prefill-chunk 512` | `512` | **Recommended** | Larger prefill chunk for higher throughput (**must** pair with `GLIMMER_FP8_MICROCHUNK=256`) |
| `GLIMMER_FP8_MICROCHUNK` | `256` | **Required w/ `chunk=512`** | Computes independent Ada FP8 activation scales per 256 rows while reusing the weight panel; eliminates `c512` drift (`0.000000` KLD) |
| `GLIMMER_KV_LDG` | `1` | **Recommended (lossless)** | Uses `__ldg` read-only cache loads instead of `__ldcs` for `Q8_0` KV |
| `GLIMMER_Q8_MAGIC` | `1` | **Recommended (lossless)** | FP16-magic `Q8_0` dequantization in Split-K (bit-exact across all 67,108,864 inputs) |
| `GLIMMER_FAST_SPLIT_REDUCE` | `1` | **Recommended (lossless)** | 0-ULP warp-parallel max and 64-thread parallel `expf` in split reduce |
| `GLIMMER_SWA_SPLITS_T1` | `8` (default) | **Recommended (keep 8)** | Keeps 8 SWA splits at `T=1` to match upstream `0.1.93` strictly (`32` saves `~0.35 ms/round` with `~2e-3` FP16 Split-K rounding) |
| `GLIMMER_SPLITK_ROWTILE` | `4` (default) | Default / Experimental | `8`/`16` reduce repeated scans while draft is resident but change FP16 reduction order |
| `GLIMMER_WIDE_SPLITK` | `0` (default) | Experimental / Off | Extends Split-K to `T<=64` verify path; keep `0` for strict parity |
| `GLIMMER_WDDM_RESERVE_FIX` | `0` (default) | Experimental / Off | Historical WDDM reserve override; keep `0` when using elastic VMM + `--draft-swap-ctx` |
| `GLIMMER_ADAPTIVE_DRAFT` | `0` (default) | Experimental / Off | EWMA acceptance-rate draft bypass; kept `0` in production config |

> [!WARNING]
> **Avoid FP8 drift**: using `--prefill-chunk 512` without `GLIMMER_FP8_MICROCHUNK=256` causes FP8 activation-scale drift (`mean_KLD ≈ 0.0245`, `max|dLogit| ≈ 3.64`) even on upstream `0.1.91`/`0.1.93`. Always set `GLIMMER_FP8_MICROCHUNK=256` alongside `--prefill-chunk 512`.

---

## 4. Build & Launch in 3 Steps

### Step 1: Prerequisites
- **Windows x64**: Visual Studio 2022 MSVC (`vcvars64.bat` / x64 Native Tools Command Prompt), **CUDA 13.0+** (note: CUDA 12.5 `cudafe++` crashes on Windows), CMake, Ninja.
- **Linux x64**: GCC, CUDA 13.0+, CMake, Ninja.

### Step 2: Build `strata-glimmer`

```powershell
# Use 89 for RTX 40-series (Ada), 86 for RTX 30-series (Ampere), 120 for RTX 50-series (Blackwell)
cmake -S engine/src/glimmer -B build/sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/sm89 --target strata-glimmer -j 4
```

Output binary: `build/sm89/strata-glimmer.exe` (or `build/sm89/strata-glimmer` on Linux).

### Step 3: Pick a Profile & Launch

Two sanitized config templates are provided in [`examples/muse-16gb-256k/`](examples/muse-16gb-256k/):

- **Option A (zero extra conversion)**: official `DFlash-2 Q4_K_M` draft + [`config.q4-draft.example.json`](examples/muse-16gb-256k/config.q4-draft.example.json) (`--draft-swap-ctx 32768`).
- **Option B (recommended for 16 GB, keeps drafting resident up to 100K)**: convert your local `DFlash-2 Q4_K_M` to `Q2_K` (`1,501.5 MiB → 836.7 MiB`, saves `664.8 MiB` VRAM) with the cleanroom tool [`examples/muse-16gb-256k/quant_dflash.cpp`](examples/muse-16gb-256k/quant_dflash.cpp), then use [`config.q2-draft.example.json`](examples/muse-16gb-256k/config.q2-draft.example.json) (`--draft-swap-ctx 102400`). Build and conversion commands are in [`examples/muse-16gb-256k/README.md`](examples/muse-16gb-256k/README.md).

Copy a template, replace all `<PATH_TO_...>` placeholders with your local paths, and start the server:

```powershell
# Option 1: launch directly with the Python server
cd terminal
python -m serve.server --engine strata --config <your-config>.json --host 127.0.0.1 --port 8097

# Option 2: register and launch via Strata Control CLI
strata profile create muse-256k --from-config <your-config>.json
strata runtime start --profile muse-256k --wait 180
```

> Keep `--host 127.0.0.1` unless you explicitly need LAN/remote access and configure an API key.

---

## 5. Client & Coding Harness Tips

Default endpoints once running:
- **Web UI**: `http://127.0.0.1:8097`
- **OpenAI-compatible API**: `/v1/chat/completions`, `/v1/responses`
- **Anthropic-compatible API**: `/v1/messages`

Three practical tips:
1. **Attach CPU Vision (`--mmproj ... --vision-mode cpu`)**: measured at **0 extra bytes of VRAM**, preventing coding harnesses from having attached screenshots silently replaced with `[image omitted: this server has no image encoder]`.
2. **Set `"answer_room": false`**: the server default (`true`) caps reasoning tokens to `6144` when `max_tokens=8192`; disabling it prevents premature reasoning truncation.
3. **Recommended sampling**: `temperature=1.0, top_p=0.95, top_k=64, min_p=0.05`, `reasoning_effort="xhigh"` (aligned with the `llama.cpp` benchmark; the Web UI keeps the existing `high` default and sends `xhigh (512)` when you select `Max` in the Settings drawer).

---

## 6. Known Limits, Cleanroom & Attribution

- **Known limits**:
  - CUDA `strata-glimmer` engine and Web UI only; HIP / SYCL / Metal backends are untouched.
  - Hardware-verified on Windows 11 + RTX 4070 Ti SUPER (SM89) only; Linux and other SM architectures (`86` / `120`) have not been hardware-verified on this branch.
  - No prebuilt binaries or derivative weight files are distributed; build and convert locally using Step 4.
- **Cleanroom**: `python tools/check_no_ggml.py --sources` and `python tools/check_no_mmq.py` both pass (`0 problem(s)`, zero `ggml`/`llama.cpp`/`MMQ`/`MITNC-1.0`).
- **Attribution**:
  - Engine based on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT license). The Web UI `xhigh (512)` fix is submitted upstream as [PR #11573](https://github.com/Niko1221/Strata/pull/11573).
  - Base model [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0); `Coder393-EfficientThink` post-training and `Q3_LynnStyle` quant by [`nerkyor`](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink) / [`Merkyor`](https://modelscope.cn/models/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink).
  - Full chronological engineering and audit notes are in [`HANDOFF.md`](HANDOFF.md).
