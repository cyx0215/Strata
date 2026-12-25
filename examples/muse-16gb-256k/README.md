# Muse-Glimmer 16 GB / 256K Config Templates & Tool

[简体中文指南](../../MUSE_16GB_GUIDE.zh-CN.md) · [English Guide](../../MUSE_16GB_GUIDE.md)

## Files / 文件说明

| File | Option | Description / 说明 |
| --- | --- | --- |
| `config.q4-draft.example.json` | **A — Zero conversion / 零转换** | Uses the official `DFlash-2 Q4_K_M` draft (`--draft-swap-ctx 32768`, `GLIMMER_DRAFT_RELOAD_CTX=28672`). Ready to use after replacing `<PATH_TO_...>` placeholders. |
| `config.q2-draft.example.json` | **B — Recommended / 16 GB 推荐** | Uses a locally converted `Q2_K` draft (`836.7 MiB`, saves `664.8 MiB` VRAM), keeping drafting resident up to `100K` (`--draft-swap-ctx 102400`, `GLIMMER_DRAFT_RELOAD_CTX=94208`). |
| `quant_dflash.cpp` | Tool for Option B / 方案 B 转换工具 | Standalone cleanroom GGUF re-quantizer using Strata's own `engine/src/glimmer/glimmer_host_dequant.hpp` (`Q4_K_M → q2k_all / q2k_hybrid / q3k_all`). |

## Optional: Convert `DFlash-2 Q4_K_M` → `Q2_K` / 可选：将草稿量化为 `Q2_K`

Compile from this directory (`examples/muse-16gb-256k/`):

**Windows (MSVC x64 Native Tools Command Prompt):**
```powershell
cl /O2 /std:c++17 /openmp /EHsc quant_dflash.cpp /Fe:quant_dflash.exe
.\quant_dflash.exe <PATH_TO_DFLASH2_Q4_K_M.gguf> <PATH_TO_OUTPUT_DFLASH2_Q2_K.gguf> q2k_all
```

**Linux (GCC):**
```bash
g++ -O3 -std=c++17 -fopenmp quant_dflash.cpp -o quant_dflash
./quant_dflash <PATH_TO_DFLASH2_Q4_K_M.gguf> <PATH_TO_OUTPUT_DFLASH2_Q2_K.gguf> q2k_all
```

Expected output: ~`1,501.5 MiB → 836.7 MiB` (saved `~664.8 MiB`), sampled `rel_rmse ≈ 0.049`, `0` non-finite weights (the tool automatically rejects same-file overwrite and any NaN/Inf weights).

> [!TIP]
> Never commit or redistribute your converted `.gguf` weights here — keep them locally alongside your original downloads.  
> 请将转换后的 `.gguf` 权重仅保存在本地，勿提交到代码仓库。
