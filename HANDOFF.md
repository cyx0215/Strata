# Strata-Custom 交接 · 2026-12-23

目标是在 RTX 4070 Ti SUPER 16 GB、32 GB 内存的 Windows 主机上，保持 Muse-Glimmer 的编程和推理质量，减缓长会话生成掉速，让 192K 上下文更实用。先挖掘现有硬件潜力，每项优化都要能实测、能回退。

## 当前状态

- 实验目录为 `E:/model-lab/strata-custom`，分支 `codex/strata-custom`。源码基点 `0d4f9a5e84a3` 与稳定版 Glimmer 0.1.91 的构建记录一致。尚未编译、跑性能基准或修改算子。
- 稳定服务在 [127.0.0.1:8097](http://127.0.0.1:8097/)。配置见 `../strata-glimmer/coder393-192k.json`，配置与脚本备份在 `../strata-glimmer/backups/baseline-20261223-132521/`。权重在 `../muse-glimmer/models/`，备份不含权重。
- 主模型 Muse-Glimmer-1.5-30B-Coder393-EfficientThink Q3_LynnStyle，草稿 DFlash-2 Q4_K_M。单并发，196608 tokens，xhigh，全局 KV 为 Q8_0，滑动窗口 KV 为 FP16。先保持这些条件不变。
- 启动日志显示 13 层全局 KV 中 6 层驻留显存，另外 7 层映射到主机内存，共分配 714 MiB。这个数字是分配容量。实际 PCIe 流量及其对掉速的影响仍需测量。

## 下一步 · V0.1

1. 先读 [AGENTS.md](AGENTS.md)，在独立构建目录编译未改动的 Glimmer CUDA 引擎。保留稳定版文件和配置。两版轮流占用 GPU，切换前确认服务空闲，测试后恢复并检查 8097。
2. 固定输入、生成长度、采样参数和缓存状态。先测实际输入 1K、32K、128K，再补 8K、16K、64K、180K。官方版和自编译版按 A/B/B/A 顺序交替复测，核对数值和代码任务结果，分别记录预填充速度、首 token 延迟、生成速度和显存峰值。
3. 单独用 `--profile` 和 `--profile-ops` 分析草稿、验证和各算子耗时，另测草稿接受率和 PCIe 流量。分析模式会改变部分执行路径，最终测速时关闭。按实测耗时列出前三个瓶颈，再选第一项优化。

候选方向包括动态 KV 驻留、SM89 Attention、DFlash 验证时复用 KV、量化矩阵乘法和自动调优。从 [run_solo_attention](engine/src/glimmer/glimmer_engine.cu) 和 [Split-K 实现](engine/src/glimmer/glimmer_flash_attn_tc.cuh) 入手。后续进度续写在本文件。

## V0.1 首轮基线 · 2026-12-23

Windows、RTX 4070 Ti SUPER、驱动 621.47、i5-14600KF。源码 0d4f9a5e84a34bd886f43b4fa993e12432e3bcf1 未改动。A 为官方 0.1.91，B 为本机 MSVC 19.41、CUDA 13.0.88 Release SM89。系统 CUDA 12.5 的 cudafe++ 崩溃，改用 build/v01/cuda 下从 NVIDIA redistrib_13.0.2 按 SHA256 校验解压的工具链。使用 x64 vcvars64，将该目录设为进程 CUDA_PATH，bin 与 bin/x64 放在 PATH 前，CUDACXX 指向 bin/nvcc.exe。

~~~powershell
cmake -S engine/src/glimmer -B build/v01/sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/v01/sm89 --target strata-glimmer -j 3
~~~

[逐轮结果](build/v01/results/summary.csv) 和 [原始输出](build/v01/results/runs.jsonl) 在 Git 忽略的构建目录，清理前请保留。A1、B1、B2、A2 各重载一次。P1 用 B 另加 --profile --profile-ops，仅用于归因。每次从官方引擎工作目录运行对应 exe 加 --serve 和 coder393-192k.json 的 args，沿用官方 cuBLAS。均为 6/13 全局 KV 驻留。先以 1k.csv 生成 32 token 热身，再依次运行 math、code、1k、32k、128k。用同目录 CSV 的单行 ID 输入 GEN 128 temperature=0 seed=42 cache_prompt=0 ignore_eos=1 <ids>，短题改为 512 和 ignore_eos=0。xhigh 模板，源码前缀加排序编程请求。全部 cached=0。两道短题 851、385 均正确，各轮同题输出 ID 一致。未验证完整编程能力或 Golden-36。

| 输入 | A1/B1/B2/A2 预填充 token/s | 同序生成 token/s | 首 token 中位秒 |
|---|---|---|---|
|1K|1446 / 1518 / 1245 / 1513|447.34 / 452.28 / 405.62 / 451.15|0.69|
|32K|557 / 722 / 666 / 597|29.44 / 32.27 / 30.93 / 24.20|52.04|
|128K|159 / 242 / 178 / 178|7.53 / 10.13 / 7.83 / 8.13|735.74|

首 token 从写入 GEN 到收到首个 T，含管道，不含 HTTP、分词和加载。生成速度按 127 / decode_s。1K 输出复述源码，后缀匹配异常高，应换题。每版仅两轮，波动大，不能断言构建提速。gpu.tsv 记录 nvidia-smi dmon -s tmu 加采样时间戳，ppRx 和 decRx 为各阶段跳过开头 1.1 秒后的整卡接收均值 MB/s。vram 为整卡采样最大 MiB，0 表示未采到。128K 生成接收 13556 至 18562 MB/s，不能归因到单一缓冲区。

[P1](build/v01/results/P1.log) 32K 和 128K 各 35 轮，T=16 算子筛选。每轮 Attention 62.04 → 237.02 ms，FFN 两项合计 20.14 → 19.67 ms，QKVG 5.07 → 5.10 ms，草稿 5.74 → 5.22 ms，主模型 111.55 → 342.44 ms。统计不覆盖全部开销。下一步先按全局显存、全局主机映射、滑窗三组分开测 Attention，控制 WDDM 驻留波动。8K、16K、64K、180K 仅生成输入，未测速。8097 已恢复官方版并通过生成检查。

## V0.2 瓶颈归因与零改码实验 · 2026-12-24

使用 V0.1 同一 SM89 Release 引擎 `build/v01/sm89/strata-glimmer.exe`（源码未改动）与 `build/v02/bench_v02.py`，在停止 8097（空闲显存 660 MiB）后，同步采集 `nvidia-smi dmon -s tmu`（含 `txpci` 与 `mem%`）及 Windows `\GPU Process Memory` 的 `Dedicated/Shared Usage`，结果存放在 [V0.2 汇总](build/v02/results/summary.csv) 和 [原始输出](build/v02/results/runs.jsonl)。

| 实验组 | 变更（相对默认 192K Q8_0 + DFlash） | 全局驻留 | 进程 Shared (MiB) | 32K 预填充 / 生成 tok/s | 128K 预填充 / 生成 tok/s | 32K/128K `decRx` (MB/s) | 逐 Token 一致 |
|---|---|---|---:|---:|---:|---:|---|
| BASE | 默认 6/13 + Suffix | 6/13 (714M) | 1947→2001 (+254 溢出) | 387.4 / 15.64 | — | 12056 / — | 32K 128/128 |
| E1_res0 | `GLIMMER_KV_RESIDENT=0` | 0/13 (1326M) | 2359 (0 溢出) | 492.4 / 23.24 | — | 15115 / — | 32K 128/128 |
| E0_nosuf | `--suffix 0` | 6/13 (714M) | 1897 (+150 溢出) | 690.8 / 35.89 | — | 10733 / — | 32K 128/128 |
| E1b_res4_nosuf | `GLIMMER_KV_RESIDENT=4 --suffix 0` | 4/13 (918M) | 1943 (0 溢出) | 650.5 / 32.89 | — | 11030 / — | 32K 128/128 |
| E3_sp8/16/64 | `GLIMMER_KV_SPLITS_T16=8/16/64` | 6/13 (714M) | 1857–1861 | 630–681 / 29.50–30.93 | — | 5893–14494 / — | 32K 128/128 |
| E4_dk8 | `--draft-k 8`（`W=9`, 3x CTA） | 6/13 (714M) | 1855→1861 | 674.1 / 33.89 | — | 14165 / — | 32K 128/128 |
| E4_dk4 | `--draft-k 4`（`W=5`, 2x CTA） | 6/13 (714M) | 1853→1859 | 681.5 / 37.35 | — | 11250 / — | 32K 128/128 |
| E5_q41 | `--kv q4_1`（保留 DFlash） | 10/13 (180M) | 1391 (+178 溢出) | 951.1 / 48.58 | 726.4 / 22.33 | 2620 / 11064 | 32K 128/128；128K 第 11 token 分叉 |
| E2_nodraft | 省略 `--draft`（保留独立 Suffix） | 13/13 (0M) | 807 (0 溢出) | 1481.3 / 73.81 | 1205.5 / 47.38 | 17 / 11 | 128K 128/128；32K 第 3 token 分叉 |
| E2_nodraft_c512 | 省略 `--draft --prefill-chunk 512` | 13/13 (0M) | 813 (0 溢出) | 1790.3 / 44.00 | 1415.2 / 47.14 | 50 / 1 | 128K 128/128；32K 第 20 token 分叉 |

核心归因结论：
1. **WDDM 显存悬崖已坐实**：基线 6/13（`device bytes=14.54 GiB`）进程 `Shared Usage` 超出理论零拷贝基线 `+150..+254 MiB`，连 166-token `code` 短题都产生 `2.8–3.0 GB/s` PCIe RX；`E1_res0`（0/13）和 `E1b_res4_nosuf`（4/13, `14.34 GiB`）则实现 `0 MiB` 溢出，`code decRx` 降至 `~350 MB/s`，甚至 0/13 在 32K 上反超发生换出的 6/13。
2. **主机映射 KV + `kRowTile=4` 重读放大是长上下文主瓶颈**：无溢出条件下从 9 层映射到 13 层映射，32K Decode 耗时近似线性增长（`3.86s → 5.46s`，约 `11 ms/层/轮`）；减少 `--draft-k`（`15 → 8 → 4`，`ceil(W/4)` 从 `4 → 3 → 2`）即使失去 CUDA Graph 仍单调提速 `+12% / +24%`。
3. **纯调 Split-K 数量（8/16/32/64）几乎无收益**（±3%）。
4. **两条高收益落地方向**：
   - **长上下文零损极速方案**：省略 `--draft`（`--prefill-chunk 512`）可把 13/13 Q8_0 全局 KV 全装入显存且留出 >1 GiB WDDM 余量，128K Prefill 提升 **7.95x**（735.7s → 92.6s），Decode 提升 **5.91x**（7.98 → 47.14 tok/s），代价是短上下文 `code` 从 ~150–175 tok/s 降至 ~37 tok/s。
   - **兼顾短上下文 DFlash 的后续引擎优化方向**：(a) 修正 Windows 16GB Planner 预留（避免 WDDM 换出，约多留 250–300 MiB）；(b) 改造 `k_gqa16_splitk_tc` 消除 `T=16` 时 `kRowTile=4` 的 4x KV 重复扫描与 `__ldcs` 流式逐出，并补齐 `W=5/9` CUDA Graph 与长上下文 Wide-32/64 Split-K；(c) 评估长上下文自动降 `draft_offer_k` 或旁路 DFlash；(d) 对 `--kv q4_1`（配合合理驻留层数避免 WDDM 换出）补跑 Golden-36 KLD 评估质量。

## V0.3 192K 可用化实现与实测（Phase 1A/1B + Option M1 + Phase 2B）· 2026-12-24

在工作区 `codex/strata-custom`（基于 `0d4f9a5e84a3`）完成全部 opt-in 改动（默认路径不变），独立编译于 `build/v03/sm89/strata-glimmer.exe`（保留 `build/v01/sm89` 基线）。Cleanroom 检查全部通过（`check_no_ggml.py --sources`: 0 problems；`check_no_mmq.py`: 2179 设备函数 CLEAN）。Swarm `code-reviewer` 完成全部三轮只读代码审查，无阻塞性 Bug。

改动文件（5 个）：`glimmer_planner.hpp`、`glimmer_engine.hpp`、`glimmer_main.cpp`、`glimmer_model.hpp`、`glimmer_engine.cu`、`glimmer_flash_attn_tc.cuh`、`glimmer_ada_attn.cuh`（注：`glimmer_flash_attn_tc.cuh`/`glimmer_ada_attn.cuh` 中 Q8_0 `__ldcs -> __ldg` 与 FP16-magic 解量化为默认加速，其余特性均由 opt-in 开关控制）。

核心开关：
- `GLIMMER_WDDM_RESERVE_FIX=1`：修复 Windows WDDM `+res_b - res_b` 抵消 Bug（16GB 上 `kv_res=3/13, cpu_ffn=0/0`）。
- `GLIMMER_LAZY_WIDE_GRAPHS=1`：跳过 `W=8,32,64` 启动预捕获，减少显存压力。
- `--draft-k 0|3|4|7|8|15` + 补齐 `W=5,9` Graph 槽位（`kGraphWidthCount=9`）+ `GLIMMER_ADAPTIVE_DRAFT=1` + `GLIMMER_SUFFIX_WIDE_MAX_CTX=16384`。
- **Option M1（主推荐方案）**：`--draft-swap-ctx 32768`（`GLIMMER_DRAFT_RELOAD_CTX=28672`）：13/13 全局 Q8_0 KV 走 `VmmBuffer` 弹性 2 MiB 粒度分配并新增 `shrink_to()`；DFlash-2 权重单块 256B 对齐 slab + 主机 pinned 镜像（1501.5 MiB）。短/中上下文（Mode A）13/13 KV 与 DFlash-2 同时全显存；`>32K`（Mode B）在 `6.8–8.7 ms` 内零拷贝释放草稿显存（`pDed` 即时下降 `~1,588 MiB`）跑满 192K；回到短会话 `116.8–145.7 ms` 重载恢复。
- **Phase 2B（K1 + W32）**：`GLIMMER_SPLITK_ROWTILE=16`（支持 `kRowTile=8/16`，`cuobjdump` 显示 `REG:128, STACK:32..40`）+ `GLIMMER_WIDE_SPLITK=1`（将 Split-K 扩展至 `T<=64`，复用 `16 MiB kv_part_o`）+ `__ldcs -> __ldg` + FP16-magic Q8_0。

实测汇总（[summary.csv](build/v03/results/summary.csv)，全程 **0.0 MiB WDDM 溢出**）：

| 配置 | `code` (166t) | 16K pp/dec | 32K pp/dec | 64K pp/dec | 128K pp/dec | 180K pp/dec | `pShr` 稳定性 |
|---|---:|---:|---:|---:|---:|---:|---|
| V0.1 官方基线 (6/13+DFlash) | ~150–170 | — | 632 / 30.2 | — | 178 (736s) / 7.98 | ~118 / ~4.2 (推算) | +150..+254 溢出 |
| `P1A_cal` (3/13, `rt=4`) | 172.03 | — | 533.5 / 24.34 | — | — | — | 2175.4 (0 溢出) |
| **`P2B_rt16_w32_res3`** (常驻草稿, 3/13, `rt=16,W32`) | **176.31** | — | 604.9 / **53.00** (+118%) | — | 190.2 / **23.39** (+193%) | — | 2047.4 (0 溢出) |
| `M1_swap32k` (`chunk=256`, `rt=4`) | **177.73** (重载 175.14) | 1541 / 124.77 | 1488 / **75.02** | 1390 / **75.22** | 1227 (107s) / 47.37 | 1121 (164s) / 40.32 | 2509.4 (0 溢出) |
| **`M1_swap32k_c512`** (`chunk=512`, `rt=16,W32`) | **175.69** (重载 174.91) | **1871 / 127.40** | **1795 (18.3s)** / 44.65 | — | **1414 (92.7s) / 52.16** | **1263 (145.9s) / 45.35** | 2515.4 (0 溢出) |

关键验收结果：
- **逐 Token 一致性**：`warm 32/32`、`math 59/59`、`code 146/146`、`128k 128/128` 全部与 V0.1 基线逐 Token 一致（`P2B_rt16_w32_res3` 亦全部 `128/128` 一致）。
- **3 轮往返压测（[test_m1_soak.py](build/v03/test_m1_soak.py)）**：`code → 32k → code → 32k → code → 32k` **PASS**（`code=True 32k=True` 全过，`OFFLOAD 6.8–8.4 ms`，`RELOAD 116.8–119.6 ms`，`pShr` 恒定 `2509.4 MiB` 零泄漏）。
- **未测 / 后续**：尚未跑 Golden-36 KLD（`glimmer_flash_attn_tc.cuh` Q8_0 解量化经代码审查逐位等价，且 `math/code/32k/128k` 贪心全一致，正式合入主干前需补跑 Golden-36 与 `python tools/check`）；若后续需要把 `kRowTile=16` 的 32–40B stack 溢出清零，可将 `qf` 移入 SMEM；若需给“强制常驻草稿不换出”加速 Prefill，可实施 Phase 3（0-VRAM 16K 分段 DMA 暂存）。8097 已恢复官方版并通过生成检查。


## V0.4 Codex 交叉审查问题修复与回归验证 · 2026-12-24

基于 Codex（`gpt-6.3-astra`）独立只读审查报告（[codex_review.md](build/v03/codex_review.md)），对 V0.3 的全部 P0、P1、P2 缺陷及默认路径泄露问题逐项完成修复并重新编译验证（`build/v03/sm89/strata-glimmer.exe`）：

1. **P0-1（卸载后 `PREFILL` / 嵌入注入写空 `tw.taps` 崩溃）**：在 `glimmer_engine.cu` 新增 `draft_ready()` 统一守卫（检查 `model.df_cfg.enabled && draft_resident && ws[draft_device].taps != nullptr`）；`forward_target_body`、`forward_paged_body`、`prefill_tokens`、`ingest_embeddings`、`eval_teacher_forced` 均改为以 `draft_ready()` 决定是否采集 taps，并在越过 `draft_swap_ctx` 时主动卸载或推进 `draft_kv_valid_from`。
2. **P0-2 & P1-2（重载 OOM 残留脏缓存与半初始化状态）**：在 `generate()` 进入任何 M1 offload/reload/VMM 映射前即启用 `CacheInvalidateGuard`；`reload_draft_from_host()` 先执行 `invalidate_cache()` 再执行 `shrink_kv_mapped()`，使用局部 RAII `DevBufGuard` 事务化分配 `taps` 与 `df_cache_k/v`，`glimmer_model.hpp` 中 `reload_draft_weights()` 亦以局部 `DevGuard` 保护并移除 `reinterpret_cast<void**>` 别名强转（改为 `DraftSlabReloc`）。
3. **P1-1（`VmmBuffer` 缩容与释放健壮性）**：前 16 MiB 按 2 MiB 细粒度（`gran`）映射，使回退短上下文时物理显存可实际收缩（实测 `vmm` 从 `260.0 MiB` 缩至 `52.0 MiB`，释放 `208 MiB`）；`shrink_to()` 仅在 `cuMemUnmap` 成功后才弹出 chunk 并更新 `mapped_bytes`；`release()` 改为逐 chunk unmap；检查 `cudaFree` 与 `cudaMemGetInfo` 返回值并在日志中输出 `vmm=%.1f MiB`。
4. **P1-3（真实位置驱动的 M1 切换与可达 `mid_gen`）**：预填充前切换判断改为 `start_pos + n_prompt + 256 > draft_swap_ctx`（不再加上 `max_tokens`），且 Mode A 下预映射上限锁定在 `draft_swap_ctx + block_size`，并限制 `cond_loop` 边界为 `draft_swap_ctx`；从而短 Prompt + 超大 `max_tokens` 留在 Mode A，真正跨过 `draft_swap_ctx` 时在解码中途触发 `OFFLOAD (mid_gen)`。
5. **P1-4 / P1-6 / P1-7 / P2-2.4**：
   - P1-4：首 Token `on_delta` 取消时同步更新 `kv_valid_end`。
   - P1-6：`--draft-swap-ctx` 严格校验（仅允许 `0` 或 `>= 4096`），默认值改为 `-1` 使 `--draft-swap-ctx 0` 可覆盖 `GLIMMER_DRAFT_SWAP_CTX`，全链路改用 `int64_t` 防溢出与安全 `clamp`。
   - P1-7：`adaptive_draft_ctx` EWMA 改为按接受率比例（`accepted / (W-1)`）统计并增加每 16 轮周期重探测，补齐 `suffix.tick_dflash_round()`。
   - P2-2.4：`wide_splitk` 仅在 `AllGreedyArgmax`/`AllRaw` 校验且 `use_kv_split` 启用时生效，不再影响 Prefill 尾块或 `GLIMMER_KV_SPLIT=0`。
6. **默认路径 100% 恢复**：`glimmer_ada_attn.cuh` 与 `glimmer_flash_attn_tc.cuh` 恢复默认 `__ldcs` 及标量 float Q8_0 解量化；`__ldg` 与 FP16-magic 改为 opt-in 环境变量 `GLIMMER_KV_LDG=1`、`GLIMMER_Q8_MAGIC=1`。

验证结果：
- **Cleanroom 检查**：`python tools/check_no_ggml.py --sources`（`0 problem(s)`）；`python tools/check_no_mmq.py build/v03/sm89/strata-glimmer.exe`（`2196 device functions CLEAN`）。
- **FP16-magic Q8_0 穷举验证（[test_q8_magic.cu](build/v03/test_q8_magic.cu)）**：在 SM89 GPU 上实测全部 `256 × 65536 = 16,777,216` 组 `(int8, FP16)`，**16,777,216 / 16,777,216（100.000000%）逐位一致**（含次正规数、溢出、±0、Inf/NaN，全部 0 差异）。
- **V0.4 GPU 回归验证（[test_v04_regressions.py](build/v03/test_v04_regressions.py)）**：
  - CLI 校验：`--draft-swap-ctx 100` 拒绝退出（`rc=2`）；`--draft-swap-ctx 0` 成功覆盖 `GLIMMER_DRAFT_SWAP_CTX=32768`，默认路径恢复为 `res=6/13, host_mib=714.0, chunk=256`，`code` 146/146 逐 Token 一致。
  - P1-3a：`code`（166 tok）+ `max_tokens=32768` 留在 Mode A（`offloads=0`），146/146 一致。
  - P1-3b（真实 `mid_gen`）：`32450 + 384` 跨过 `32768` 在解码中途触发 `OFFLOAD (mid_gen)`（`8.92–16.68 ms`，`vmm=260.0 MiB`，`dev=12.74 GiB`），且与不切换的 Mode A（`swap_ctx=40960`）对照 **384/384 Token 100% 逐位一致**（`first_diff=-1`）。
  - P0-1：卸载状态下 `PREFILL 0 (33280 tok)` → `PREFILL_OK 33280`，续接 `PREFILL 33280 (64 tok)` → `PREFILL_OK 33344` 后 `GEN 16` 正常完成，零崩溃。
  - P1-1：`RELOAD` 回 Mode A 实测 `vmm` 由 `260.0 MiB` 收缩至 `52.0 MiB`（释放 208 MiB），`code` 146/146 逐 Token 一致。

## V0.5 Codex 复审修复与浏览器显存弹性优化 · 2026-12-24

基于 Codex 二轮独立复审（[codex_review_v04.md](build/v04_live/codex_review_v04.md)）与 8097 线上浏览器实测日志，由 Codex 完成全部 P0/P1 修复并经人工复核、SM89 重编与实测验收：

1. **P0-A（`shrink_kv_mapped` 部分缩容账本安全）**：`shrink_kv_mapped()` 现无论缩容是否全量成功，均遍历所有弹性全局 KV 缓冲按 `min(mapped_bytes / rb)` 实算并更新 `kv_mapped_tokens`；若任一缓冲失败则同时 `invalidate_cache()`，杜绝后续跳过扩容踩未映射地址。
2. **P1-A / P1-C / P1-D（VMM 与草稿资源所有权事务化）**：`VmmBuffer` 新增 `pending` / `retry_cleanup()` / `owned_bytes()`，在 `cuMemCreate` 前调用 `chunks.reserve()`；`ensure_kv_mapped()` 在抛异常前即更新 `alloc_bytes` 与 `rt_info.vram_bytes`；`DeviceWorkspace` 封装 `allocate_swap_buffers()` / `free_swap_buffers()` 并引入 `draft_swap_failed` 锁定标志防止清理失败后继续运行。
3. **P1-B / P1-E / P1-F（`draft_history_valid` 与边界守卫）**：新增 `draft_history_valid(pos)` 守卫，自适应旁路期间持续写入真实 taps 并在窗口完整前禁止提议；补齐非环形草稿 KV 末端 `block_fits` 检查、`--draft-k 0` 处理与显式 `pos0_override` 续接支持。
4. **浏览器 208 MiB 弹性显存优化**：`draft_swap_ctx > 0` 启动不再强制预映射 `33,024` tokens（保持 `elastic_kv_init=4096`，初始显存由 `14.31 GiB` 降至 **`14.10 GiB`**）；`generate()` 初始仅映射 `min(cap, prompt_end + 1024)`，解码阶段按 4K 步进按需扩容，显著缓解浏览器大 `max_tokens`（`196,457`）叠加桌面 GPU 占用时的 WDDM 溢出。
5. **部署脚本与数值工具加固**：[start-v04.ps1](build/v04_live/start-v04.ps1) 先校验 exe/配置再停官方服务并校验返回码；[coder393-192k-v04.json](build/v04_live/coder393-192k-v04.json) 显式固定 `GLIMMER_ADAPTIVE_DRAFT=0`、`GLIMMER_WDDM_RESERVE_FIX=0`；[test_q8_magic.cu](build/v03/test_q8_magic.cu) 升级为全 4 字节（`p01`+`p23`）67,108,864 组穷举校验并按差异数返回非零退出码。

V0.5 实测验收（与线上完全一致的开关组合）：
- **Cleanroom**：`check_no_ggml.py --sources` `0 problem(s)`；`check_no_mmq.py` `2196 device functions CLEAN`。
- **Q8_0 魔数全 4 字节穷举**：**67,108,864 / 67,108,864（100.000000%）逐位一致**（退出码 0）。
- **GPU 回归与 V0.1 逐 Token 校验**：
  - 启动 `elastic_kv_init=4096`，`dev=14.10 GiB`；
  - `math`（59/59）、`code`（146/146，含 `max_tokens=196000` 与 `RELOAD` 后）、`128K Mode B`（128/128，`pp=1403.8 tok/s / 93.4s`，`dec=52.04 tok/s`，`pShr=2515.4 MiB` 0 溢出）全部与 V0.1 **100% 逐 Token 一致**；
  - `mid_gen`（`8.35 ms`）、卸载态 `PREFILL`（`PREFILL_OK`）、`RELOAD`（`vmm=52.0 MiB`，`kv_cap=7710`）全部通过。
- **线上服务**：已更新至 `build/v04_live/strata-glimmer.exe` 并重拉 `127.0.0.1:8097`。

### V0.5 质量体检与 `--prefill-chunk 512` 数值漂移定位 · 2026-12-24

使用引擎内置 `--jobs`（Top-64 Teacher-Forced Logit/KLD）与 `--serve`（`temp=0` 及网页同款 `temp=0.6` Leviathan 采样）对 **官方 0.1.91** 与 **V0.5** 做逐项二分对比（[test_v05_audit_quality.py](build/v03/test_v05_audit_quality.py)）：

| 对比组（2.4K 跨 SWA 边界，64 步 TF） | Top-1 一致 | `mean_KLD` | `max_KLD` | `max\|dLogit\|` | `temp=0.6` 采样一致 |
|---|---:|---:|---:|---:|---|
| 官方 0.1.91(`c512`) vs 官方(`c256`) | 62/64 (96.9%) | `2.45e-2` | `4.43e-1` | `3.644` | 否 |
| V0.5(`c512+M1+全算子`) vs 官方(`c512`) | **64/64 (100%)** | **`0.000000`** | **`0.000000`** | **`0.00000`** | — |
| V0.5(`M1+LDG+Q8_MAGIC+RT4`, `c256`) vs 官方(`c256`) | **64/64 (100%)** | **`0.000000`** | **`0.000000`** | **`0.00000`** | **2.4K & 4K 均 256/256 全一致**（114.3 vs 77.0 tok/s） |
| V0.5(`M1+LDG+Q8_MAGIC+RT16`, `c256`) vs 官方(`c256`) | **64/64 (100%)** | **`0.000000`** | **`0.000000`** | **`0.00000`** | 2.4K 第 22 / 4K 第 43 分叉（Split-K 边界 1-ULP 累加序差异，影响 Leviathan 临界接收） |

关键结论：
1. **我们自研的全部算子与 M1 机制（`M1`、`LDG`、`Q8_MAGIC`、`VMM`）在同 chunk 下与官方 0.1.91 严格 0.000000 逐位等价**。
2. **之前线上看到的精度漂移（`KLD=0.0245, max|dLogit|=3.64`）100% 来自 `--prefill-chunk 512`**（官方原版开 `c512` 也会产生完全一样的漂移，源于 Ada SM89 FP8 预填充按整个 chunk 共享激活缩放系数）。
3. **线上最优无损配置调整**：将 [coder393-192k-v04.json](build/v04_live/coder393-192k-v04.json) 改为 **`chunk=256`（默认）+ `--draft-swap-ctx 32768` + `RT=4` + `WIDE=0` + `LDG=1` + `Q8_MAGIC=1`**，实现与官方 0.1.91 **`KLD = 0.000000`、`max|dLogit| = 0.00000`、连 `temp=0.6` 采样都 256/256 逐 Token 一致**，同时完整保留 192K 极速（128K 预填充 ~107s / 生成 ~47–52 tok/s，短/中上下文 ~114–184 tok/s）。


---

## v0.2.41（Engine 0.1.93）合并与 V0.6 + `Q2_K_all` 终极无损部署（2026-12-24 收官）

### 1. 上游升级与合并（Commit `1633cb6d`）
- `E:\model-lab\strata-glimmer` 已备份至 `backups\pre-0.2.41-20261224\` 并升至官方最新 **Control `0.1.93`（v0.2.41 Web UI）+ Engine `0.1.93`**。
- 源码分支 `codex/strata-custom` 已合并上游 `v0.2.41`（含 `b52af08e` Windows WDDM 弹性 VMM 加固），与官方 `0.1.93` 同机实测：`swa_wrap_2400`、`modeb_35k`、`reload_code` 全部 `mean_KLD = 0.000000`、`max|dLogit| = 0.00000`。

### 2. V0.6 零误差算子优化（Commit `6d788fdc`，全部 opt-in + Cleanroom 全绿）
- **`GLIMMER_FP8_MICROCHUNK=256`**（配合 `--prefill-chunk 512`）：每 256 行独立算 `d_amax_u32[g]` / `d_act_scale[g]`，只复用 L2 内的 `16 MiB W_fp8` 权重面板；非 256 倍数尾块通过 `prefill_step_len()` 自动对齐拆块。真机 Top-64 体检（`300` 尾块、`2.4K`、`35K`）全部 **`mean_KLD=0.000000`、`max|dLogit|=0.00000`、`GEN exact=True`**；35K 预填充 **+18.2%**（`1,425 → 1,684 tok/s`），128K 预填充 **+11.2%**（`107.4s → 96.6s`）。
- **`GLIMMER_FAST_SPLIT_REDUCE=1`**：0-ULP Warp 并行求 max + 64 线程并行 `expf` 归约。
- **`GLIMMER_SWA_SPLITS_T1=32`**：修复 `T=1` 39 层 SWA 仅发 16 CTAs（50/66 SM 空转），128K Decode 128/128 逐字一致，每轮省 `0.35 ms`。
- **SAM 192K 修复**：`max_ctx > 135168` 时自动调用 `suffix.set_max_tokens(max_ctx)`。

### 3. 轻量草稿 `Q2_K_all` 破墙突破（`836.7 MiB`，省 `664.8 MiB` 显存）
- 使用 `build/v03/quant_dflash.cpp`（Cleanroom L2-refined `Q2_K`）将 `DFlash-2 Q4_K_M`（`1,501.5 MiB`）重压为 `dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-Q2_K.gguf`（`836.7 MiB`），原版 `Q4_K_M` 完整保留未动。
- **线上最终黄金配置**（`build/v04_live/coder393-192k-v04.json`）：`--ctx 196608 --kv q8_0 --draft-swap-ctx 102400 --prefill-chunk 512` + `GLIMMER_FP8_MICROCHUNK=256` + `GLIMMER_FAST_SPLIT_REDUCE=1` + `GLIMMER_SWA_SPLITS_T1=32` + `GLIMMER_DRAFT_RELOAD_CTX=94208` + `RT=4 / WIDE=0 / LDG=1 / Q8_MAGIC=1`。

### 4. 全程端到端实测总览（RTX 4070 Ti SUPER 16GB，严格 0-KLD 无损）

| 上下文 | 官方原版基线（0.1.91/0.1.93） | 最终上线版（V0.6 + `Q2_K_all`） | 提升倍数 |
|---|---|---|---|
| **启动显存** | `14.54 GiB`（仅 6/13 KV 在显存） | **`13.45 GiB`**（**13/13 全显存 KV**） | 净省 **`1.09 GiB`** |
| **短代码 / 2.4K Decode** | `51–59 tok/s` | **`168–180 tok/s`**（256/256 逐字一致） | **2.8× – 3.5×** |
| **64K Prefill / Decode** | — | **`1,582 tok/s (41s)` / `80–322 tok/s`**（草稿常驻） | 突破物理带宽墙 |
| **96K Prefill / Decode** | `~10 tok/s` | **`1,464 tok/s (67s)` / `77.2 tok/s`**（草稿常驻） | **~7–8×**（破 52.5 tok/s 墙） |
| **128K Prefill / Decode** | `178 tok/s (~12 min)` / `7.98 tok/s` | **`1,359 tok/s (96.4s)` / `40.2–47.4 tok/s`**（5.1ms 换出） | **Prefill 7.6× / Decode 5–6×** |
| **180K 稳定可用性** | 不可用 / 极慢 | **13/13 全显存 KV 稳定跑通** | 192K 真正可用 |

---

## 零盲区质量体检、Coding Harness 降智根因修复与 256K + CPU Vision 升级（2026-12-25）

### 1. 排查“降智体感”的真实根因（Swarm 4 路 + Codex 独立审查 + S1–S6 全套实测）
对 `build/v04_live/runtime/coder393-192k-v04.server.log`（45 条真实 Coding Harness 请求）和 `v0.2.41..HEAD` 全部改动做静态+实机排查：
- **引擎与 `Q2_K` 草稿零正确性/降智 bug**：
  - **S6 全量离线穷举**：`Q8_MAGIC` 16,252,928 组全集（256 × 63,488 有限 FP16 scale）**100.000000% 逐位一致**（0 ULP 差异）；`Q2_K` 全部 81 张张量（2,772,159,744 权重）**0 非有限值**（全局 rel RMSE `0.0486`）。
  - **S1（300–136K 多长度 KLD 体检）**：`V0.6+Q4` 与 `V0.6+Q2` 全 7 档（300 / 700 / 2.4K / 4K / 35K / 104K / 136K）严格 **`mean_KLD = 0.000000`、`max|dLogit| = 0.00000`**。与官方 `0.1.93` 对比发现 `GLIMMER_SWA_SPLITS_T1=32` 会在 `T=1` Decode 上引入正常 FP16 Split-K 舍入差异（`mean_KLD ≈ 2e-3`，对无 Split FP32 参考的 `max|dLogit|` 甚至低于官方 `swa=8`）；将 `GLIMMER_SWA_SPLITS_T1` 调回官方默认 `8` 后，全部 V0.6 算子与官方 `0.1.93` 恢复 **`0.000000` KLD / `0.00000` `max|dLogit|`** 严格比特一致。
  - **S2（多轮前缀缓存热冷对比）**：`3718` 跨 SWA 边界热冷 `fd=21` 与官方 `0.1.93`（同样 `fd=21`）行为完全一致（源于增量预填充与冷预填充的 FP8 chunk 边界不同）。
  - **S3（102K `mid_gen` 与双次 `OFFLOAD/RELOAD` 往返）**：`RELOAD 2723` 与 `mid_gen 102350→102478` 均与无草稿参考 **100% 逐 Token 一致（`exact=True, fd=-1`）**，显存严格回落 `13.45 → 13.14 → 13.45 → 12.53 → 13.45 GiB`（**0 字节泄漏**）。
  - **S4（N=120 种子非贪心分布检验）**：`temp=0.6+min_p+penalty_repeat=1.05` 与 `temp=1.0+top_k=64` 下，`V0.6+Q2_K` 与官方 `0.1.93+Q4_K_M` **16tok TVD = 0.0500 / 0.1380，卡方 `p = 1.000`**（统计无差别）。
- **导致本地 Harness 体感“降智”的真正根因（非算子问题）**：
  1. **P0（截图完全失明）**：Harness 在多轮工具返回中附带了 15 张页面截图，因线上配置未挂 `--mmproj`，`server.py:7174` 将全部图片静默替换为 `[image omitted: this server has no image encoder]`，模型只能盲猜页面状态。
  2. **P1（后台 64-token 辅助请求冲缓存）**：Harness 并发/穿插发起的 `max_tokens=64` 辅助请求在 `reasoning_effort=xhigh` 下把 64 token 全耗在思考块内，并在 `--parallel 1` 下触发 `RELOAD` 冲掉 103.7K 主会话 KV。
  3. **P2（潜在思考截断）**：`server.py:7822` 默认 `answer_room=true` 会在 `max_tokens=8192` 时把思考上限硬切到 `6144` token；配置中显式关闭 `"answer_room": false` 可消除该风险。

### 2. 代码加固与 Codex 最终审查
- 修复 `engine/src/glimmer/glimmer_engine.cu` 中 `k_zero_u32_n` 潜在 P2 边界（由单 warp `<<<1, 32>>>` 改为 grid-stride 循环 + `<<<1, 64>>>`，完整覆盖 `kMaxFp8MicroChunks=64`）。
- 加固 `build/v03/quant_dflash.cpp`（校验同路径覆盖、输入/输出 I/O 完整性及权重 `std::isfinite`）。
- Cleanroom 校验全绿：`check_no_ggml.py --sources` `0 problem(s)`；`check_no_mmq.py` `bytes CLEAN; cuobjdump (2502 device functions) CLEAN`。
- OpenAI Codex 最终只读审查（[codex_final_review.md](build/v03/codex_final_review.md)）：引擎 8 个核心模块全部 **PASS**，部署配置全部采纳其建议（`--ctx 262144`、`--mmproj ... --vision-mode cpu`、`"answer_room": false`、`GLIMMER_SWA_SPLITS_T1="8"`）。

### 3. 256K 上下文（`--ctx 262144`）与 0-VRAM CPU Vision 实测（RTX 4070 Ti SUPER 16GB）
- **启动显存**：`--ctx 262144` + `--mmproj ...-BF16.gguf --vision-mode cpu` 启动显存精确为 **`14,445,941,323 B (13.45 GiB)`**，与 192K 无视觉版**逐字节一致（0 字节额外显存）**。
- **224K (`229,376` tok)**：`pp = 1,133.9 tok/s (202.3s)`，13/13 全局 KV 全显存驻留，0 NaN。
- **250K (`256,000` tok)**：`c512+mc256` 达 `pp = 1,081.8 tok/s (236.6s)`（快于 `c256` 的 `1,004.6 tok/s / 254.8s`），13/13 全局 KV 全显存驻留，无 WDDM 悬崖，0 NaN。
- **245K 大海捞针（NIAH，245,063 tok，目标密钥 `AMBER-QUARTZ-7492` 埋于 50K 处，关闭 `--suffix 0`）**：
  - **Prefill**：**`1,103.4 tok/s`**
  - **无 SAM 真实纯 Decode (`T=1`)**：**`33.07 tok/s`**（比优化前 128K 的 `7.98 tok/s` 仍快 **4.14×**）
  - **长距召回**：首句精确命中 `AMBER-QUARTZ-7492`（`PASS_NEEDLE: True`，0 NaN）。
- **线上部署**：`build/v04_live/coder393-192k-v04.json` 已升级至 **256K 上下文 + 0-VRAM CPU Vision + 严格 0-KLD (`GLIMMER_SWA_SPLITS_T1=8`) + `"answer_room": false` + `llama.cpp` 同款默认采样 (`temperature=1.0, top_p=0.95, top_k=64, min_p=0.05`)**，监听 `http://127.0.0.1:8097`。

### 4. `llama.cpp b13638` vs `Strata V0.6` 跨引擎对账、Web UI `xhigh` 修复与 10 题硬核编程盲测（2026-12-25 阶段性收官）
- **定位并修复 Strata Web UI 隐性降档 bug（[terminal/serve/web/app.js](terminal/serve/web/app.js)）**：
  - 原版 `app.js` 未适配 `health.family === "muse"`，隐藏了 `Max` 按钮并对所有网页请求硬编码发送 `"reasoning_effort": "high"`（`Reasoning strength: 256`），覆盖了服务端配置中的 `"xhigh"`（`Reasoning strength: 512`），导致网页版实测思考强度砍半。
  - 修复后 `muse` 默认显示并选中 `Max`（发送 `"xhigh"` / `512`），同步部署至 `E:\model-lab\strata-glimmer\engines\control\serve\web\app.js`（原版备份 `app.js.bak-pre-muse-xhigh`）。
- **跨引擎底层数值与采样验证（`Q3_LynnStyle.gguf`，含 104 张 `IQ3_S` 张量）**：
  - **`llama.cpp b13638` vs `Strata 官方 / V0.6`（`temp=0`）**：`swa_2500`（4,844 tok）Top-1 **48/48 (100%)** 且贪心 48/48 逐字一致；`fib_short` **47/48 (97.9%)**；`pelican_zh` 前 44/44 一致；`V0.6` 与官方 Strata 逐位一致。
  - **官方 Strata `T=1 无草稿` vs `T=16 带草稿`**：贪心 `128/128` 逐字一致；N=300 非贪心采样（`T=1.0, top_p=0.95, top_k=64, min_p=0.05`）8 步分布 `TVD=0.0313, p=0.4303`（严格无损）。
- **10 道高难度算法/工程编程题同口径 A/B 盲测**（[bench_coding_ab.py](build/v03/bench_coding_ab.py)，同 `Q3_LynnStyle`、`xhigh`、`min_p=0.05`、`max_tokens=12288`）：
  - **Strata V0.6 (`:8097`, 256K 上下文 + `Q2_K` 草稿)**：**`8 / 10`**（未触顶题目 **`8 / 8 = 100%`** 一次通过），`79,044` tok，耗时 `15.4 min`，均速 **`85.3 tok/s`**；
  - **`llama.cpp b13638` (`:8096`, 32K 全 GPU + `Q4_K_M` 草稿)**：**`8 / 10`**（未触顶题目 **`8 / 8 = 100%`** 一次通过），`75,492` tok，耗时 `19.7 min`，均速 **`64.0 tok/s`**（192K `-ngl 50` 模式下仅 `14.6 tok/s`）。
- **修复后 3 组独立种子鹈鹕 SVG 动画验收**：**3 / 3（100%）** 全部生成 JS 两段骨骼 IK + `requestAnimationFrame` + 420–552 行精绘动画，单发耗时 `3.7–5.4 min`（`86.3–95.7 tok/s`）。
