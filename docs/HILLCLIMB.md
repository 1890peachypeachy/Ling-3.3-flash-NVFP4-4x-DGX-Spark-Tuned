# Ling-3.3-flash 4× DGX Spark Hill-Climb Log

> December 25 baseline. The [December 26 DSpark recipe](../README.md) uses the intact earlier draft. See [all six follow-up runs](../results/overnight.json).

Hardware: **4× NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified RAM each)** connected via **dual-HCA 200G lossless RoCEv2** (`rocep1s0f1` on `10.73.0.0/24`, `roceP2p1s0f1` on `10.74.0.0/24`, TC=106, SL=3).
Runtime: **vLLM `v0.36.0rc1.dev872+g999a4e760`** + **SparkNet v0.6.0** one-shot RoCE collectives.

---

## Complete Benchmark Ladder (`bench/hc_bench.py`)

All runs pass `math` (`17 * 23 = 391`) and `tool` (`get_weather`) gates. C1 is the mean of medians (3 runs each across `code`, `json`, `math`, `explain`).

| Arm | Key Change | C1 (tok/s) | C4 | C8 | C16 (TTFT) | PF16K Cold (18.8K) | Warm TTFT | KV Cache | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nodraft` | BF16 trunk + NCCL + Marlin MoE | 15.47 | 50.7 | 81.6 | 80.1 | 1,745 tok/s | — | 240K | Baseline |
| `draft5` | `nodraft` + corrupted HF DSpark | 13.81 | 28.8 | 42.5 | 43.0 | 1,759 tok/s | — | 241K | Blocked (acc 1.19) |
| `fp8t5` | Hybrid FP8 trunk (DeepGEMM) + SparkNet + corrupted DSpark | 18.05 | 35.3 | 46.6 | 46.1 | 1,847 tok/s | 0.64s | 417K | Blocked (acc 1.19) |
| `fp8t0` | Hybrid FP8 trunk (DeepGEMM) + SparkNet + Marlin MoE (no draft) | 26.23 | 66.5 | 100.6 | 103.0 (7.99s) | 1,848 tok/s | 0.43s | 1.35M | Promoted (+70%) |
| `b12x0` | `fp8t0` + b12x MoE (L4–63) / Marlin (L64–71) | 26.34 | 64.5 | 98.7 | 98.2 (8.48s) | 1,544 tok/s | 0.49s | 1.31M | Rejected (-16% prefill) |
| `hum0` | `fp8t0` + Humming NVFP4 MoE (all L4–71) | 26.33 | 67.4 | 101.5 | 104.6 (7.92s) | **1,894 tok/s** | **0.42s** | 1.18M | Promoted |
| `hum_marlin` | `hum0` + `MarlinFp8LinearKernel` (W8A16 FP8 trunk) | 27.37 | 68.5 | 104.9 | 105.4 (7.76s) | 1,491 tok/s | 0.57s | 1.25M | Rejected (-21% prefill) |
| `hum_humming` | `hum0` + `HummingFp8LinearKernel` | — | — | — | — | — | — | — | Rejected (init crash) |
| `hum_cutlass` | `hum0` + `CutlassFp8BlockLinearKernel` | 27.82 | 68.9 | 105.4 | 105.8 (7.84s) | 1,614 tok/s | 0.54s | 1.26M | Rejected (slower than B12x) |
| `hum_b12x` | `hum0` + **`B12xFp8BlockLinearKernel`** | 28.06 | 69.9 | 105.7 | 104.4 (7.89s) | 1,602 tok/s | 0.55s | 1.24M | **Promoted (+6.6% C1)** |
| `b12x_s32_b3328` | `hum_b12x` + `SEQS=32` + `BATCH=3328` (`2×1664` aligned) | 28.18 | **69.9** | 105.5 | 155.0 (0.70s) | 1,642 tok/s | 0.55s | 1.24M | **Promoted (+48.5% C16)** |
| `b12x_s32_b4992` | `hum_b12x` + `SEQS=32` + `BATCH=4992` (`3×1664` aligned) | **28.21** | **69.9** | **106.3** | **155.5** (0.74s) | 1,603 tok/s | 0.56s | 1.23M | Rejected (`3328` better PF/TTFT) |
| `b12x_piecewise` | `b12x_s32_b3328` + `FULL_AND_PIECEWISE` CUDA graphs | 28.11 | 69.9 | 105.3 | 155.7 (0.71s) | 1,642 tok/s | 0.54s | 1.17M | Rejected (neutral PF, -72K KV) |
| `b12x_kvd_auto` | `b12x_s32_b3328` + `KVD=auto` (BF16 KV) | 28.16 | 69.5 | 103.3 | 155.9 (0.71s) | 1,620 tok/s | 0.55s | 1.23M | Rejected (slower C8/PF) |
| **`b12x_262k`** | **`b12x_s32_b3328` + `CTX=262144`** | **28.09** | **69.5** | **105.3** | **153.9 (0.68s)** | **1,610 tok/s** | **0.54s** | **2.30M** | **CHAMPION** |

---

## Profiler Forensics on `hum0` (Why `B12x` Won)

Parsing the PyTorch profiler trace on `hum0` revealed:
- **`oneshot_allreduce_kernel`:** `p50 = 14.6 µs`, `p75 = 18.7 µs`, `p90 = 26.6 µs` (~2.1 ms/step across 144 calls). SparkNet v0.6.0 one-shot RoCE is healthy; the 132 µs average was caused solely by `p99/max` profiler sync spikes.
- **`DeepGemmFp8BlockLinearKernel`:** ~59% of the entire C1 decode step (~22.5 ms/step). At M=1, a `4096×4096` FP8 matrix averaged `135.4 µs` (~124 GB/s — half of practical GB10 bandwidth) due to `per_token_group_quant_8bit` (6,768 launches) + `sm120_split_k_reduce_impl`, plus 76s of JIT warmup at boot.
- **`HummingIndexedExperts`:** ~10.4 ms/step total across all 68 MoE layers — already near memory-bandwidth SOL.

Switching the 414 eligible block-FP8 trunk layers to **`B12xFp8BlockLinearKernel`** immediately recovered **+1.8 tok/s C1** while keeping cold prefill inside 1,610–1,642 tok/s.

---

## Long-Context & Stall Verification (`b12x_262k`, `bench/lc_bench.py`)

| Test | Prompt Tokens | Cold Prefill | Warm TTFT | Decode Speed | Gate / Needle |
|---|---:|---:|---:|---:|---|
| `agent_edit` (1,500 out tok) | 6,017 | 3.46s TTFT | — | **28.08 tok/s** | `correct_prefix: True` |
| `ctx32k` | 33,579 | 23.24s (`1,445 tok/s`) | **0.48s** | **27.90 tok/s** | `VIOLET-915965` **PASS** |
| `ctx80k` | 85,402 | 82.12s (`1,040 tok/s`) | **1.04s** | **27.50 tok/s** | `VIOLET-562141` **PASS** |
| `ctx128k` | 137,081 | 175.54s (`781 tok/s`) | **1.80s** | **27.23 tok/s** | `VIOLET-222526` **PASS** |
| `stall` (33.5K prefill + 4 decoders) | 33,458 | 24.87s | — | 9.7 tok/s × 4 | Worst decode gap: **1.659s** |
