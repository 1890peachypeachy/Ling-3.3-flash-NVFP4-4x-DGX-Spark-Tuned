# Ling-3.3-flash (Hybrid Block-FP8 Trunk + NVFP4 Experts) on 4× DGX Spark

Tuned **vLLM TP4** serving recipe for **[`inclusionAI/Ling-3.3-flash`](https://huggingface.co/inclusionAI/Ling-3.3-flash)** (564B total / 25B active hybrid-linear MoE, MIT, native text+image+video, 1M context) on **4× NVIDIA DGX Spark (GB10, `sm_121a`)** over 200G dual-HCA lossless RoCEv2.

## Current recipe: `d26k5_il5_opt1` · updated December 27, 2026

About **68 tokens/s on one stream** and **1,920 tokens/s cold prefill** at 262K context, with DSpark k=5 and decode-first prefill interleaving. `launch-dspark-262k.sh` starts this configuration.

**What changed since `d26k5_il5`:** launcher settings only. The weights and vLLM patches are the same.

| Setting | `d26k5_il5` | **`d26k5_il5_opt1`** |
|---|---:|---:|
| `--max-num-batched-tokens` | 3328 | **5376** (3 × 1792 KV blocks) |
| SparkNet all-reduce capacity / dispatch limit | 512 KiB / 256 KiB | **2 MiB / 2 MiB** |
| SparkNet all-gather limit | 256 KiB | **4 MiB** |
| SparkNet proxy CPU | `fast` | **`big`** |
| Container CPU set | all | **`5-9,15-19`** (Cortex-X925 cores) |
| NCCL algorithm / max channels / buffer | Ring / 4 / 4 MiB | **NCCL default / 8 / 1 MiB** |
| `MALLOC_ARENA_MAX` / `CUDA_DEVICE_MAX_CONNECTIONS` | unset | **2 / 32** |

These were tested as one bundle, so we can't say how much each setting contributes.

### Before and after, same benchmark (`bench/hc_bench.py`)

| Four Sparks, TP4 | No-draft B12x | `orig5b12x` | `d26k5_il5` | **`d26k5_il5_opt1`** |
|---|---:|---:|---:|---:|
| Single stream mean, tokens/s | 28.09 | 60.16 | 59.97 | **65.76** |
| 4 / 8 / 16 streams, total tokens/s | 69.5 / 105.3 / 153.9 | 103.9 / 133.3 / 187.9 | 104.4 / 131.0 / **198.7** | 102.6 / **137.5** / 185.6 |
| Cold prefill, 18.8K tokens, tokens/s | 1,610 | 1,792.6 | 1,812.3 | **1,856.2** |

One run each. At 16 streams this run was slower than `d26k5_il5`. We have not repeated the pair to see whether that is run variance.

### Repeated measurement (`bench/matched_bench.py`)

Two separate boots of `d26k5_il5_opt1` with a stricter harness: fixed prompts, 1,024 output tokens, and server-side checks that every prefill was cold. **Do not compare these with the table above**, because the prompts and output lengths differ.

| Metric | Boot 1 | Boot 2 |
|---|---:|---:|
| Single stream, temperature 0 / 0.7, tokens/s | 68.2 / 67.4 | 68.3 / 67.7 |
| Cold prefill, 18.5K / 140K tokens, tokens/s | 1,923 / 1,885 | 1,917 / 1,882 |
| 8 / 16 streams, total tokens/s (median of 3) | 155.3 / 166.8 | 166.5 / 169.3 |
| KV capacity, tokens | 1,010,927 | 991,406 |
| Worst decode gap during a 30K prefill | 1.1 s | 1.1 s |
| Quality check | 15/16 | 15/16 |
| Tool calls | 9/9 | 9/9 |

- **Speed depends on the text.** At temperature 0.7, math runs near 83 tokens/s, JSON 75, code 71 and prose 41, because the draft model predicts prose less well.
- **Long context:** retrieval passed at about 140K and 206K tokens on both boots, and at 261K on boot 2. The 261K test was not completed on boot 1 because of a harness error.
- **Quality:** the same math question failed on both boots.

### Tried and not adopted (December 27)

| Change | Single stream | Cold prefill 18.5K | 16 streams | Result |
|---|---:|---:|---:|---|
| Batch 7168 | 68.7 | 1,897 | 175.0 | Slower prefill, and one repeated lookup returned a wrong answer (unexplained) |
| CSA score tile 128 MiB | 69.7 | 1,924 | 174.0 | No meaningful gain |
| Probabilistic drafting | 68.2 | 1,926 | 169.8 | No gain |

[Setup](#quickstart) · [December 27 results (JSON)](results/campaign28.json) · [`d26k5_il5_opt1` first run (JSON)](results/d26k5_il5_opt1.json) · [`d26k5_il5` (JSON)](results/d26k5_il5.json) · [Overnight runs (JSON)](results/overnight.json) · [Earlier tuning](docs/HILLCLIMB.md)

### Why prefill-decode interleaving matters on GB10

These measurements are from `d26k5_il5` with a 3328-token batch. The current recipe keeps the same three changes with a 5376-token batch.

Without interleaving, a single ~240K cold prompt consumes the entire `3328`-token batch budget on every step (~1.3s/step eager prefill), collapsing concurrent decode streams to ~2–4 tok/s and trapping short arrivals in `WAITING`. `d26k5_il5` adds three surgical pieces with **0% penalty on solo cold prefills**:

1. **`--prefill-schedule-interval 5`:** runs 4 pure CUDA-graphed decode steps between each prefill chunk whenever any stream is decoding (skipped automatically when no stream is decoding).
2. **`--long-prefill-token-threshold 1792`:** caps concurrent long-prefill chunks to 1 exact KV block (`1792` of `3328`), cutting per-chunk stall and leaving `1,536` tokens/step so short cached turns slip right through (skipped automatically when only 1 request is active).
3. **[`patches/patch_sched_interleave.py`](patches/patch_sched_interleave.py):** 2-line read-only `scheduler.py` overlay fixing a `dev872` edge case where `prefill_capacity_bound` disabled `prefill_schedule_interval` whenever any request sat in `WAITING`, pausing only on actual KV exhaustion (`prefill_kv_stopped`).

Math, tool calling and all three retrieval checks (32K/80K/128K) passed. Keep the [no-draft launcher](launch-b12x-262k.sh) if 2.30M KV capacity matters more than single-stream speed.

[Setup](#quickstart) · [Latest `d26k5_il5` benchmark (JSON)](results/d26k5_il5.json) · [Overnight 6-arm runs (JSON)](results/overnight.json) · [Earlier tuning experiments](docs/HILLCLIMB.md)

### Highlights (No-Draft Target Stack, 262K Context)

| Metric | Baseline (`nodraft`, BF16 trunk + NCCL + Marlin) | Prior Best (`hum0`, DeepGEMM FP8 + Humming + SparkNet) | **Champion (`b12x_262k`)** | Gain vs Baseline |
|---|---:|---:|---:|---:|
| **C1 Decode (mean)** | 15.47 tok/s | 26.33 tok/s | **28.09 tok/s** (`28.18` @ 32K) | **+82%** |
| **C4 Aggregate** | 50.7 tok/s | 67.4 tok/s | **69.5 tok/s** (`17.4/str`, `0.32s` TTFT) | **+37%** |
| **C8 Aggregate** | 81.6 tok/s | 101.5 tok/s | **105.3 tok/s** (`13.2/str`, `0.55s` TTFT) | **+29%** |
| **C16 Aggregate** | 80.1 tok/s | 104.6 tok/s (`7.92s` TTFT) | **153.9 tok/s** (`0.68s` TTFT) | **+92% (11.6× lower TTFT)** |
| **PF16K Cold (18.8K tok)** | 1,745 tok/s | **1,894 tok/s** | **1,610 tok/s** (`1,642` @ 32K; warm `0.54s`) | — |
| **GPU KV Cache** | 240K tok | 1.18M tok | **2.30M tok** (~8.8× 262K) | **9.6×** |
| **Long-Context Decode** | — | — | **27.90 @ 33.6K → 27.50 @ 85.4K → 27.23 @ 137.1K** | Flat (-3% at 137K) |
| **Gates & Needles** | Math + Tool PASS | Math + Tool PASS | **Math + Tool + Agent-Edit + 3/3 Needles (32K/80K/128K) PASS** | 100% |

---

## Which DSpark weights to use

Unlike `Ling-3.2-flash` (which had built-in MTP layers), `Ling-3.3-flash` sets `num_nextn_predict_layers: 0` and ships speculative decoding as a separate 3-layer DSpark drafter: **[`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark)**.

Use the [verified Dec 26 re-upload](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/tree/75169994ab632375fed7c84011b090390ab04abc) (SHA-256 `2381082e...`, 0 all-zero 4 KiB pages; improved single-stream decode +6.1% over the earlier `5f452e1` weights). The [preparation script](scripts/prepare_dspark.sh) pins that exact commit, generates a standalone MLA config and verifies SHA-256 hashes.

The following observations apply to the **damaged Dec 25 upload** (`209b980d...`) only.

- **File:** `inclusionAI/Ling-3.3-flash-dspark/draft_model.safetensors`
- **Commit:** `209b980dcb8f20f130dabf04f279fdb4ecfe6f0c`
- **LFS SHA256:** `489e2d54b8c33a9b95c099ebb96ccb8b0c4aba8ad494a99c5e764cc0a5230f46`
- **Damage:** **21.30% of the file's 4 KB pages (`668,658 / 3,139,002`) are all-zero** at exact `0x1000` page boundaries, wiping out **787 / 1,204 tensors** across all three DSpark layers.

| Tensor (BF16 `[4096]`) | Exact Zero Elements | Notes |
|---|---:|---|
| `dspark.final_layernorm.weight` | 2,598 / 4,096 (**63.4%**) | Zero run starts at exact 4 KB boundary `0x2e433000` |
| `dspark.layers.0.input_layernorm.weight` | 3,545 / 4,096 (**86.5%**) | |
| `dspark.layers.0.post_attention_layernorm.weight` | 3,802 / 4,096 (**92.8%**) | |
| `dspark.layers.1.post_attention_layernorm.weight` | 2,048 / 4,096 (**50.0%**) | |
| `dspark.layers.2.input_layernorm.weight` | 2,048 / 4,096 (**50.0%**) | |
| `dspark.layers.2.post_attention_layernorm.weight` | 3,289 / 4,096 (**80.3%**) | |

- **Verified independently:** Both our vLLM DSpark wiring and a standalone PyTorch reference matched token-for-token and collapsed to **1.19 acceptance** (`pos0=16.1%`, `pos1=1.9%`, `pos2=0.2%` — only the untouched Markov head firing).
- **Community GGUF derived from the same upload:** We also checked `V3sr/Ling-3.3-flash-dspark-chonk-GGUF` (`Ling-3.3-flash-dspark-BF16.gguf`) via HTTP Range fetch and confirmed the exact same zero counts (`output_norm`: 2,598/4,096, `blk.0.attn_norm`: 3,545/4,096, `blk.0.ffn_norm`: 3,802/4,096).
- **Inspect the affected revision with HTTP range requests:**
  ```bash
  python3 scripts/verify_dspark_corruption.py
  ```

## Key Optimizations in `b12x_262k`

1. **Hybrid Block-FP8 Trunk + NVFP4 Routed Experts (`scripts/merge_fp8_trunk.py` + `patches/patch_fp8.py`):**
   - Official `inclusionAI/Ling-3.3-flash` (~567 GB FP8) overflows 4×128 GB DGX Sparks.
   - Community NVFP4 conversions kept the trunk (attention + shared experts + dense layers 0–3) in **BF16** (~30 GB/step across ranks, capping decode at `15.47 tok/s`).
   - Merging official block-FP8 trunk tensors with NVFP4 routed experts cuts trunk bandwidth in half (~3.7 GB/rank) and unlocks +70% decode immediately.
2. **Native Blackwell `B12xFp8BlockLinearKernel` instead of DeepGEMM:**
   - PyTorch profiler traces on `hum0` showed `DeepGemmFp8BlockLinearKernel` consumed **~59% of the C1 decode step** (~22.5 ms/step, ~124 GB/s) due to dynamic FP8 activation quant + split-K reduction.
   - Disabling DeepGEMM/Cutlass/FlashInfer block linear kernels routes 414 FP8 trunk layers to **`B12xFp8BlockLinearKernel`** (and 9 `fused_qkv_a_proj` layers to `MarlinFp8LinearKernel`), lifting C1 from **26.33 → 28.18 tok/s (+7.0%)** while keeping cold prefill at **1,610–1,642 tok/s**.
3. **Humming NVFP4 MoE (`--moe-backend humming`):**
   - Supports `SWIGLUSTEP` natively across all 68 MoE layers (L4–71) and beat both Marlin and b12x/Marlin-split on concurrency and prefill.
4. **SparkNet v0.6.0 Direct One-Shot RoCEv2 Collectives:**
   - `oneshot_allreduce_kernel` runs at **14.6 µs median** (~2.1 ms/step across 144 calls) over dual-HCA 200G lossless RoCEv2.
   - **Critical fix:** set `SPARKNET_ROCE_TIMEOUT_MS=300000` (the 30s default times out ranks 1–3 while rank 0 runs FlashInfer sparse-MLA autotune).
5. **Page-Aligned Chunking & Concurrency (`SEQS=32`, `BATCH=3328`):**
   - Ling-3.3's hybrid KDA/MLA page size aligns to **1,664 tokens**. Setting `BATCH=3328` (`2 × 1664`) avoids partial-chunk waste, and `SEQS=32` unlocks **C16 = 153.9–155.0 tok/s** with **0.68s TTFT** (vs 7.92s at `SEQS=8`).

---

## Quickstart

Run from the repo root on Linux ARM64 with Docker, NVIDIA GPU support, Python 3, curl, unzip and the Hugging Face CLI. Use four idle Sparks on a trusted dual-HCA RoCE fabric. Review the model code before launch because vLLM uses `--trust-remote-code`. The API binds to loopback.

### 1. Prepare weights on a writable filesystem

Use an empty output directory. The merge hard-links expert files on the same filesystem. Share the prepared directories read-only over the fabric or replicate them to the same paths on each rank.

```bash
set -e
m=/var/tmp/models
hf download Xylolabs/Ling-3.3-flash-NVFP4 --local-dir "$m/Ling-3.3-flash-NVFP4"
hf download inclusionAI/Ling-3.3-flash --revision dc830a57e4d00d675978946b7a48f33115a6af6c \
  config.json model.safetensors.index.json model-00001-of-00053.safetensors model-00002-of-00053.safetensors \
  --local-dir "$m/Ling-3.3-flash-fp8trunk"
python3 scripts/merge_fp8_trunk.py
bash scripts/prepare_dspark.sh
```

### 2. Prepare the runtime on each node

The tested stack used a locally tagged dev845 base with a dev872 vLLM wheel overlay and SparkNet v0.6.0. The Dockerfile uses the recorded nightly build commit. We checked generated patches and dry-run arguments against all four deployed ranks, excluding profiling. A fresh build from the public image tag remains unverified. Override it with `--build-arg BASE_IMAGE=your-compatible-image` if needed.

```bash
set -e
docker build -t ling33-sparknet:v1 -f docker/Dockerfile.sparknet docker
pin=/var/tmp/models/ling33-runtime/pinned
rev=999a4e760afe903c0e887dbf1969166fb621f077
wheel=vllm-0.36.0rc1.dev872%2Bg999a4e760-cp311-abi3-manylinux_2_28_aarch64.whl
# Extract once into a fresh directory. Skip extraction and effort.py on prepared shared mounts.
test ! -e "$pin/vllm"
mkdir -p "$pin"
curl -fSL "https://wheels.vllm.ai/$rev/$wheel" -o "$pin/runtime.whl"
unzip -q "$pin/runtime.whl" -d "$pin"
python3 patches/effort.py "$pin"
python3 patches/patch_fp8.py "$pin/vllm/model_executor/layers/quantization/fp8.py" patches/fp8.py
python3 patches/mark_csa.py < "$pin/vllm/models/bailing_v3/nvidia/ops/csa.py" > patches/csa.py
python3 patches/patch_sched_interleave.py "$pin/vllm/v1/core/sched/scheduler.py" patches/scheduler_il.py
```

The launcher disables specific FP8 linear kernels to select B12x while keeping `VLLM_USE_DEEP_GEMM=1` for fused CSA, and mounts `patches/scheduler_il.py` with `--prefill-schedule-interval 5 --long-prefill-token-threshold 1792`. Look for `LING_INTERLEAVE_STRICT active` at boot and `LING_CSA_FUSED_PREFILL_COMPLETED` after a long prompt.

### 3. Launch workers first, then the head

Match the HCA names, subnet mapping and NCCL address range in [the shared launcher](launch-b12x-262k.sh) to your fabric. Set the same four addresses in rank order on every node. Run the dry check on each node with its own rank (0–3). It hashes the draft and prints the Docker command.

```bash
export NODE_IPS="10.73.0.1 10.73.0.2 10.73.0.3 10.73.0.4"  # example
rank=1  # change per host
DRY_RUN=1 ./launch-dspark-262k.sh "$rank"
```

After all checks pass, run the following once per host in order **1, 2, 3, 0**. Use only one recipe at a time.

```bash
./launch-dspark-262k.sh "$rank"
docker logs -f ling33-tp4
```

### 4. Benchmark on rank 0

```bash
base=http://127.0.0.1:8899
curl -fsS "$base/v1/models"
python3 bench/hc_bench.py "$base" warm Ling-3.3-flash
python3 bench/hc_bench.py "$base" opt1 Ling-3.3-flash
python3 bench/lc_bench.py "$base" opt1 Ling-3.3-flash
# Stricter harness. Uses port 8899 and the ling33-tp4 container name.
mkdir -p out && python3 bench/matched_bench.py opt1 out
```

## Credits

- [inclusionAI](https://huggingface.co/inclusionAI) for [Ling-3.3-flash](https://huggingface.co/inclusionAI/Ling-3.3-flash) (MIT).
- [Xylolabs](https://huggingface.co/Xylolabs) for the NVFP4 routed experts.
- [vLLM](https://github.com/vllm-project/vllm) for BailingMoeV3, B12x, and Humming kernel support.
- [christopherowen/dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking) for SparkNet v0.6.0 one-shot RoCE collectives.

Unofficial community recipe, not affiliated with inclusionAI or NVIDIA. MIT License.
