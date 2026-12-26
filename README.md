# Ling-3.3-flash (Hybrid Block-FP8 Trunk + NVFP4 Experts) on 4× DGX Spark

Tuned **vLLM TP4** serving recipe for **[`inclusionAI/Ling-3.3-flash`](https://huggingface.co/inclusionAI/Ling-3.3-flash)** (564B total / 25B active hybrid-linear MoE, MIT, native text+image+video, 1M context) on **4× NVIDIA DGX Spark (GB10, `sm_121a`)** over 200G dual-HCA lossless RoCEv2.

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

## Why There Is No DSpark Drafter Yet (Upstream Corruption)

Unlike `Ling-3.2-flash` (which had built-in MTP layers), `Ling-3.3-flash` sets `num_nextn_predict_layers: 0` and ships speculative decoding as a separate 3-layer DSpark drafter: **[`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark)**.

With a working DSpark drafter (3.5–4.5× acceptance), this `b12x_262k` stack should immediately jump from **28.1 tok/s** to **~65–95+ tok/s** single-stream decode.

However, **the current Hugging Face upload of `draft_model.safetensors` is corrupted upstream**:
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
- **Reproduce in 2 seconds (no download required):**
  ```bash
  python3 scripts/verify_dspark_corruption.py
  ```

Once `inclusionAI` re-uploads an intact `draft_model.safetensors`, drop it in and re-enable `--speculative-config '{"method":"dspark",...}'` on top of `launch-b12x-262k.sh`.

---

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

### 1. Build the Hybrid FP8-Trunk + NVFP4-Experts Checkpoint
1. Download the NVFP4 routed experts (`Ling-3.3-flash-NVFP4`) and the official FP8 trunk shards (`inclusionAI/Ling-3.3-flash`) into `$MODELS_DIR`.
2. Merge them (hard-links expert shards, rewrites only trunk shards):
   ```bash
   python3 scripts/merge_fp8_trunk.py
   ```
3. Patch vLLM's `fp8.py` so `expert_dtype="nvfp4a16"` dispatches to `ModelOptNvFp4FusedMoE`:
   ```bash
   python3 patches/patch_fp8.py /path/to/vllm/model_executor/layers/quantization/fp8.py ./patches/fp8.py
   ```

### 2. Launch on 4× DGX Spark (TP4)
Start workers (ranks 1, 2, 3) then head (rank 0):
```bash
# On each node (rank 0 = head, ranks 1-3 = headless workers):
MODEL_DIR=/var/tmp/models/Ling-3.3-flash-NVFP4-FP8T \
MASTER_ADDR=10.73.0.3 \
./launch-b12x-262k.sh <rank>
```

### 3. Benchmark & Verify
```bash
python3 bench/hc_bench.py http://127.0.0.1:8899 b12x_262k Ling-3.3-flash
python3 bench/lc_bench.py http://127.0.0.1:8899 b12x_262k Ling-3.3-flash
```

See [`docs/HILLCLIMB.md`](docs/HILLCLIMB.md) for the full 15-arm experiment log, profiler breakdown, and rejected levers.

---

## Credits

- [inclusionAI](https://huggingface.co/inclusionAI) for [Ling-3.3-flash](https://huggingface.co/inclusionAI/Ling-3.3-flash) (MIT).
- [Xylolabs](https://huggingface.co/Xylolabs) for the NVFP4 routed experts.
- [vLLM](https://github.com/vllm-project/vllm) for BailingMoeV3, B12x, and Humming kernel support.
- [christopherowen/dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking) for SparkNet v0.6.0 one-shot RoCE collectives.

Unofficial community recipe, not affiliated with inclusionAI or NVIDIA. MIT License.
