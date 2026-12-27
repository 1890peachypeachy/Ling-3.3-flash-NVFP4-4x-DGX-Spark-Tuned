#!/usr/bin/env bash
# Shared launcher for Ling-3.3-flash (Hybrid Block-FP8 trunk + NVFP4 routed experts)
# on 4x NVIDIA DGX Spark (GB10, sm_121a) with SparkNet v0.6.0 + B12x FP8 trunk + Humming MoE.
#
# Usage:
#   ./launch-b12x-262k.sh <rank>   # rank 0 = head (:8899), ranks 1..3 = headless workers
#
# Override defaults via env vars:
#   MODEL_DIR, FP8_PATCH_FILE, PINNED_VLLM_DIR, CACHE_DIR, IMAGE, MASTER_ADDR,
#   NODE_IPS ("ip0 ip1 ip2 ip3"), PORT, CTX, SEQS, BATCH, GMU

set -euo pipefail

RANK="${1:?Usage: $0 <rank: 0|1|2|3>}"
case "$RANK" in 0|1|2|3) ;; *) echo "Invalid rank: $RANK" >&2; exit 2 ;; esac

IMAGE="${IMAGE:-ling33-sparknet:v1}"
MODEL_DIR="${MODEL_DIR:-/var/tmp/models/Ling-3.3-flash-NVFP4-FP8T}"
FP8_PATCH_FILE="${FP8_PATCH_FILE:-$(cd "$(dirname "$0")" && pwd)/patches/fp8.py}"
PINNED_VLLM_DIR="${PINNED_VLLM_DIR:-/var/tmp/models/ling33-runtime/pinned}"
CACHE_DIR="${CACHE_DIR:-/var/tmp/ling33-cache}"

# Fabric IPs in rank order (rank 0 first)
read -r -a IPS <<< "${NODE_IPS:-10.73.0.3 10.73.0.1 10.73.0.2 10.73.0.4}"
MASTER_ADDR="${MASTER_ADDR:-${IPS[0]}}"
MASTER_PORT="${MASTER_PORT:-29551}"
HOST_IP="${IPS[$RANK]}"
NET_IF="${NET_IF:-$(ip -o addr show | awk -v ip="$HOST_IP/" 'index($4,ip)==1 {print $2}')}"

PORT="${PORT:-8899}"
HOST="${HOST:-127.0.0.1}"
# No-draft profile. DSpark overrides these with the tuned d26k5_il5_opt1 values.
default_seqs=32
default_batch=3328       # 2 x 1664 aligned KDA/MLA page size
PROXY_CPU=fast
ALLREDUCE_CAP=524288
ALLREDUCE_MAX=262144
ALLGATHER_MAX=262144
MAX_NCHANNELS=4
NCCL_BUF=4194304
TUNE_ARGS=(-e NCCL_ALGO=Ring)
if [[ ${LING_DSPARK:-0} == 1 ]]; then
  default_seqs=16
  default_batch=5376     # 3 x 1792 KV blocks
  PROXY_CPU=big
  ALLREDUCE_CAP=2097152
  ALLREDUCE_MAX=2097152
  ALLGATHER_MAX=4194304
  MAX_NCHANNELS=8
  NCCL_BUF=1048576
  # GB10 Cortex-X925 cores. NCCL picks its own algorithm in this profile.
  TUNE_ARGS=(--cpuset-cpus "${CPUSET:-5-9,15-19}" -e MALLOC_ARENA_MAX=2 -e CUDA_DEVICE_MAX_CONNECTIONS=32)
fi
CTX="${CTX:-262144}"
SEQS="${SEQS:-$default_seqs}"
DEEP_GEMM=0
BATCH="${BATCH:-$default_batch}"
GMU="${GMU:-0.84}"
KVD="${KVD:-fp8}"
CONTAINER_NAME="${CONTAINER_NAME:-ling33-tp4}"

EXTRA_ARGS=()
if [ "$RANK" != "0" ]; then
  EXTRA_ARGS+=(--headless)
fi

MOUNT_ARGS=(
  -v "$MODEL_DIR:/models/Ling-3.3-flash-NVFP4:ro"
  -v "$CACHE_DIR:/cache"
)
if [ -d "$PINNED_VLLM_DIR" ]; then
  MOUNT_ARGS+=(-v "$PINNED_VLLM_DIR:/pin:ro" -e PYTHONPATH=/pin)
fi
if [ -f "$FP8_PATCH_FILE" ]; then
  MOUNT_ARGS+=(-v "$FP8_PATCH_FILE:/pin/vllm/model_executor/layers/quantization/fp8.py:ro")
fi

if [[ ${LING_DSPARK:-0} == 1 ]]; then
  DEEP_GEMM=1
  DRAFT_DIR="${DRAFT_DIR:-/var/tmp/models/Ling-3.3-flash-dspark-7516999}"
  CSA_FILE="${CSA_FILE:-$(dirname "$FP8_PATCH_FILE")/csa.py}"
  SCHED_FILE="${SCHED_FILE:-$(dirname "$FP8_PATCH_FILE")/scheduler_il.py}"
  PREFILL_INTERVAL="${PREFILL_INTERVAL:-5}"
  LONG_PREFILL_THRESHOLD="${LONG_PREFILL_THRESHOLD:-1792}"
  for file in "$PINNED_VLLM_DIR/vllm/__init__.py" "$MODEL_DIR/config.json" "$FP8_PATCH_FILE" "$CSA_FILE" "$SCHED_FILE" "$DRAFT_DIR/draft_model.safetensors.index.json"; do
    [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 1; }
  done
  [[ -n "$NET_IF" ]] || { echo "Check NODE_IPS and NET_IF" >&2; exit 1; }
  (cd "$DRAFT_DIR" && sha256sum -c - <<'HASHES'
2381082eb6eac4383306cce5e212b566094504befdf6cc0510e68b8c6b1c2dbd  draft_model.safetensors
5ee07f1d4f5ac590800c812b38eb94f2b9fb8230b853194acc9a5ad35adb8359  config.json
bdc1068b529c502826469ef836f6aba9fc5aa2e4b1dedb4f155cf004171c61f9  draft_model.safetensors.index.json
HASHES
  )
  MOUNT_ARGS+=(-v "$DRAFT_DIR:/models/Ling-3.3-flash-dspark:ro"
    -v "$CSA_FILE:/pin/vllm/models/bailing_v3/nvidia/ops/csa.py:ro"
    -v "$SCHED_FILE:/pin/vllm/v1/core/sched/scheduler.py:ro")
  EXTRA_ARGS+=(
    --speculative-config '{"method":"dspark","model":"/models/Ling-3.3-flash-dspark","num_speculative_tokens":5,"attention_backend":"TRITON_MLA","moe_backend":"triton","enable_adaptive_verification":false}'
    --prefill-schedule-interval "$PREFILL_INTERVAL"
    --long-prefill-token-threshold "$LONG_PREFILL_THRESHOLD"
  )
fi

if [[ ${DRY_RUN:-0} == 1 ]]; then
  docker() { printf '%q ' docker "$@"; echo; }
else
  mkdir -p "$CACHE_DIR"
fi

docker run --restart no --name "$CONTAINER_NAME" -d \
  --gpus all --network host --ipc host \
  --memory 110g --memory-swap 110g --ulimit memlock=-1:-1 \
  --cap-add IPC_LOCK --device /dev/infiniband:/dev/infiniband \
  "${MOUNT_ARGS[@]}" \
  "${TUNE_ARGS[@]}" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_HOST_IP="$HOST_IP" \
  -e HF_HOME=/cache/hf \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_CACHE_ROOT=/cache/vllm \
  -e VLLM_USE_DEEP_GEMM="$DEEP_GEMM" \
  -e VLLM_DEEP_GEMM_WARMUP=skip \
  -e VLLM_DISABLED_KERNELS=FlashInferFp8DeepGemmDynamicBlockLinearKernel,DeepGemmFp8BlockLinearKernel,FlashInferTrtllmFp8BlockLinearKernel,CutlassFp8BlockLinearKernel \
  -e LING32_SPARKNET=1 \
  -e SPARKNET_ROCE_TOPOLOGY=direct \
  -e SPARKNET_TRANSPORT=oneshot-switched \
  -e SPARKNET_ROCE_HCA=rocep1s0f1,roceP2p1s0f1 \
  -e SPARKNET_ROCE_TRAFFIC_CLASS=106 \
  -e SPARKNET_ROCE_PROXY_CPU="$PROXY_CPU" \
  -e SPARKNET_ROCE_TIMEOUT_MS=300000 \
  -e SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES="$ALLREDUCE_CAP" \
  -e SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES="$ALLREDUCE_MAX" \
  -e SPARKNET_ROCE_ALLGATHER_MAX_BYTES="$ALLGATHER_MAX" \
  -e 'SPARKNET_ROCE_SUBNETS={"roceP2p1s0f1":"10.74.0.0/24","rocep1s0f1":"10.73.0.0/24"}' \
  -e NCCL_NET=IB \
  -e NCCL_IB_DISABLE=0 \
  -e NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 \
  -e NCCL_IB_GID_INDEX=3 \
  -e NCCL_IB_TC=106 \
  -e NCCL_IB_SL=3 \
  -e NCCL_MIN_NCHANNELS=4 \
  -e NCCL_MAX_NCHANNELS="$MAX_NCHANNELS" \
  -e NCCL_IB_ROCE_VERSION_NUM=2 \
  -e NCCL_IB_ADDR_FAMILY=AF_INET \
  -e NCCL_IB_ADDR_RANGE=10.73.0.0/24 \
  -e NCCL_IB_SUBNET_AWARE_ROUTING=1 \
  -e NCCL_IB_SUBNET_PREFIX_LEN=24 \
  -e NCCL_PROTO=^LL128 \
  -e NCCL_BUFFSIZE="$NCCL_BUF" \
  -e NCCL_P2P_NET_CHUNKSIZE=524288 \
  -e NCCL_NCHANNELS_PER_NET_PEER=2 \
  -e NCCL_SOCKET_IFNAME="$NET_IF" \
  -e GLOO_SOCKET_IFNAME="$NET_IF" \
  -e TP_SOCKET_IFNAME="$NET_IF" \
  -e NCCL_NVLS_ENABLE=0 \
  -e NCCL_CROSS_NIC=0 \
  -e NCCL_IB_MERGE_NICS=0 \
  -e NCCL_CUMEM_ENABLE=0 \
  --entrypoint python3 "$IMAGE" -m vllm.entrypoints.cli.main serve /models/Ling-3.3-flash-NVFP4 \
  --served-model-name Ling-3.3-flash \
  --host "$HOST" --port "$PORT" \
  --tensor-parallel-size 4 --distributed-executor-backend mp \
  --nnodes 4 --node-rank "$RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  --max-model-len "$CTX" \
  --max-num-seqs "$SEQS" \
  --max-num-batched-tokens "$BATCH" \
  --gpu-memory-utilization "$GMU" \
  --kv-cache-dtype "$KVD" \
  --moe-backend humming \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"\n\nI should stop thinking and answer directly now.\n</think>"}' \
  --reasoning-parser ling3 \
  --tool-call-parser ling3 \
  --enable-auto-tool-choice \
  --trust-remote-code \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
