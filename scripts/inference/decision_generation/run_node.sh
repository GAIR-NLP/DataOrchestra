#!/bin/bash
# Per-node driver for inference/decision_generation. Brings up K vLLM
# servers on this node's GPUs, waits for health, then forks K Python workers
# pinned to each unit. Workers race peer units (this node + peer nodes) for
# per-output-file O_EXCL claims on a shared FS.

set -euo pipefail

: "${MODEL_PATH:?MODEL_PATH is required}"
: "${SERVED_MODEL_NAME:?SERVED_MODEL_NAME is required}"
: "${INPUT_DIR:?INPUT_DIR is required}"
: "${OUTPUT_DIR:?OUTPUT_DIR is required}"

OVERWRITE="${OVERWRITE:-0}"

TP="${TP:-8}"
BASE_PORT="${BASE_PORT:-8001}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"
MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-256}"
DROP_THRESHOLD="${DROP_THRESHOLD:-2}"
CHUNK_SIZE="${CHUNK_SIZE:-1024}"
CHUNK_TOKENIZER="${CHUNK_TOKENIZER:-Qwen/Qwen3-8B}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
MIN_P="${MIN_P:-0.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.5}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
ENABLE_THINKING="${ENABLE_THINKING:-0}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
DROP_MAX_TOKENS="${DROP_MAX_TOKENS:-512}"
DECISION_MAX_TOKENS="${DECISION_MAX_TOKENS:-4096}"
MAX_RETRIES="${MAX_RETRIES:-19}"
RETRY_BASE_DELAY="${RETRY_BASE_DELAY:-1.0}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-1800}"
HEALTH_TIMEOUT_SEC="${HEALTH_TIMEOUT_SEC:-1800}"
KEEP_SERVERS_ON_EXIT="${KEEP_SERVERS_ON_EXIT:-0}"
VLLM_PORT_BASE="${VLLM_PORT_BASE:-28000}"
VLLM_PORT_STRIDE="${VLLM_PORT_STRIDE:-100}"

LOG_DIR="${LOG_DIR:-$OUTPUT_DIR/_logs}"
mkdir -p "$LOG_DIR"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SERVE_UNIT_SCRIPT="$REPO_ROOT/scripts/inference/serve_unit.sh"
NODE_RANK="${PET_NODE_RANK:-0}"
HOST_TAG="$(hostname)#${NODE_RANK}"

if [[ -z "${GPUS_PER_NODE:-}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        GPUS_PER_NODE="$(nvidia-smi -L 2>/dev/null | wc -l)"
    fi
    GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
fi

if (( GPUS_PER_NODE % TP != 0 )); then
    echo "[decision_gen_v5.run_node] GPUS_PER_NODE=$GPUS_PER_NODE not divisible by TP=$TP" >&2
    exit 1
fi
UNITS_PER_NODE=$(( GPUS_PER_NODE / TP ))

echo "[decision_gen_v5.run_node] host=$HOST_TAG gpus=$GPUS_PER_NODE TP=$TP units=$UNITS_PER_NODE base_port=$BASE_PORT model=$SERVED_MODEL_NAME overwrite=$OVERWRITE"

declare -a SERVER_PIDS=()
for ((u=0; u<UNITS_PER_NODE; u++)); do
    PORT=$((BASE_PORT + u))
    GPUS=""
    for ((g=0; g<TP; g++)); do
        idx=$(( u*TP + g ))
        GPUS="${GPUS}${idx},"
    done
    GPUS="${GPUS%,}"

    UNIT_VLLM_PORT=$(( VLLM_PORT_BASE + u * VLLM_PORT_STRIDE ))
    UNIT_MASTER_PORT=$(( UNIT_VLLM_PORT + VLLM_PORT_STRIDE / 2 ))

    SERVER_LOG="$LOG_DIR/server.${HOST_TAG//\//_}.unit${u}.port${PORT}.log"
    echo "[decision_gen_v5.run_node] spawn server unit=$u port=$PORT vllm_port=$UNIT_VLLM_PORT master_port=$UNIT_MASTER_PORT gpus=$GPUS log=$SERVER_LOG"

    CUDA_VISIBLE_DEVICES="$GPUS" \
    MODEL_PATH="$MODEL_PATH" \
    SERVED_MODEL_NAME="$SERVED_MODEL_NAME" \
    PORT="$PORT" \
    TP="$TP" \
    MEM_FRACTION="$MEM_FRACTION" \
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-}" \
    VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}" \
    VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}" \
    VLLM_PORT="$UNIT_VLLM_PORT" \
    MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" \
    MASTER_PORT="$UNIT_MASTER_PORT" \
        bash "$SERVE_UNIT_SCRIPT" >"$SERVER_LOG" 2>&1 &
    SERVER_PIDS+=( "$!" )
done

cleanup_servers() {
    if [[ "$KEEP_SERVERS_ON_EXIT" == "1" ]]; then
        echo "[decision_gen_v5.run_node] KEEP_SERVERS_ON_EXIT=1; leaving servers up"
        return
    fi
    echo "[decision_gen_v5.run_node] tearing down ${#SERVER_PIDS[@]} server(s)"
    for pid in "${SERVER_PIDS[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    sleep 2
    for pid in "${SERVER_PIDS[@]}"; do
        kill -KILL "$pid" 2>/dev/null || true
    done
}
trap cleanup_servers EXIT

echo "[decision_gen_v5.run_node] waiting for ${UNITS_PER_NODE} server(s) (timeout=${HEALTH_TIMEOUT_SEC}s)"
DEADLINE=$(( $(date +%s) + HEALTH_TIMEOUT_SEC ))
for ((u=0; u<UNITS_PER_NODE; u++)); do
    PORT=$((BASE_PORT + u))
    URL="http://127.0.0.1:${PORT}/v1/models"
    while true; do
        if curl -fsS --max-time 5 "$URL" >/dev/null 2>&1; then
            echo "[decision_gen_v5.run_node] unit $u (port $PORT) ready"
            break
        fi
        if (( $(date +%s) > DEADLINE )); then
            echo "[decision_gen_v5.run_node] unit $u (port $PORT) failed health by ${HEALTH_TIMEOUT_SEC}s; aborting" >&2
            exit 1
        fi
        if ! kill -0 "${SERVER_PIDS[$u]}" 2>/dev/null; then
            echo "[decision_gen_v5.run_node] unit $u (port $PORT) server PID ${SERVER_PIDS[$u]} died; check $LOG_DIR" >&2
            exit 1
        fi
        sleep 5
    done
done
echo "[decision_gen_v5.run_node] all servers healthy"

declare -a WORKER_PIDS=()
cd "$REPO_ROOT"

THINKING_FLAG=$([ "$ENABLE_THINKING" = "1" ] && echo "--enable_thinking" || echo "--no-enable_thinking")
OVERWRITE_FLAG=$([ "$OVERWRITE" = "1" ] && echo "--overwrite" || echo "--no-overwrite")

for ((u=0; u<UNITS_PER_NODE; u++)); do
    PORT=$((BASE_PORT + u))
    UNIT_TAG="$(hostname)#${NODE_RANK}.unit${u}.p${PORT}"
    WORKER_LOG="$LOG_DIR/worker.${UNIT_TAG//\//_}.log"
    echo "[decision_gen_v5.run_node] spawn worker unit=$u port=$PORT tag=$UNIT_TAG log=$WORKER_LOG"

    python -m inference.decision_generation.distributed_run \
        --input_dir   "$INPUT_DIR" \
        --output_dir  "$OUTPUT_DIR" \
        --unit_id     "$UNIT_TAG" \
        --server_url  "http://127.0.0.1:${PORT}/v1" \
        --api_key     "EMPTY" \
        --model_name  "$SERVED_MODEL_NAME" \
        --max_concurrent_requests "$MAX_CONCURRENT_REQUESTS" \
        $OVERWRITE_FLAG \
        --drop_threshold  "$DROP_THRESHOLD" \
        --chunk_size      "$CHUNK_SIZE" \
        --chunk_tokenizer "$CHUNK_TOKENIZER" \
        --temperature        "$TEMPERATURE" \
        --top_p              "$TOP_P" \
        --top_k              "$TOP_K" \
        --min_p              "$MIN_P" \
        --presence_penalty   "$PRESENCE_PENALTY" \
        --repetition_penalty "$REPETITION_PENALTY" \
        $THINKING_FLAG \
        --reasoning_effort "$REASONING_EFFORT" \
        --drop_max_tokens     "$DROP_MAX_TOKENS" \
        --decision_max_tokens "$DECISION_MAX_TOKENS" \
        --max_retries     "$MAX_RETRIES" \
        --retry_base_delay "$RETRY_BASE_DELAY" \
        --request_timeout "$REQUEST_TIMEOUT" \
        ${PYTHON_EXTRA_ARGS:-} \
        >"$WORKER_LOG" 2>&1 &
    WORKER_PIDS+=( "$!" )
done

echo "[decision_gen_v5.run_node] waiting for ${#WORKER_PIDS[@]} worker(s) to finish"
EXIT_RC=0
for pid in "${WORKER_PIDS[@]}"; do
    if ! wait "$pid"; then
        EXIT_RC=1
    fi
done
echo "[decision_gen_v5.run_node] workers finished, rc=$EXIT_RC"
exit "$EXIT_RC"
