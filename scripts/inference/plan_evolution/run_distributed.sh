#!/bin/bash
# Distributed driver for inference/plan_evolution — TWO NODES per group.
#
#   ROLE=teacher : 8 GPUs -> teacher server (TP=8). No worker.
#                  Teacher serves the three verifier roles:
#                    np_verifier / sr_verifier / pa_verifier.
#   ROLE=tools   : GPUs 0-3 -> NP server (TP=4)
#                  GPUs 4-7 -> SR/PA server (TP=4)
#                  runs the worker, which hits the partner teacher's TEACHER_URL
#                  + local NP_URL / SR_PA_URL.
#
# Pairing is automatic via a shared-FS rendezvous directory (no need for the
# launcher to inject TEACHER_URL per pair):
#   teacher writes  $RENDEZVOUS_DIR/group_${GROUP_IDX}/teacher.host  (ip,port)
#   tools   reads   that file, derives TEACHER_URL, then waits its /health
#   tools   writes  $RENDEZVOUS_DIR/group_${GROUP_IDX}/tools.done    on exit
#   teacher tears down when tools.done appears (or on signal).
#
# Defaults from PET_NODE_RANK: rank%2 -> ROLE, rank/2 -> GROUP_IDX. Multi-group
# launches just need PET_NODE_RANK per node; same shared FS does the rest.
# Set ROLE / GROUP_IDX / TEACHER_URL explicitly to bypass.
#
# Per-unit port windows on the SAME node:
#   teacher : vllm 28000-28099 (master 28050)
#   NP      : vllm 28100-28199 (master 28150)
#   SR/PA   : vllm 28200-28299 (master 28250)

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

ROLE=${ROLE:-}
if [[ -z "$ROLE" ]]; then
    if (( ${PET_NODE_RANK:-0} % 2 == 0 )); then ROLE=teacher; else ROLE=tools; fi
fi
case "$ROLE" in
    teacher|tools) ;;
    *) echo "[run_distributed] invalid ROLE=$ROLE (expected teacher|tools)" >&2; exit 1 ;;
esac

GROUP_IDX=${GROUP_IDX:-}
if [[ -z "$GROUP_IDX" ]]; then
    GROUP_IDX=$(( ${PET_NODE_RANK:-0} / 2 ))
fi
if [[ -n "${PET_NNODES:-}" ]] && (( PET_NNODES % 2 != 0 )); then
    echo "[run_distributed] WARNING: PET_NNODES=$PET_NNODES is odd; last rank will be unpaired" >&2
fi

MY_IP="$(hostname -I | awk '{print $1}')"
HOST_TAG="$(hostname)"

echo "[run_distributed] host=$HOST_TAG ip=$MY_IP PET_NODE_RANK=${PET_NODE_RANK:-?} ROLE=$ROLE GROUP_IDX=$GROUP_IDX"

TEACHER_MODEL_PATH=${TEACHER_MODEL_PATH:-/path/to/ckpts/Qwen3-235B-A22B-Instruct-2507}
TEACHER_SERVED_NAME=${TEACHER_SERVED_NAME:-Qwen3-235B-A22B-Instruct-2507}

NP_MODEL_PATH=${NP_MODEL_PATH:-/path/to/ckpts/noise_pruning_qwen3_0.6b_base}
NP_SERVED_NAME=${NP_SERVED_NAME:-DataOrchestra-NP-0.6B}

SR_PA_MODEL_PATH=${SR_PA_MODEL_PATH:-/path/to/ckpts/Qwen3-4B}
SR_PA_SERVED_NAME=${SR_PA_SERVED_NAME:-Qwen3-4B}

INPUT_DIR="/path/to/data/decision_generation_output"
OUTPUT_DIR="/path/to/data/plan_evolution_output"

RENDEZVOUS_DIR=${RENDEZVOUS_DIR:-$OUTPUT_DIR/_rendezvous}
GROUP_DIR="$RENDEZVOUS_DIR/group_${GROUP_IDX}"
TEACHER_HOST_FILE="$GROUP_DIR/teacher.host"
DONE_MARKER="$GROUP_DIR/tools.done"
TEACHER_DRAIN_TIMEOUT_SEC=${TEACHER_DRAIN_TIMEOUT_SEC:-86400}
PEER_TEACHER_WAIT_SEC=${PEER_TEACHER_WAIT_SEC:-3000}

TEACHER_PORT=${TEACHER_PORT:-8001}
TEACHER_TP=${TEACHER_TP:-8}
TEACHER_GPUS=${TEACHER_GPUS:-0,1,2,3,4,5,6,7}
TEACHER_MEM_FRACTION=${TEACHER_MEM_FRACTION:-0.90}
TEACHER_VLLM_PORT=${TEACHER_VLLM_PORT:-28000}
TEACHER_MASTER_PORT=${TEACHER_MASTER_PORT:-28050}

NP_PORT=${NP_PORT:-9001}
NP_TP=${NP_TP:-4}
NP_GPUS=${NP_GPUS:-0,1,2,3}
NP_MEM_FRACTION=${NP_MEM_FRACTION:-0.85}
NP_VLLM_PORT=${NP_VLLM_PORT:-28100}
NP_MASTER_PORT=${NP_MASTER_PORT:-28150}

SR_PA_PORT=${SR_PA_PORT:-9002}
SR_PA_TP=${SR_PA_TP:-4}
SR_PA_GPUS=${SR_PA_GPUS:-4,5,6,7}
SR_PA_MEM_FRACTION=${SR_PA_MEM_FRACTION:-0.85}
SR_PA_VLLM_PORT=${SR_PA_VLLM_PORT:-28200}
SR_PA_MASTER_PORT=${SR_PA_MASTER_PORT:-28250}

SERVE_LOCAL=${SERVE_LOCAL:-1}
TEACHER_URL=${TEACHER_URL:-http://127.0.0.1:${TEACHER_PORT}/v1}
NP_URL=${NP_URL:-http://127.0.0.1:${NP_PORT}/v1}
SR_PA_URL=${SR_PA_URL:-http://127.0.0.1:${SR_PA_PORT}/v1}
TEACHER_API_KEY=${TEACHER_API_KEY:-EMPTY}
HEALTH_TIMEOUT_SEC=${HEALTH_TIMEOUT_SEC:-3000}

UNIT_ID=${UNIT_ID:-$HOST_TAG#group${GROUP_IDX}}
LOG_DIR=${LOG_DIR:-$OUTPUT_DIR/_logs}
mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$GROUP_DIR"

MAX_CONCURRENT_REQUESTS=${MAX_CONCURRENT_REQUESTS:-512}
OVERWRITE=${OVERWRITE:-0}
MAX_REFINE_ATTEMPTS=${MAX_REFINE_ATTEMPTS:-5}

SAMPLING_OVERRIDES_PATH=${SAMPLING_OVERRIDES_PATH:-scripts/inference/plan_evolution/sampling_overrides.example.json}

TEMPERATURE=${TEMPERATURE:-0.7}
TOP_P=${TOP_P:-0.8}
TOP_K=${TOP_K:-20}
MIN_P=${MIN_P:-0.0}
PRESENCE_PENALTY=${PRESENCE_PENALTY:-1.5}
REPETITION_PENALTY=${REPETITION_PENALTY:-1.0}

NOISE_PRUNING_MAX_TOKENS=${NOISE_PRUNING_MAX_TOKENS:-2048}
SURFACE_RECTIFICATION_MAX_TOKENS=${SURFACE_RECTIFICATION_MAX_TOKENS:-8192}
PEDAGOGICAL_AUGMENTATION_MAX_TOKENS=${PEDAGOGICAL_AUGMENTATION_MAX_TOKENS:-8192}
NP_VERIFIER_MAX_TOKENS=${NP_VERIFIER_MAX_TOKENS:-2048}
SR_VERIFIER_MAX_TOKENS=${SR_VERIFIER_MAX_TOKENS:-4096}
PA_VERIFIER_MAX_TOKENS=${PA_VERIFIER_MAX_TOKENS:-4096}

MAX_RETRIES=${MAX_RETRIES:-19}
RETRY_BASE_DELAY=${RETRY_BASE_DELAY:-1.0}
REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-1800}

if [[ "$OVERWRITE" == "1" ]]; then OW_FLAG="--overwrite"; else OW_FLAG="--no-overwrite"; fi

SERVER_PIDS=()
cleanup() {
    case "$ROLE" in
        teacher) rm -f "$TEACHER_HOST_FILE" 2>/dev/null || true ;;
        tools)   touch "$DONE_MARKER"      2>/dev/null || true ;;
    esac
    if (( ${#SERVER_PIDS[@]} )); then
        echo "[run_distributed] tearing down ${#SERVER_PIDS[@]} vLLM server(s)"
        for pid in "${SERVER_PIDS[@]}"; do kill -TERM "-$pid" 2>/dev/null || true; done
        sleep 10
        for pid in "${SERVER_PIDS[@]}"; do kill -KILL "-$pid" 2>/dev/null || true; done
    fi
}
trap cleanup EXIT

_spawn_server() {
    local name="$1" gpus="$2" model="$3" served="$4" port="$5" tp="$6" mem="$7" vllm_port="$8" master_port="$9"
    echo "[run_distributed] spawn $name vLLM gpus=$gpus TP=$tp api=$port vllm=$vllm_port master=$master_port"
    CUDA_VISIBLE_DEVICES="$gpus" \
    VLLM_HOST_IP="127.0.0.1" \
    VLLM_PORT="$vllm_port" \
    MASTER_ADDR="127.0.0.1" \
    MASTER_PORT="$master_port" \
    MODEL_PATH="$model" \
    SERVED_MODEL_NAME="$served" \
    PORT="$port" \
    TP="$tp" \
    MEM_FRACTION="$mem" \
    HOST="0.0.0.0" \
        setsid bash scripts/inference/serve_unit.sh \
        > "$LOG_DIR/${name}.vllm.${HOST_TAG}.group${GROUP_IDX}.log" 2>&1 &
    SERVER_PIDS+=("$!")
}

_wait_health() {
    local url="$1" name="$2" timeout="${3:-$HEALTH_TIMEOUT_SEC}"
    local deadline=$(( $(date +%s) + timeout ))
    until curl -sf --max-time 5 "$url" >/dev/null 2>&1; do
        if (( $(date +%s) > deadline )); then
            echo "[run_distributed] $name failed to become healthy ($url)" >&2
            return 1
        fi
        sleep 5
    done
    echo "[run_distributed] $name healthy ($url)"
}

if [[ "$ROLE" == "teacher" ]]; then
    if [[ "$SERVE_LOCAL" != "1" ]]; then
        echo "[run_distributed] SERVE_LOCAL=0 + ROLE=teacher is a no-op; exiting"
        exit 0
    fi
    rm -f "$DONE_MARKER" "$TEACHER_HOST_FILE"

    _spawn_server teacher "$TEACHER_GPUS" "$TEACHER_MODEL_PATH" "$TEACHER_SERVED_NAME" \
        "$TEACHER_PORT" "$TEACHER_TP" "$TEACHER_MEM_FRACTION" \
        "$TEACHER_VLLM_PORT" "$TEACHER_MASTER_PORT"
    _wait_health "http://127.0.0.1:${TEACHER_PORT}/health" teacher || exit 1

    tmpf="${TEACHER_HOST_FILE}.tmp.$$"
    printf '%s\n%s\n%d\n' "$MY_IP" "$TEACHER_PORT" "$$" > "$tmpf"
    mv "$tmpf" "$TEACHER_HOST_FILE"
    echo "[run_distributed] published $TEACHER_HOST_FILE -> ${MY_IP}:${TEACHER_PORT}"

    echo "[run_distributed] waiting for $DONE_MARKER (drain timeout ${TEACHER_DRAIN_TIMEOUT_SEC}s)"
    drain_deadline=$(( $(date +%s) + TEACHER_DRAIN_TIMEOUT_SEC ))
    while [[ ! -f "$DONE_MARKER" ]]; do
        if (( $(date +%s) > drain_deadline )); then
            echo "[run_distributed] timed out waiting for tools.done; exiting" >&2
            exit 1
        fi
        if ! kill -0 "${SERVER_PIDS[0]}" 2>/dev/null; then
            echo "[run_distributed] teacher PID died unexpectedly; exiting" >&2
            exit 1
        fi
        sleep 15
    done
    echo "[run_distributed] tools.done seen — tearing down teacher"
    exit 0
fi

if [[ "$SERVE_LOCAL" == "1" ]]; then
    _spawn_server np "$NP_GPUS" "$NP_MODEL_PATH" "$NP_SERVED_NAME" \
        "$NP_PORT" "$NP_TP" "$NP_MEM_FRACTION" \
        "$NP_VLLM_PORT" "$NP_MASTER_PORT"
    _spawn_server sr_pa "$SR_PA_GPUS" "$SR_PA_MODEL_PATH" "$SR_PA_SERVED_NAME" \
        "$SR_PA_PORT" "$SR_PA_TP" "$SR_PA_MEM_FRACTION" \
        "$SR_PA_VLLM_PORT" "$SR_PA_MASTER_PORT"
    _wait_health "http://127.0.0.1:${NP_PORT}/health" np || exit 1
    _wait_health "http://127.0.0.1:${SR_PA_PORT}/health" sr_pa || exit 1
fi

if [[ "$TEACHER_URL" == "http://127.0.0.1:"* ]]; then
    echo "[run_distributed] discovering teacher via $TEACHER_HOST_FILE (timeout ${PEER_TEACHER_WAIT_SEC}s)"
    discover_deadline=$(( $(date +%s) + PEER_TEACHER_WAIT_SEC ))
    while [[ ! -f "$TEACHER_HOST_FILE" ]]; do
        if (( $(date +%s) > discover_deadline )); then
            echo "[run_distributed] timed out waiting for $TEACHER_HOST_FILE" >&2
            exit 1
        fi
        sleep 5
    done
    teacher_ip="$(sed -n '1p' "$TEACHER_HOST_FILE")"
    teacher_pport="$(sed -n '2p' "$TEACHER_HOST_FILE")"
    TEACHER_URL="http://${teacher_ip}:${teacher_pport}/v1"
    echo "[run_distributed] teacher discovered: $TEACHER_URL"
fi

_wait_health "${TEACHER_URL%/v1}/health" teacher || exit 1

python -m inference.plan_evolution.distributed_run \
    --input_dir  "$INPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --unit_id    "$UNIT_ID" \
    --np_url      "$NP_URL"      --np_model_name      "$NP_SERVED_NAME"      --np_api_key      "EMPTY" \
    --sr_pa_url   "$SR_PA_URL"   --sr_pa_model_name   "$SR_PA_SERVED_NAME"   --sr_pa_api_key   "EMPTY" \
    --teacher_url "$TEACHER_URL" --teacher_model_name "$TEACHER_SERVED_NAME" --teacher_api_key "$TEACHER_API_KEY" \
    --sampling_overrides_path "$SAMPLING_OVERRIDES_PATH" \
    --max_concurrent_requests "$MAX_CONCURRENT_REQUESTS" \
    $OW_FLAG \
    --max_refine_attempts "$MAX_REFINE_ATTEMPTS" \
    --temperature        "$TEMPERATURE" \
    --top_p              "$TOP_P" \
    --top_k              "$TOP_K" \
    --min_p              "$MIN_P" \
    --presence_penalty   "$PRESENCE_PENALTY" \
    --repetition_penalty "$REPETITION_PENALTY" \
    --no-enable_thinking \
    --noise_pruning_max_tokens            "$NOISE_PRUNING_MAX_TOKENS" \
    --surface_rectification_max_tokens    "$SURFACE_RECTIFICATION_MAX_TOKENS" \
    --pedagogical_augmentation_max_tokens "$PEDAGOGICAL_AUGMENTATION_MAX_TOKENS" \
    --np_verifier_max_tokens "$NP_VERIFIER_MAX_TOKENS" \
    --sr_verifier_max_tokens "$SR_VERIFIER_MAX_TOKENS" \
    --pa_verifier_max_tokens "$PA_VERIFIER_MAX_TOKENS" \
    --max_retries      "$MAX_RETRIES" \
    --retry_base_delay "$RETRY_BASE_DELAY" \
    --request_timeout  "$REQUEST_TIMEOUT"

echo "[run_distributed] worker exited (tools.done will be touched by trap)"
