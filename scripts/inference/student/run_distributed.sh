#!/bin/bash
# Top-level driver for distributed inference/student.
#
# Topology is decided by $PHASE:
#
#   PHASE=orchestrator | np | sr_pa   (single-model multi-unit mode)
#       Spawns ONLY the model server that phase needs. With TP=1 (default),
#       each GPU runs its own (server, worker) pair → max parallelism per
#       node. Across phases, each node's GPUs are fully owned by the active
#       model — no idle slots.
#
#   PHASE=chain   (orchestrator -> np -> sr_pa in ONE launch)
#       Single-model multi-unit per phase; runs all three phases back to
#       back, swapping the model only once a phase is GLOBALLY complete
#       (every input file carries a ``.done.<phase>`` marker). Re-launching
#       skips already-complete phases.
#
# Manual chained workflow (one PHASE per launch, the pre-chain way):
#   PHASE=orchestrator  INPUT=$RAW       OUTPUT=$O1            # writes plans
#   PHASE=np            INPUT=$O1        OUTPUT=$O1            # in-place OK
#   PHASE=sr_pa         INPUT=$O1        OUTPUT=$O1            # in-place OK
# Each phase writes its own ``<f>.done.<phase>`` marker; later phases only
# look at their own marker, so in-place INPUT=OUTPUT does NOT short-circuit.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

# ── PHASE selection (drives everything below) ──────────────────────────
PHASE="chain"
case "$PHASE" in
    orchestrator|np|sr_pa|chain) ;;
    *) echo "[student:dist] unknown PHASE=$PHASE (expected orchestrator|np|sr_pa|chain)" >&2; exit 2 ;;
esac

# ── checkpoints (only the active ones are used in single-model mode) ──
ORCH_MODEL_PATH="${ORCH_MODEL_PATH:-/path/to/ckpts/orchestrator_qwen3_1.7b_base}"
ORCH_SERVED_NAME="${ORCH_SERVED_NAME:-DataOrchestra-Orchestrator-V5-1.7B}"

NP_MODEL_PATH="${NP_MODEL_PATH:-/path/to/ckpts/noise_pruning_qwen3_0.6b_base}"
NP_SERVED_NAME="${NP_SERVED_NAME:-DataOrchestra-NP-0.6B}"

SR_PA_MODEL_PATH="${SR_PA_MODEL_PATH:-/path/to/ckpts/Qwen3-4B}"
SR_PA_SERVED_NAME="${SR_PA_SERVED_NAME:-DataOrchestra-SRPA-V5-4B}"

# ── data ───────────────────────────────────────────────────────────────
INPUT_DIR="/path/to/data/input_chunks_jsonl"
OUTPUT_DIR="/path/to/data/student_output"
LOG_DIR="${LOG_DIR:-$OUTPUT_DIR/_logs}"
mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

# ── per-unit shape (PHASE=orchestrator|np|sr_pa|chain) ────────────────
# Default: TP=1, all 8 GPUs available → 8 units / node.
GPU_LIST="${GPU_LIST:-0,1,2,3,4,5,6,7}"
TP="${TP:-1}"
BASE_PORT="${BASE_PORT:-9001}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"

HEALTH_TIMEOUT_SEC="${HEALTH_TIMEOUT_SEC:-1800}"

# ── PHASE=chain driver knobs ───────────────────────────────────────────
PHASE_RETRY_SEC="${PHASE_RETRY_SEC:-30}"
STALL_LIMIT="${STALL_LIMIT:-30}"
TEARDOWN_GRACE_SEC="${TEARDOWN_GRACE_SEC:-15}"
GPU_FREE_TIMEOUT_SEC="${GPU_FREE_TIMEOUT_SEC:-180}"
GPU_FREE_MIB="${GPU_FREE_MIB:-2000}"

# ── worker concurrency ─────────────────────────────────────────────────
MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-256}"

CHUNK_SIZE="${CHUNK_SIZE:-1024}"
CHUNK_TOKENIZER="${CHUNK_TOKENIZER:-/path/to/ckpts/Qwen3-8B}"

OVERWRITE="${OVERWRITE:-0}"
STAGE="${STAGE:-all}"
REWRITE_MAX_EXPANSION_RATIO="${REWRITE_MAX_EXPANSION_RATIO:-10.0}"

TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
MIN_P="${MIN_P:-0.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.5}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
ENABLE_THINKING="${ENABLE_THINKING:-0}"
REASONING_EFFORT="${REASONING_EFFORT:-}"

ORCHESTRATOR_MAX_TOKENS="${ORCHESTRATOR_MAX_TOKENS:-1024}"
NOISE_PRUNING_MAX_TOKENS="${NOISE_PRUNING_MAX_TOKENS:-1024}"
SURFACE_RECTIFICATION_MAX_TOKENS="${SURFACE_RECTIFICATION_MAX_TOKENS:-8192}"
PEDAGOGICAL_AUGMENTATION_MAX_TOKENS="${PEDAGOGICAL_AUGMENTATION_MAX_TOKENS:-8192}"

MAX_RETRIES="${MAX_RETRIES:-6}"
RETRY_BASE_DELAY="${RETRY_BASE_DELAY:-1.0}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-1800}"

# vLLM internal IPC + torch.distributed master port isolation (per server).
VLLM_PORT_BASE="${VLLM_PORT_BASE:-28000}"
VLLM_PORT_STRIDE="${VLLM_PORT_STRIDE:-100}"

# Optional per-role sampling JSON.
SAMPLING_OVERRIDES_PATH="${SAMPLING_OVERRIDES_PATH:-scripts/inference/student/sampling_overrides.example.json}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SERVE_UNIT_SCRIPT="$REPO_ROOT/scripts/inference/serve_unit.sh"

HOST_TAG="$(hostname)"
MY_IP="$(hostname -I | awk '{print $1}')"

echo "[student:dist] host=$HOST_TAG ip=$MY_IP phase=$PHASE"
echo "[student:dist] INPUT_DIR=$INPUT_DIR"
echo "[student:dist] OUTPUT_DIR=$OUTPUT_DIR"

THINKING_FLAG=$([ "$ENABLE_THINKING" = "1" ] && echo "--enable_thinking" || echo "--no-enable_thinking")
OVERWRITE_FLAG=$([ "$OVERWRITE" = "1" ] && echo "--overwrite" || echo "--no-overwrite")
SAMPLING_OVERRIDES_FLAG=()
if [[ -n "$SAMPLING_OVERRIDES_PATH" ]]; then
    SAMPLING_OVERRIDES_FLAG=(--sampling_overrides_path "$SAMPLING_OVERRIDES_PATH")
fi

declare -a SERVER_PIDS=()
declare -a UNIT_PORTS=()
cleanup() {
    echo "[student:dist] tearing down ${#SERVER_PIDS[@]} server(s): ${SERVER_PIDS[*]:-}"
    [[ ${#SERVER_PIDS[@]} -gt 0 ]] && kill -TERM "${SERVER_PIDS[@]}" 2>/dev/null || true
    sleep 2
    [[ ${#SERVER_PIDS[@]} -gt 0 ]] && kill -KILL "${SERVER_PIDS[@]}" 2>/dev/null || true
}
trap cleanup EXIT

#─────────────────────────────────────────────────────────────────────────
# BRANCH 0 — CHAIN MODE  (PHASE=chain): orchestrator -> np -> sr_pa, one launch
#─────────────────────────────────────────────────────────────────────────
count_files() {
    local n
    n=$(find "$1" -name "$2" -type f 2>/dev/null | wc -l) || true
    echo "${n:-0}"
}

spawn_phase_servers() {  # $1=phase $2=model_path $3=served_name
    local phase="$1" model_path="$2" served_name="$3"
    local mml extra
    case "$phase" in
        orchestrator) mml="${ORCH_MAX_MODEL_LEN:-${MAX_MODEL_LEN:-}}";  extra="${ORCH_VLLM_EXTRA_ARGS:-${VLLM_EXTRA_ARGS:-}}" ;;
        np)           mml="${NP_MAX_MODEL_LEN:-${MAX_MODEL_LEN:-}}";    extra="${NP_VLLM_EXTRA_ARGS:-${VLLM_EXTRA_ARGS:-}}" ;;
        sr_pa)        mml="${SR_PA_MAX_MODEL_LEN:-${MAX_MODEL_LEN:-}}"; extra="${SR_PA_VLLM_EXTRA_ARGS:-${VLLM_EXTRA_ARGS:-}}" ;;
    esac
    SERVER_PIDS=()
    UNIT_PORTS=()
    local u g_start UGPUS UPORT UVLLM_PORT UMASTER_PORT SERVER_LOG
    for ((u=0; u<UNITS_PER_NODE; u++)); do
        g_start=$(( u * TP ))
        UGPUS=$(IFS=','; echo "${ALL_GPUS[*]:$g_start:$TP}")
        UPORT=$(( BASE_PORT + u ))
        UVLLM_PORT=$(( VLLM_PORT_BASE + u * VLLM_PORT_STRIDE ))
        UMASTER_PORT=$(( UVLLM_PORT + VLLM_PORT_STRIDE / 2 ))
        UNIT_PORTS[u]=$UPORT
        SERVER_LOG="$LOG_DIR/${phase}.${HOST_TAG}.u${u}.port${UPORT}.log"
        echo "[chain] spawn $phase unit u=$u gpus=$UGPUS api=$UPORT vllm=$UVLLM_PORT"
        # setsid: own process group per vLLM so teardown can group-kill the
        # whole tree (TP worker subprocesses) before swapping the model.
        CUDA_VISIBLE_DEVICES="$UGPUS" \
        VLLM_HOST_IP="127.0.0.1" VLLM_PORT="$UVLLM_PORT" \
        MASTER_ADDR="127.0.0.1" MASTER_PORT="$UMASTER_PORT" \
        MODEL_PATH="$model_path" SERVED_MODEL_NAME="$served_name" \
        PORT="$UPORT" TP="$TP" MEM_FRACTION="$MEM_FRACTION" \
        MAX_MODEL_LEN="$mml" VLLM_EXTRA_ARGS="$extra" \
        HOST="0.0.0.0" \
            setsid bash "$SERVE_UNIT_SCRIPT" >"$SERVER_LOG" 2>&1 &
        SERVER_PIDS[u]=$!
    done
}

wait_phase_health() {  # $1=phase ; returns 1 on failure
    local phase="$1"
    echo "[chain] waiting for ${#SERVER_PIDS[@]} $phase server(s) (timeout=${HEALTH_TIMEOUT_SEC}s)"
    local deadline=$(( $(date +%s) + HEALTH_TIMEOUT_SEC ))
    local u PORT PID
    for ((u=0; u<UNITS_PER_NODE; u++)); do
        PORT=${UNIT_PORTS[u]}; PID=${SERVER_PIDS[u]}
        while true; do
            if curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
                echo "[chain] $phase u=$u (port $PORT) healthy"; break
            fi
            if (( $(date +%s) > deadline )); then
                echo "[chain] $phase u=$u failed health check" >&2; return 1
            fi
            if ! kill -0 "$PID" 2>/dev/null; then
                echo "[chain] $phase u=$u server PID $PID died" >&2; return 1
            fi
            sleep 5
        done
    done
    return 0
}

run_phase_workers() {  # $1=phase $2=input_dir $3=served_name
    local phase="$1" input_dir="$2" served_name="$3"
    local u PORT UNIT_TAG WORKER_LOG UNIT_URL
    local pids=()
    for ((u=0; u<UNITS_PER_NODE; u++)); do
        PORT=${UNIT_PORTS[u]}
        UNIT_TAG="${HOST_TAG}.${phase}.u${u}"
        WORKER_LOG="$LOG_DIR/worker.${UNIT_TAG//\//_}.log"
        UNIT_URL="http://${MY_IP}:${PORT}/v1"
        python -m inference.student.distributed_run \
            --input_dir   "$input_dir" \
            --output_dir  "$OUTPUT_DIR" \
            --unit_id     "$UNIT_TAG" \
            "${SAMPLING_OVERRIDES_FLAG[@]}" \
            --orchestrator_url "$UNIT_URL" --orchestrator_model_name "$served_name" \
            --np_url           "$UNIT_URL" --np_model_name           "$served_name" \
            --sr_pa_url        "$UNIT_URL" --sr_pa_model_name        "$served_name" \
            --max_concurrent_requests "$MAX_CONCURRENT_REQUESTS" \
            --chunk_size      "$CHUNK_SIZE" \
            --chunk_tokenizer "$CHUNK_TOKENIZER" \
            $OVERWRITE_FLAG \
            --stage "$STAGE" \
            --phase "$phase" \
            --rewrite_max_expansion_ratio "$REWRITE_MAX_EXPANSION_RATIO" \
            --temperature        "$TEMPERATURE" \
            --top_p              "$TOP_P" \
            --top_k              "$TOP_K" \
            --min_p              "$MIN_P" \
            --presence_penalty   "$PRESENCE_PENALTY" \
            --repetition_penalty "$REPETITION_PENALTY" \
            $THINKING_FLAG \
            --reasoning_effort   "$REASONING_EFFORT" \
            --orchestrator_max_tokens             "$ORCHESTRATOR_MAX_TOKENS" \
            --noise_pruning_max_tokens            "$NOISE_PRUNING_MAX_TOKENS" \
            --surface_rectification_max_tokens    "$SURFACE_RECTIFICATION_MAX_TOKENS" \
            --pedagogical_augmentation_max_tokens "$PEDAGOGICAL_AUGMENTATION_MAX_TOKENS" \
            --max_retries     "$MAX_RETRIES" \
            --retry_base_delay "$RETRY_BASE_DELAY" \
            --request_timeout "$REQUEST_TIMEOUT" \
            ${PYTHON_EXTRA_ARGS:-} \
            >>"$WORKER_LOG" 2>&1 &
        pids+=( "$!" )
    done
    local pid
    for pid in "${pids[@]}"; do
        wait "$pid" || true
    done
}

wait_gpus_free() {  # $1=label
    local label="$1"
    local deadline=$(( $(date +%s) + GPU_FREE_TIMEOUT_SEC ))
    local busy
    while true; do
        busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
               | awk -F', *' -v t="$GPU_FREE_MIB" -v list=",$GPU_LIST," \
                     'index(list, ","$1",") && $2+0 > t {printf "%s ", $1}') || true
        if [[ -z "${busy// }" ]]; then
            echo "[chain] GPUs free after $label teardown"; return 0
        fi
        if (( $(date +%s) > deadline )); then
            echo "[chain] WARNING: GPU(s) still >${GPU_FREE_MIB}MiB after ${GPU_FREE_TIMEOUT_SEC}s ($label): $busy" >&2
            return 0
        fi
        sleep 3
    done
}

teardown_phase() {  # $1=label
    local label="$1"
    if [[ ${#SERVER_PIDS[@]} -eq 0 ]]; then return 0; fi
    echo "[chain] tearing down ${#SERVER_PIDS[@]} $label server(s): ${SERVER_PIDS[*]}"
    local pid
    for pid in "${SERVER_PIDS[@]}"; do
        kill -TERM -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    done
    sleep "$TEARDOWN_GRACE_SEC"
    for pid in "${SERVER_PIDS[@]}"; do
        kill -KILL -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    done
    for pid in "${SERVER_PIDS[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
    SERVER_PIDS=()
    wait_gpus_free "$label"
}

chain_cleanup() {
    if [[ ${#SERVER_PIDS[@]} -gt 0 ]]; then
        echo "[chain] cleanup: killing ${#SERVER_PIDS[@]} server(s)"
        local pid
        for pid in "${SERVER_PIDS[@]}"; do
            kill -TERM -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
        done
        sleep 2
        for pid in "${SERVER_PIDS[@]}"; do
            kill -KILL -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
        done
    fi
}

if [[ "$PHASE" == "chain" ]]; then
    IFS=',' read -ra ALL_GPUS <<< "$GPU_LIST"
    NUM_GPUS=${#ALL_GPUS[@]}
    if (( NUM_GPUS % TP != 0 )); then
        echo "[chain] WARNING: GPU_LIST=$GPU_LIST ($NUM_GPUS GPUs) not divisible by TP=$TP" >&2
    fi
    UNITS_PER_NODE=$(( NUM_GPUS / TP ))
    (( UNITS_PER_NODE >= 1 )) || { echo "[chain] TP=$TP > NUM_GPUS=$NUM_GPUS" >&2; exit 2; }

    TOTAL=$(count_files "$INPUT_DIR" '*.jsonl')
    (( TOTAL > 0 )) || { echo "[chain] no .jsonl input under INPUT_DIR=$INPUT_DIR" >&2; exit 2; }
    echo "[chain] host=$HOST_TAG units=$UNITS_PER_NODE TP=$TP total_files=$TOTAL"

    trap chain_cleanup EXIT
    cd "$REPO_ROOT"

    for CHAIN_PHASE in orchestrator np sr_pa; do
        case "$CHAIN_PHASE" in
            orchestrator) CP_MODEL="$ORCH_MODEL_PATH";  CP_NAME="$ORCH_SERVED_NAME";  CP_INPUT="$INPUT_DIR"  ;;
            np)           CP_MODEL="$NP_MODEL_PATH";    CP_NAME="$NP_SERVED_NAME";    CP_INPUT="$OUTPUT_DIR" ;;
            sr_pa)        CP_MODEL="$SR_PA_MODEL_PATH"; CP_NAME="$SR_PA_SERVED_NAME"; CP_INPUT="$OUTPUT_DIR" ;;
        esac

        DONE_NOW=$(count_files "$OUTPUT_DIR" "*.done.${CHAIN_PHASE}")
        if (( DONE_NOW >= TOTAL )); then
            echo "[chain] phase=$CHAIN_PHASE already complete ($DONE_NOW/$TOTAL) — skipping"
            continue
        fi
        echo "[chain] ===== phase=$CHAIN_PHASE model=$CP_NAME input=$CP_INPUT ($DONE_NOW/$TOTAL done) ====="

        spawn_phase_servers "$CHAIN_PHASE" "$CP_MODEL" "$CP_NAME"
        if ! wait_phase_health "$CHAIN_PHASE"; then
            echo "[chain] phase=$CHAIN_PHASE: server health failed, aborting" >&2
            exit 1
        fi

        PREV_DONE=-1
        STALL=0
        while true; do
            run_phase_workers "$CHAIN_PHASE" "$CP_INPUT" "$CP_NAME"
            DONE_NOW=$(count_files "$OUTPUT_DIR" "*.done.${CHAIN_PHASE}")
            echo "[chain] phase=$CHAIN_PHASE progress: $DONE_NOW/$TOTAL"
            if (( DONE_NOW >= TOTAL )); then
                echo "[chain] phase=$CHAIN_PHASE globally complete"
                break
            fi
            # Advance only on GLOBAL completion, not local exhaustion: a
            # locked-but-unfinished file (peer node still feeding, or a
            # crashed worker's stale lock) must keep this node in-phase so
            # the lock can be GC'd and retried while the model is loaded.
            if (( DONE_NOW <= PREV_DONE )); then
                STALL=$(( STALL + 1 ))
                echo "[chain] phase=$CHAIN_PHASE: no global progress (stall $STALL/$STALL_LIMIT)"
                if (( STALL >= STALL_LIMIT )); then
                    echo "[chain] phase=$CHAIN_PHASE STALLED ($DONE_NOW/$TOTAL) — aborting" >&2
                    exit 1
                fi
            else
                STALL=0
            fi
            PREV_DONE=$DONE_NOW
            sleep "$PHASE_RETRY_SEC"
        done

        teardown_phase "$CHAIN_PHASE"
    done

    echo "[chain] all phases complete — orchestrator+np+sr_pa done for $TOTAL files"
    trap - EXIT
    exit 0
fi

#─────────────────────────────────────────────────────────────────────────
# BRANCH 1 — SINGLE-MODEL MULTI-UNIT MODE  (PHASE=orchestrator|np|sr_pa)
#─────────────────────────────────────────────────────────────────────────
case "$PHASE" in
    orchestrator) ACTIVE_MODEL_PATH="$ORCH_MODEL_PATH";   ACTIVE_SERVED_NAME="$ORCH_SERVED_NAME"   ;;
    np)           ACTIVE_MODEL_PATH="$NP_MODEL_PATH";     ACTIVE_SERVED_NAME="$NP_SERVED_NAME"     ;;
    sr_pa)        ACTIVE_MODEL_PATH="$SR_PA_MODEL_PATH";  ACTIVE_SERVED_NAME="$SR_PA_SERVED_NAME"  ;;
esac

IFS=',' read -ra ALL_GPUS <<< "$GPU_LIST"
NUM_GPUS=${#ALL_GPUS[@]}
if (( NUM_GPUS % TP != 0 )); then
    echo "[student:dist] WARNING: GPU_LIST=$GPU_LIST has $NUM_GPUS GPUs, not divisible by TP=$TP; will use first $(( (NUM_GPUS / TP) * TP ))" >&2
fi
UNITS_PER_NODE=$(( NUM_GPUS / TP ))
(( UNITS_PER_NODE >= 1 )) || { echo "[student:dist] TP=$TP > NUM_GPUS=$NUM_GPUS"; exit 2; }

echo "[student:dist] single-model mode: model=$ACTIVE_SERVED_NAME  TP=$TP  units=$UNITS_PER_NODE"

declare -a UNIT_PORTS=()
for ((u=0; u<UNITS_PER_NODE; u++)); do
    g_start=$(( u * TP ))
    UGPUS=$(IFS=','; echo "${ALL_GPUS[*]:$g_start:$TP}")
    UPORT=$(( BASE_PORT + u ))
    UVLLM_PORT=$(( VLLM_PORT_BASE + u * VLLM_PORT_STRIDE ))
    UMASTER_PORT=$(( UVLLM_PORT + VLLM_PORT_STRIDE / 2 ))
    UNIT_PORTS[u]=$UPORT
    SERVER_LOG="$LOG_DIR/${PHASE}.${HOST_TAG}.u${u}.port${UPORT}.log"
    echo "[student:dist] spawn unit u=$u gpus=$UGPUS api=$UPORT vllm=$UVLLM_PORT master=$UMASTER_PORT"
    CUDA_VISIBLE_DEVICES="$UGPUS" \
    VLLM_HOST_IP="127.0.0.1" \
    VLLM_PORT="$UVLLM_PORT" \
    MASTER_ADDR="127.0.0.1" \
    MASTER_PORT="$UMASTER_PORT" \
    MODEL_PATH="$ACTIVE_MODEL_PATH" \
    SERVED_MODEL_NAME="$ACTIVE_SERVED_NAME" \
    PORT="$UPORT" \
    TP="$TP" \
    MEM_FRACTION="$MEM_FRACTION" \
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-}" \
    VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}" \
    HOST="0.0.0.0" \
        bash "$SERVE_UNIT_SCRIPT" >"$SERVER_LOG" 2>&1 &
    SERVER_PIDS[u]=$!
done

echo "[student:dist] waiting for $UNITS_PER_NODE server(s) (timeout=${HEALTH_TIMEOUT_SEC}s)"
DEADLINE=$(( $(date +%s) + HEALTH_TIMEOUT_SEC ))
for ((u=0; u<UNITS_PER_NODE; u++)); do
    PORT=${UNIT_PORTS[u]}; PID=${SERVER_PIDS[u]}
    while true; do
        curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && { echo "[student:dist] unit u=$u (port $PORT) healthy"; break; }
        (( $(date +%s) > DEADLINE )) && { echo "[student:dist] unit u=$u failed health"; exit 1; }
        kill -0 "$PID" 2>/dev/null || { echo "[student:dist] unit u=$u PID $PID died"; exit 1; }
        sleep 5
    done
done

# Fork one worker per unit. All 3 role URLs point at the same local
# server (only the active role is actually called; unused clients are
# initialised but never hit the network).
cd "$REPO_ROOT"
declare -a WORKER_PIDS=()
for ((u=0; u<UNITS_PER_NODE; u++)); do
    PORT=${UNIT_PORTS[u]}
    UNIT_TAG="${HOST_TAG}.${PHASE}.u${u}"
    WORKER_LOG="$LOG_DIR/worker.${UNIT_TAG//\//_}.log"
    UNIT_URL="http://${MY_IP}:${PORT}/v1"
    echo "[student:dist] spawn worker u=$u tag=$UNIT_TAG"

    python -m inference.student.distributed_run \
        --input_dir   "$INPUT_DIR" \
        --output_dir  "$OUTPUT_DIR" \
        --unit_id     "$UNIT_TAG" \
        "${SAMPLING_OVERRIDES_FLAG[@]}" \
        --orchestrator_url "$UNIT_URL" --orchestrator_model_name "$ACTIVE_SERVED_NAME" \
        --np_url           "$UNIT_URL" --np_model_name           "$ACTIVE_SERVED_NAME" \
        --sr_pa_url        "$UNIT_URL" --sr_pa_model_name        "$ACTIVE_SERVED_NAME" \
        --max_concurrent_requests "$MAX_CONCURRENT_REQUESTS" \
        --chunk_size      "$CHUNK_SIZE" \
        --chunk_tokenizer "$CHUNK_TOKENIZER" \
        $OVERWRITE_FLAG \
        --stage "$STAGE" \
        --phase "$PHASE" \
        --rewrite_max_expansion_ratio "$REWRITE_MAX_EXPANSION_RATIO" \
        --temperature        "$TEMPERATURE" \
        --top_p              "$TOP_P" \
        --top_k              "$TOP_K" \
        --min_p              "$MIN_P" \
        --presence_penalty   "$PRESENCE_PENALTY" \
        --repetition_penalty "$REPETITION_PENALTY" \
        $THINKING_FLAG \
        --reasoning_effort   "$REASONING_EFFORT" \
        --orchestrator_max_tokens             "$ORCHESTRATOR_MAX_TOKENS" \
        --noise_pruning_max_tokens            "$NOISE_PRUNING_MAX_TOKENS" \
        --surface_rectification_max_tokens    "$SURFACE_RECTIFICATION_MAX_TOKENS" \
        --pedagogical_augmentation_max_tokens "$PEDAGOGICAL_AUGMENTATION_MAX_TOKENS" \
        --max_retries     "$MAX_RETRIES" \
        --retry_base_delay "$RETRY_BASE_DELAY" \
        --request_timeout "$REQUEST_TIMEOUT" \
        ${PYTHON_EXTRA_ARGS:-} \
        >"$WORKER_LOG" 2>&1 &
    WORKER_PIDS+=( "$!" )
done

echo "[student:dist] waiting for ${#WORKER_PIDS[@]} worker(s)"
EXIT_RC=0
for pid in "${WORKER_PIDS[@]}"; do
    wait "$pid" || EXIT_RC=1
done
echo "[student:dist] workers finished, rc=$EXIT_RC"
exit "$EXIT_RC"
