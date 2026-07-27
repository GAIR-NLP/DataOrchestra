#!/bin/bash
# One vLLM server == one "unit" on the GPU(s) bound by CUDA_VISIBLE_DEVICES.
# Launched once per unit by inference_v3 run_node.sh / run_*_node.sh (typically
# in the background). Foreground process; kill to terminate.
#
# Required env vars:
#   MODEL_PATH            absolute path to the checkpoint
#   SERVED_MODEL_NAME     vLLM --served-model-name
#   PORT                  local port this unit listens on
#   TP                    tensor-parallel size (== GPUs in CUDA_VISIBLE_DEVICES)
#   CUDA_VISIBLE_DEVICES  GPU subset (set by the per-node fan-out)
#
# Optional env vars:
#   MEM_FRACTION       --gpu-memory-utilization (default: 0.85)
#   MAX_MODEL_LEN      --max-model-len (default: vLLM default)
#   DTYPE              --dtype (default: bfloat16)
#   VLLM_EXTRA_ARGS    extra flags appended verbatim
#   HOST               --host (default: 0.0.0.0)

set -euo pipefail

: "${MODEL_PATH:?MODEL_PATH is required}"
: "${SERVED_MODEL_NAME:?SERVED_MODEL_NAME is required}"
: "${PORT:?PORT is required}"
: "${TP:?TP is required}"
: "${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES is required}"

HOST="${HOST:-0.0.0.0}"
DTYPE="${DTYPE:-bfloat16}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"

# Point openai_harmony / tiktoken-rs at a pre-downloaded o200k_base.tiktoken on
# shared FS. Without this, concurrent vLLM units race on the default cache and
# corrupt it, which manifests as HarmonyError on GPT-OSS startup. Harmless for
# non-OSS models — they never touch this path.
export TIKTOKEN_ENCODINGS_BASE="${TIKTOKEN_ENCODINGS_BASE:-/path/to/ckpts/openai_harmony}"

EXTRA=()
if [[ -n "${MAX_MODEL_LEN:-}" ]]; then
    EXTRA+=(--max-model-len "$MAX_MODEL_LEN")
fi
if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA+=( ${VLLM_EXTRA_ARGS} )
fi

echo "[serve_unit] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES TP=$TP PORT=$PORT model=$SERVED_MODEL_NAME path=$MODEL_PATH"

exec vllm serve "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --data-parallel-size 1 \
    --dtype "$DTYPE" \
    --gpu-memory-utilization "$MEM_FRACTION" \
    --trust-remote-code \
    "${EXTRA[@]}"
