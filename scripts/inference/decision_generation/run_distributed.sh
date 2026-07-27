#!/bin/bash
# Thin wrapper: edit the knobs here, then source run_node.sh. One-node default
# is GPT-OSS-120B with TP=1 fanned out to 8 units; flip TEACHER variants by
# editing MODEL_PATH / SERVED_MODEL_NAME.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

MODEL_PATH=/path/to/ckpts/Qwen3-235B-A22B-Instruct-2507
SERVED_MODEL_NAME=Qwen3-235B-A22B-Instruct-2507

INPUT_DIR=/path/to/data/input_chunks_jsonl
OUTPUT_DIR=/path/to/data/decision_generation_output

TP=8
BASE_PORT=8001
MEM_FRACTION=0.85

MAX_CONCURRENT_REQUESTS=512

OVERWRITE=0

DROP_THRESHOLD=2

CHUNK_SIZE=1024
CHUNK_TOKENIZER=/path/to/ckpts/Qwen3-4B
# TEMPERATURE=1.0
# TOP_P=1.0
# TOP_K=0

DROP_MAX_TOKENS=8192
DECISION_MAX_TOKENS=8192

MAX_RETRIES=19
REQUEST_TIMEOUT=1800
RETRY_BASE_DELAY=1.0

export OVERWRITE
export MODEL_PATH SERVED_MODEL_NAME INPUT_DIR OUTPUT_DIR
export TP BASE_PORT MEM_FRACTION MAX_CONCURRENT_REQUESTS
export DROP_THRESHOLD
export CHUNK_SIZE CHUNK_TOKENIZER
# export TEMPERATURE TOP_P TOP_K
export DROP_MAX_TOKENS DECISION_MAX_TOKENS
export MAX_RETRIES RETRY_BASE_DELAY REQUEST_TIMEOUT

source scripts/inference/decision_generation/run_node.sh
