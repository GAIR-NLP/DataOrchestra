from __future__ import annotations

import argparse


def add_shared_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--server_url", type=str, required=True,
        help="Base URL of the local vLLM teacher server, e.g. http://127.0.0.1:8001/v1.",
    )
    p.add_argument("--api_key", type=str, default="EMPTY")
    p.add_argument(
        "--model_name", type=str, required=True,
        help="vLLM --served-model-name the local server is using.",
    )
    p.add_argument(
        "--max_concurrent_requests", type=int, default=256,
        help="Per-unit in-flight cap on the LLM endpoint. Sole rate limiter.",
    )

    p.add_argument("--chunk_size", type=int, default=1024)
    p.add_argument("--chunk_tokenizer", type=str, default="Qwen/Qwen3-8B")

    p.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction, default=False,
        help=(
            "Re-run both calls (drop + stage decision) even when records "
            "already exist."
        ),
    )

    p.add_argument(
        "--drop_threshold", type=int, default=2,
        help="Step-1 drop gate: scores < threshold trigger a drop decision.",
    )

    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--min_p", type=float, default=0.0)
    p.add_argument("--presence_penalty", type=float, default=1.5)
    p.add_argument("--repetition_penalty", type=float, default=1.0)

    p.add_argument(
        "--enable_thinking",
        action=argparse.BooleanOptionalAction, default=False,
    )
    p.add_argument(
        "--reasoning_effort", type=str, default="",
        choices=["", "low", "medium", "high"],
    )

    p.add_argument("--drop_max_tokens", type=int, default=512)
    p.add_argument("--decision_max_tokens", type=int, default=4096)

    p.add_argument("--max_retries", type=int, default=9)
    p.add_argument("--retry_base_delay", type=float, default=1.0)
    p.add_argument(
        "--request_timeout", type=float, default=1800.0,
        help=(
            "Per-request HTTP timeout (seconds) passed to both httpx and "
            "openai clients. Default 1800s covers up to ~8k-token outputs "
            "under heavy vLLM queue load. Lower values risk client-side "
            "timeouts triggering retry storms."
        ),
    )
