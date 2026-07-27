from __future__ import annotations

import argparse


def add_shared_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--role_config_path", type=str, default="",
        help=(
            "JSON file declaring per-role endpoints. Required keys: "
            "noise_pruning / surface_rectification / pedagogical_augmentation / "
            "np_verifier / sr_verifier / pa_verifier. Each value carries "
            "api_key + base_url + model_name (and optionally max_concurrent / "
            "max_retries / retry_base_delay / sampling). Mutually exclusive "
            "with the direct endpoint flags below."
        ),
    )
    p.add_argument(
        "--teacher_url", type=str, default="",
        help="Teacher vLLM endpoint (serves NP / SR / PA verifiers).",
    )
    p.add_argument("--teacher_model_name", type=str, default="")
    p.add_argument("--teacher_api_key", type=str, default="EMPTY")
    p.add_argument(
        "--np_url", type=str, default="",
        help="NP (noise pruning) small-model vLLM endpoint.",
    )
    p.add_argument("--np_model_name", type=str, default="")
    p.add_argument("--np_api_key", type=str, default="EMPTY")
    p.add_argument(
        "--sr_pa_url", type=str, default="",
        help=(
            "SR+PA vLLM endpoint (serves both "
            "surface_rectification and pedagogical_augmentation roles)."
        ),
    )
    p.add_argument("--sr_pa_model_name", type=str, default="")
    p.add_argument("--sr_pa_api_key", type=str, default="EMPTY")
    p.add_argument(
        "--max_concurrent_requests", type=int, default=64,
        help=(
            "Default per-endpoint in-flight cap; the role_config may override "
            "this per role with its own 'max_concurrent' field."
        ),
    )

    p.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction, default=False,
        help="Re-run from scratch even when an `evolution` record exists.",
    )

    p.add_argument(
        "--max_refine_attempts", type=int, default=5,
        help=(
            "Max (rewrite + verifier) attempts per SR / PA stage. The verifier "
            "emits a revised instruction between attempts; the loop stops on "
            "the first verifier pass."
        ),
    )

    p.add_argument(
        "--trivial_rewrite_similarity_threshold", type=float, default=0.98,
        help=(
            "Char-level Levenshtein similarity threshold for the trivial-"
            "rewrite gate in SR / PA. If similarity(input, rewrite_output) "
            ">= threshold, the stage is cancelled (no verifier run, "
            "passed=False, dropped from final plan). Set to >1.0 to disable."
        ),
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

    p.add_argument("--noise_pruning_max_tokens", type=int, default=2048)
    p.add_argument("--surface_rectification_max_tokens", type=int, default=8192)
    p.add_argument("--pedagogical_augmentation_max_tokens", type=int, default=8192)
    p.add_argument("--np_verifier_max_tokens", type=int, default=2048)
    p.add_argument("--sr_verifier_max_tokens", type=int, default=4096)
    p.add_argument("--pa_verifier_max_tokens", type=int, default=4096)

    p.add_argument("--max_retries", type=int, default=9)
    p.add_argument("--retry_base_delay", type=float, default=1.0)
    p.add_argument(
        "--request_timeout", type=float, default=1800.0,
        help=(
            "Per-request HTTP timeout (seconds) passed to httpx + openai "
            "clients. Default 1800s covers up to ~8k-token outputs under "
            "heavy vLLM queue load. Lower values risk client-side timeouts "
            "triggering retry storms. role_config may override per-role."
        ),
    )
