from __future__ import annotations

import argparse

from .config import PHASE_CHOICES, STAGE_CHOICES


def add_shared_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--role_config_path", type=str, default="",
        help=(
            "JSON file declaring per-role endpoints. Required keys: "
            "orchestrator / noise_pruning / surface_rectification / "
            "pedagogical_augmentation. Each value carries api_key + "
            "base_url + model_name (and optionally max_concurrent / "
            "max_retries / retry_base_delay / sampling). Mutually exclusive "
            "with the direct endpoint flags below. For per-role sampling "
            "tuning on top of direct flags, see --sampling_overrides_path "
            "(distributed entry point only)."
        ),
    )
    p.add_argument(
        "--orchestrator_url", type=str, default="",
        help="Orchestrator (trained student) vLLM endpoint.",
    )
    p.add_argument("--orchestrator_model_name", type=str, default="")
    p.add_argument("--orchestrator_api_key", type=str, default="EMPTY")
    p.add_argument(
        "--np_url", type=str, default="",
        help="NP (trained student) vLLM endpoint.",
    )
    p.add_argument("--np_model_name", type=str, default="")
    p.add_argument("--np_api_key", type=str, default="EMPTY")
    p.add_argument(
        "--sr_pa_url", type=str, default="",
        help=(
            "SR+PA vLLM endpoint (same model serves both surface_rectification "
            "and pedagogical_augmentation roles — different prompts only)."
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

    p.add_argument("--chunk_size", type=int, default=1024)
    p.add_argument("--chunk_tokenizer", type=str, default="Qwen/Qwen3-8B")

    p.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction, default=False,
        help=(
            "If set, re-run from scratch even when existing per-chunk records "
            "are present. Combine with --stage to scope the re-run."
        ),
    )
    p.add_argument(
        "--stage", type=str, default="all", choices=list(STAGE_CHOICES),
        help=(
            "Restrict --overwrite to a specific stage. 'all' (default) runs "
            "the full pipeline. Naming a stage re-runs it and every downstream "
            "stage whose input depends on the named one."
        ),
    )
    p.add_argument(
        "--phase", type=str, default="all", choices=list(PHASE_CHOICES),
        help=(
            "Which slice of the pipeline to run (orthogonal to --stage). "
            "Strict — each phase only runs the LLM servers it owns; missing "
            "prerequisites raise an error rather than lazy-running prior steps:\n"
            "  'all'          — full pipeline (orchestrator + NP + SR/PA)\n"
            "  'orchestrator' — only orchestrator; clean decisions stop at "
            "status=plan_only (NP/SR/PA skipped)\n"
            "  'np'           — only NP; requires plan in input "
            "(--phase=orchestrator output); stops at status=np_done\n"
            "  'sr_pa'        — SR+PA together (same model); requires plan + "
            "post_np in input; terminates at status=cleaned\n"
            "  'tools'        — NP + SR + PA in one shot (requires plan)"
        ),
    )

    p.add_argument(
        "--rewrite_max_expansion_ratio", type=float, default=5.0,
        help="Defensive char-ratio cap on SR / PA outputs vs their input.",
    )

    p.add_argument(
        "--ignore_orchestrator_instructions",
        action=argparse.BooleanOptionalAction, default=False,
        help=(
            "Ablation: keep the orchestrator's SR/PA enable flags but drop "
            "the free-form instructions (no [HINT] block injected into "
            "SR/PA prompts)."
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

    p.add_argument("--orchestrator_max_tokens", type=int, default=1024)
    p.add_argument("--noise_pruning_max_tokens", type=int, default=2048)
    p.add_argument("--surface_rectification_max_tokens", type=int, default=8192)
    p.add_argument("--pedagogical_augmentation_max_tokens", type=int, default=8192)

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
