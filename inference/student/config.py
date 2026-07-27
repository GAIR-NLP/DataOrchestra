from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


ROLES: tuple[str, ...] = (
    "orchestrator",
    "noise_pruning",
    "surface_rectification",
    "pedagogical_augmentation",
)


TOOL_STAGE_ORDER: tuple[str, ...] = (
    "noise_pruning",
    "surface_rectification",
    "pedagogical_augmentation",
)


# Stages a `--stage` flag can target. "all" runs the whole pipeline; the
# named stages restrict re-runs (with --overwrite) to a specific call site.
STAGE_CHOICES: tuple[str, ...] = (
    "all",
    "orchestrator",
    "noise_pruning",
    "surface_rectification",
    "pedagogical_augmentation",
)


# What slice of the pipeline this invocation should run. Orthogonal to --stage.
#
#   "all"          — orchestrator + NP + SR/PA, all in one shot (default).
#   "orchestrator" — only orchestrator. clean decisions stop at status="plan_only";
#                    drop/untouch decisions still terminate normally.
#   "np"           — only NP step. Requires plans in input (chain from --phase=
#                    orchestrator). Stops at status="np_done".
#   "sr_pa"        — SR + PA (both run on the same model server, so they're
#                    a single phase). Requires post_np in input (chain from
#                    --phase=np). Terminates with status="cleaned".
#   "tools"        — NP + SR/PA in one go (kept for backward compat — same
#                    output as np → sr_pa run sequentially).
#
# Status terminal-set per phase (used by is_chunk_done):
#   orchestrator : plan_only | np_done | cleaned | dropped | untouched | error
#   np           : np_done | cleaned | dropped | untouched | error
#   sr_pa        : cleaned | dropped | untouched | error
#   tools        : cleaned | dropped | untouched | error
#   all          : cleaned | dropped | untouched | error
PHASE_CHOICES: tuple[str, ...] = ("all", "orchestrator", "np", "sr_pa", "tools")


@dataclass
class EndpointConfig:
    api_key: str = ""
    base_url: str = ""
    model_name: str = ""
    max_concurrent: int = 64
    max_retries: int = 3
    retry_base_delay: float = 1.0
    request_timeout: float = 1800.0


@dataclass
class SamplingConfig:
    temperature: float = 1.0
    max_tokens: int = 2048
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    presence_penalty: Optional[float] = None
    repetition_penalty: Optional[float] = None
    enable_thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None

    def extra_kwargs(self) -> dict:
        kw: dict = {}
        for name in (
            "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty",
        ):
            v = getattr(self, name)
            if v is not None:
                kw[name] = v
        ct: dict = {}
        if self.enable_thinking is not None:
            ct["enable_thinking"] = self.enable_thinking
        if self.reasoning_effort is not None:
            ct["reasoning_effort"] = self.reasoning_effort
        if ct:
            kw["chat_template_kwargs"] = ct
        return kw

    def is_thinking_mode(self) -> bool:
        return bool(self.enable_thinking) or bool(self.reasoning_effort)


@dataclass
class StudentConfig:
    input_path: str = ""
    output_path: str = ""

    # Endpoint wiring — pass EITHER --role_config_path OR the three direct
    # endpoint triples (orchestrator / np / sr_pa). Mixing them is an error.
    role_config_path: str = ""

    # Optional sampling-only override file (distributed entry-point ONLY —
    # runner.py does not expose this flag). See plan_evolution/config.py
    # for full semantics.
    sampling_overrides_path: str = ""

    orchestrator_url: str = ""
    orchestrator_model_name: str = ""
    orchestrator_api_key: str = "EMPTY"

    np_url: str = ""
    np_model_name: str = ""
    np_api_key: str = "EMPTY"

    sr_pa_url: str = ""
    sr_pa_model_name: str = ""
    sr_pa_api_key: str = "EMPTY"

    max_concurrent_requests: int = 64

    # Chunker — mirror decision_generation_v2 defaults so student receives
    # chunk sizes the orchestrator/NP were SFT-trained on.
    chunk_size: int = 1024
    chunk_tokenizer: str = "Qwen/Qwen3-8B"

    overwrite: bool = False
    # Stage-level resume: re-run a specific stage (and downstream stages,
    # since their inputs depend on the chosen stage's output).
    stage: str = "all"
    # Phase-level scope (see PHASE_CHOICES above).
    phase: str = "all"

    # Defensive char-ratio cap on SR / PA outputs vs input chunk.
    rewrite_max_expansion_ratio: float = 5.0

    # Ablation toggle: when True, the orchestrator's SR / PA free-form
    # instructions are dropped at inference time (no [HINT] block injected).
    # Stage enable/disable is still honored; only the instruction is voided.
    ignore_orchestrator_instructions: bool = False

    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    repetition_penalty: float = 1.0
    enable_thinking: bool = False
    reasoning_effort: str = ""

    # Orchestrator emits a small JSON object; budget tighter than the other
    # roles so it doesn't burn tokens generating commentary.
    orchestrator_max_tokens: int = 1024
    noise_pruning_max_tokens: int = 2048
    surface_rectification_max_tokens: int = 8192
    pedagogical_augmentation_max_tokens: int = 8192

    max_retries: int = 9
    retry_base_delay: float = 1.0
    request_timeout: float = 1800.0

    def get_samplings(self) -> dict[str, SamplingConfig]:
        shared = dict(
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            min_p=self.min_p,
            presence_penalty=self.presence_penalty,
            repetition_penalty=self.repetition_penalty,
            enable_thinking=self.enable_thinking,
            reasoning_effort=self.reasoning_effort or None,
        )
        return {
            "orchestrator": SamplingConfig(
                max_tokens=self.orchestrator_max_tokens, **shared,
            ),
            "noise_pruning": SamplingConfig(
                max_tokens=self.noise_pruning_max_tokens, **shared,
            ),
            "surface_rectification": SamplingConfig(
                max_tokens=self.surface_rectification_max_tokens, **shared,
            ),
            "pedagogical_augmentation": SamplingConfig(
                max_tokens=self.pedagogical_augmentation_max_tokens, **shared,
            ),
        }
