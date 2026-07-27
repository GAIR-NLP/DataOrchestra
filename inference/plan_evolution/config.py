from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


ROLES: tuple[str, ...] = (
    "noise_pruning",
    "surface_rectification",
    "pedagogical_augmentation",
    "np_verifier",
    "sr_verifier",
    "pa_verifier",
)

TOOL_STAGE_ORDER: tuple[str, ...] = (
    "noise_pruning",
    "surface_rectification",
    "pedagogical_augmentation",
)

VERIFIED_STAGES: tuple[str, ...] = (
    "surface_rectification",
    "pedagogical_augmentation",
)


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
class PlanEvoConfig:
    input_path: str = ""
    output_path: str = ""

    role_config_path: str = ""
    sampling_overrides_path: str = ""

    teacher_url: str = ""
    teacher_model_name: str = ""
    teacher_api_key: str = "EMPTY"

    np_url: str = ""
    np_model_name: str = ""
    np_api_key: str = "EMPTY"

    sr_pa_url: str = ""
    sr_pa_model_name: str = ""
    sr_pa_api_key: str = "EMPTY"

    max_concurrent_requests: int = 64

    overwrite: bool = False

    max_refine_attempts: int = 5

    trivial_rewrite_similarity_threshold: float = 0.98

    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    repetition_penalty: float = 1.0
    enable_thinking: bool = False
    reasoning_effort: str = ""

    noise_pruning_max_tokens: int = 2048
    surface_rectification_max_tokens: int = 8192
    pedagogical_augmentation_max_tokens: int = 8192
    np_verifier_max_tokens: int = 2048
    sr_verifier_max_tokens: int = 4096
    pa_verifier_max_tokens: int = 4096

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
            "noise_pruning": SamplingConfig(
                max_tokens=self.noise_pruning_max_tokens, **shared),
            "surface_rectification": SamplingConfig(
                max_tokens=self.surface_rectification_max_tokens, **shared),
            "pedagogical_augmentation": SamplingConfig(
                max_tokens=self.pedagogical_augmentation_max_tokens, **shared),
            "np_verifier": SamplingConfig(
                max_tokens=self.np_verifier_max_tokens, **shared),
            "sr_verifier": SamplingConfig(
                max_tokens=self.sr_verifier_max_tokens, **shared),
            "pa_verifier": SamplingConfig(
                max_tokens=self.pa_verifier_max_tokens, **shared),
        }
