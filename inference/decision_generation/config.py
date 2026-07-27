from __future__ import annotations

from dataclasses import dataclass


ROLE_NAMES: tuple[str, ...] = ("drop", "stage_decision")


@dataclass
class SamplingConfig:
    temperature: float = 1.0
    max_tokens: int = 2048
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None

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
class DecisionGenConfig:
    input_path: str = ""
    output_path: str = ""

    server_url: str = "http://127.0.0.1:8001/v1"
    api_key: str = "EMPTY"
    model_name: str = ""
    max_concurrent_requests: int = 256

    chunk_size: int = 1024
    chunk_tokenizer: str = "Qwen/Qwen3-8B"

    overwrite: bool = False

    drop_threshold: int = 2

    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    repetition_penalty: float = 1.0

    enable_thinking: bool = False
    reasoning_effort: str = ""

    drop_max_tokens: int = 512
    decision_max_tokens: int = 4096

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
            "drop": SamplingConfig(max_tokens=self.drop_max_tokens, **shared),
            "stage_decision": SamplingConfig(
                max_tokens=self.decision_max_tokens, **shared,
            ),
        }
