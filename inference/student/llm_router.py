from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

from ..common import LLMClient

from .config import EndpointConfig, ROLES, SamplingConfig, StudentConfig

logger = logging.getLogger(__name__)


_OVERRIDABLE_SAMPLING_FIELDS = frozenset({
    "temperature",
    "max_tokens",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
    "enable_thinking",
    "reasoning_effort",
})


class ClientRouter:
    def __init__(
        self,
        endpoints: dict[str, EndpointConfig],
        samplings: dict[str, SamplingConfig],
    ):
        self._clients: dict[str, LLMClient] = {}
        self._role_to_key: dict[str, str] = {}
        self._samplings: dict[str, SamplingConfig] = samplings

        for role, ep in endpoints.items():
            key = f"{ep.api_key}@{ep.base_url}#{ep.model_name}"
            if key in self._clients:
                existing = self._clients[key]
                if ep.max_concurrent > existing.max_concurrent:
                    self._clients[key] = LLMClient(
                        api_key=existing.api_key,
                        base_url=existing.base_url,
                        model_name=existing.model_name,
                        max_concurrent=ep.max_concurrent,
                        max_retries=existing.max_retries,
                        retry_base_delay=existing.retry_base_delay,
                        request_timeout=existing.request_timeout,
                    )
            else:
                self._clients[key] = LLMClient(
                    api_key=ep.api_key,
                    base_url=ep.base_url,
                    model_name=ep.model_name,
                    max_concurrent=ep.max_concurrent,
                    max_retries=ep.max_retries,
                    retry_base_delay=ep.retry_base_delay,
                    request_timeout=ep.request_timeout,
                )
            self._role_to_key[role] = key

        logger.info(
            "ClientRouter: %d unique endpoint(s) for %d role(s)",
            len(self._clients), len(self._role_to_key),
        )
        for role in self._role_to_key:
            c = self._clients[self._role_to_key[role]]
            logger.info(
                "  %-26s -> %s (model=%s, concurrency=%d)",
                role, c.base_url, c.model_name, c.max_concurrent,
            )

    def get(self, role: str) -> LLMClient:
        return self._clients[self._role_to_key[role]]

    def get_sampling(self, role: str) -> SamplingConfig:
        return self._samplings.get(role, SamplingConfig())

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        for client in self._clients.values():
            await client.close()


def _load_role_config(path: str) -> dict[str, dict]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"role_config not found: {path}")
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(
            f"role_config must be a JSON object keyed by role; got "
            f"{type(data).__name__}"
        )
    return data


def _sampling_overrides_from_raw(raw: dict) -> dict[str, dict]:
    """Extract per-role ``sampling`` overrides from a parsed role_config dict.
    Ignores all endpoint fields — callers that want endpoints must validate
    them separately. Roles outside the canonical ROLES set are logged and
    skipped (catches typos)."""
    overrides: dict[str, dict] = {}
    for role, entry in raw.items():
        if role not in ROLES:
            logger.warning(
                "role_config: ignoring unknown role %r "
                "(expected one of %s)", role, sorted(ROLES),
            )
            continue
        if not isinstance(entry, dict):
            continue
        s_block = entry.get("sampling")
        if s_block is None:
            continue
        if not isinstance(s_block, dict):
            raise ValueError(
                f"role_config[{role!r}]['sampling'] must be a JSON object; "
                f"got {type(s_block).__name__}"
            )
        unknown = set(s_block) - _OVERRIDABLE_SAMPLING_FIELDS
        if unknown:
            raise ValueError(
                f"role_config[{role!r}]['sampling'] has unknown field(s) "
                f"{sorted(unknown)}; allowed: {sorted(_OVERRIDABLE_SAMPLING_FIELDS)}"
            )
        cleaned: dict = {}
        for k, v in s_block.items():
            if k == "reasoning_effort" and (v == "" or v is None):
                continue
            if k == "enable_thinking" and v is None:
                continue
            cleaned[k] = v
        if cleaned:
            overrides[role] = cleaned
    return overrides


def _endpoints_from_role_config(
    config: StudentConfig,
) -> tuple[dict[str, EndpointConfig], dict[str, dict]]:
    """Returns (endpoints, sampling_overrides). Used when --role_config_path
    is the *sole* source of endpoint wiring (i.e. no direct CLI flags)."""
    raw = _load_role_config(config.role_config_path)
    missing = [r for r in ROLES if r not in raw]
    if missing:
        raise ValueError(
            f"role_config is missing required role(s): {missing}. "
            f"Required: {list(ROLES)}"
        )

    endpoints: dict[str, EndpointConfig] = {}
    for role in ROLES:
        entry = raw[role] or {}
        for required in ("api_key", "base_url", "model_name"):
            if not entry.get(required):
                raise ValueError(
                    f"role_config[{role!r}] is missing '{required}'"
                )
        endpoints[role] = EndpointConfig(
            api_key=entry["api_key"],
            base_url=entry["base_url"],
            model_name=entry["model_name"],
            max_concurrent=int(entry.get("max_concurrent", config.max_concurrent_requests)),
            max_retries=int(entry.get("max_retries", config.max_retries)),
            retry_base_delay=float(entry.get("retry_base_delay", config.retry_base_delay)),
            request_timeout=float(entry.get("request_timeout", config.request_timeout)),
        )

    sampling_overrides = _sampling_overrides_from_raw(raw)
    return endpoints, sampling_overrides


def _endpoints_from_direct_flags(
    config: StudentConfig,
) -> dict[str, EndpointConfig]:
    """Canonical single-node topology for student inference:
       orchestrator (trained 1.7B student) -> orchestrator role
       np           (trained NP student)   -> noise_pruning role
       sr_pa        (Qwen3-4B)    -> surface_rectification + pedagogical_augmentation
    """
    triples = {
        "orchestrator": (config.orchestrator_url, config.orchestrator_model_name, config.orchestrator_api_key),
        "np":           (config.np_url,           config.np_model_name,           config.np_api_key),
        "sr_pa":        (config.sr_pa_url,        config.sr_pa_model_name,        config.sr_pa_api_key),
    }
    for label, (url, model, _key) in triples.items():
        if not url or not model:
            raise ValueError(
                f"--{label}_url and --{label}_model_name are required when "
                "--role_config_path is not set"
            )

    def _ep(label: str) -> EndpointConfig:
        url, model, key = triples[label]
        return EndpointConfig(
            api_key=key or "EMPTY",
            base_url=url,
            model_name=model,
            max_concurrent=config.max_concurrent_requests,
            max_retries=config.max_retries,
            retry_base_delay=config.retry_base_delay,
            request_timeout=config.request_timeout,
        )

    orchestrator = _ep("orchestrator")
    np = _ep("np")
    sr_pa = _ep("sr_pa")

    return {
        "orchestrator":             orchestrator,
        "noise_pruning":            np,
        "surface_rectification":    sr_pa,
        "pedagogical_augmentation": sr_pa,
    }


def build_router(config: StudentConfig) -> ClientRouter:
    """See plan_evolution/llm_router.build_router for the full contract.

    Two mutually-exclusive endpoint modes (--role_config_path vs direct
    flags). The distributed entry point additionally exposes
    --sampling_overrides_path, which layers per-role sampling overrides
    on top of the direct-flag mode."""
    has_role_config = bool(config.role_config_path)
    has_direct = any((
        config.orchestrator_url, config.np_url, config.sr_pa_url,
    ))
    has_sampling_only = bool(config.sampling_overrides_path)

    if has_role_config and has_direct:
        raise ValueError(
            "specify EITHER --role_config_path OR the direct endpoint flags "
            "(--orchestrator_url / --np_url / --sr_pa_url with their "
            "_model_name siblings), not both"
        )
    if not has_role_config and not has_direct:
        raise ValueError(
            "endpoint wiring is required: pass --role_config_path or the "
            "three direct endpoint triples"
        )
    if has_sampling_only and has_role_config:
        raise ValueError(
            "--sampling_overrides_path is meant to layer on top of the "
            "direct endpoint flags; it cannot be combined with "
            "--role_config_path"
        )

    if has_role_config:
        endpoints, sampling_overrides = _endpoints_from_role_config(config)
    else:
        endpoints = _endpoints_from_direct_flags(config)
        if has_sampling_only:
            raw = _load_role_config(config.sampling_overrides_path)
            sampling_overrides = _sampling_overrides_from_raw(raw)
            logger.info(
                "endpoints wired from CLI flags; sampling overrides loaded "
                "from %s", config.sampling_overrides_path,
            )
        else:
            sampling_overrides = {}

    samplings = config.get_samplings()
    for role, override in sampling_overrides.items():
        if role not in samplings:
            continue
        base = samplings[role]
        samplings[role] = dataclasses.replace(base, **override)
        diff = {k: getattr(samplings[role], k) for k in override}
        logger.info(
            "  sampling override for %-26s -> %s",
            role, ", ".join(f"{k}={v!r}" for k, v in diff.items()),
        )

    return ClientRouter(endpoints, samplings)
