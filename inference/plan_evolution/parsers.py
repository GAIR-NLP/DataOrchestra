from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from ..common import (
    Operation,
    REMOVE_LINES_RE,
    strip_line_numbers,
    strip_outer_code_fence,
    unwrap_doc,
)
from ..parsing import extract_json_object, split_analysis_result

logger = logging.getLogger(__name__)


# ── noise_pruning ──────────────────────────────────────────────────────


@dataclass
class NoisePruningResult:
    skip: bool
    operations: list[Operation] = field(default_factory=list)
    analysis: str = ""
    warnings: list[str] = field(default_factory=list)


def parse_noise_pruning_output(
    content: str, thinking_mode: bool = True,
) -> NoisePruningResult:
    analysis, result_body, warnings = split_analysis_result(
        content or "", thinking_mode=thinking_mode,
    )
    ops: list[Operation] = []
    for m in REMOVE_LINES_RE.finditer(result_body):
        ops.append(Operation(
            func="remove_lines",
            args={"line_start": int(m.group(1)), "line_end": int(m.group(2))},
        ))
    if not ops:
        return NoisePruningResult(
            skip=True, operations=[], analysis=analysis, warnings=[],
        )
    return NoisePruningResult(
        skip=False, operations=ops, analysis=analysis, warnings=warnings,
    )


# ── SR / PA rewrite output ─────────────────────────────────────────────


@dataclass
class RewriteResult:
    skip: bool
    new_chunk: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


def parse_rewrite_output(content: str, stage_name: str = "rewrite") -> RewriteResult:
    warnings: list[str] = []
    if content is None:
        warnings.append(f"{stage_name}: empty output, treating as skip")
        return RewriteResult(skip=True, warnings=warnings)

    body = strip_outer_code_fence(content)
    body = unwrap_doc(body)
    body = strip_line_numbers(body)
    body = body.strip("\n")

    if not body.strip():
        warnings.append(f"{stage_name}: empty output after stripping, treating as skip")
        return RewriteResult(skip=True, warnings=warnings)

    if "## Analysis" in body and "## Result" in body:
        _, result_body, split_warns = split_analysis_result(body)
        warnings.append(
            f"{stage_name}: response carried Analysis/Result headers; "
            "extracted the Result body as the new chunk"
        )
        warnings.extend(split_warns)
        body = strip_outer_code_fence(result_body)
        body = unwrap_doc(body)
        body = strip_line_numbers(body)
        body = body.strip("\n")
        if not body.strip():
            warnings.append(f"{stage_name}: Result body empty, treating as skip")
            return RewriteResult(skip=True, warnings=warnings)

    return RewriteResult(skip=False, new_chunk=body, warnings=warnings)


# ── NP verifier (binary verdict) ───────────────────────────────────────


@dataclass
class NPVerifierResult:
    verdict: str   # "keep" | "revert" | "parse_error"
    reasoning: str = ""
    raw_json: Optional[dict] = None
    warnings: list[str] = field(default_factory=list)


def parse_np_verifier_output(content: str) -> NPVerifierResult:
    warnings: list[str] = []
    obj = extract_json_object(content or "")
    if obj is None:
        warnings.append("np_verifier: response is not valid JSON")
        return NPVerifierResult(verdict="parse_error", warnings=warnings)
    raw_v = obj.get("verdict")
    if isinstance(raw_v, str):
        v = raw_v.strip().lower()
    else:
        v = None
    if v not in ("keep", "revert"):
        warnings.append(
            f"np_verifier: verdict is {raw_v!r}; expected 'keep' or 'revert'"
        )
        return NPVerifierResult(
            verdict="parse_error",
            reasoning=str(obj.get("reasoning") or ""),
            raw_json=obj,
            warnings=warnings,
        )
    reasoning = obj.get("reasoning")
    return NPVerifierResult(
        verdict=v,
        reasoning=str(reasoning) if reasoning is not None else "",
        raw_json=obj,
        warnings=warnings,
    )


# ── SR / PA verifier (3-rubric + instruction) ──────────────────────────


SR_PA_VERIFIER_DIMS: tuple[str, ...] = (
    "no_content_loss",
    "no_factual_error",
    "no_surface_noise",
)


@dataclass
class RewriteVerifierResult:
    dimensions: dict[str, dict] = field(default_factory=dict)
    passed: bool = False
    instruction: Optional[str] = None
    raw_json: Optional[dict] = None
    warnings: list[str] = field(default_factory=list)


def _coerce_score(raw, dim: str, warnings: list[str]) -> int:
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, (int, float)):
        return 1 if raw >= 1 else 0
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("1", "true", "pass", "passed", "yes", "ok"):
            return 1
        if s in ("0", "false", "fail", "failed", "no"):
            return 0
    warnings.append(f"{dim}.score has unexpected value {raw!r}; treated as 0")
    return 0


def parse_rewrite_verifier_output(
    content: str, stage_name: str = "rewrite_verifier",
) -> RewriteVerifierResult:
    warnings: list[str] = []
    obj = extract_json_object(content or "")
    if obj is None:
        warnings.append(f"{stage_name}: response is not valid JSON")
        return RewriteVerifierResult(passed=False, warnings=warnings)

    dimensions: dict[str, dict] = {}
    all_pass = True
    for dim in SR_PA_VERIFIER_DIMS:
        sub = obj.get(dim)
        if not isinstance(sub, dict):
            warnings.append(f"{stage_name}: missing or malformed dimension {dim!r}")
            dimensions[dim] = {"reasoning": "", "score": 0}
            all_pass = False
            continue
        score = _coerce_score(sub.get("score"), dim, warnings)
        reasoning = sub.get("reasoning")
        dimensions[dim] = {
            "reasoning": str(reasoning) if reasoning is not None else "",
            "score": score,
        }
        if score == 0:
            all_pass = False

    raw_instr = obj.get("instruction")
    instruction: Optional[str]
    if isinstance(raw_instr, str) and raw_instr.strip():
        instruction = raw_instr.strip()
    else:
        warnings.append(f"{stage_name}: missing or empty 'instruction' field")
        instruction = None

    extra = set(obj.keys()) - set(SR_PA_VERIFIER_DIMS) - {"instruction"}
    if extra:
        warnings.append(f"{stage_name}: unexpected keys {sorted(extra)}; ignored")

    return RewriteVerifierResult(
        dimensions=dimensions,
        passed=all_pass,
        instruction=instruction,
        raw_json=obj,
        warnings=warnings,
    )
