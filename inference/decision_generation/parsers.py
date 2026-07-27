from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from ..parsing import extract_json_object, split_analysis_result

logger = logging.getLogger(__name__)


# ── Drop gate (Step 1) ─────────────────────────────────────────────────


_DROP_SCORE_RE = re.compile(r"\b([0-5])\b")
_DROP_PARSE_ERROR_FALLBACK_SCORE = 5


@dataclass
class DropResult:
    decision: str          # "drop" | "keep" | "parse_error"
    score: int
    analysis: str = ""
    warnings: list[str] = field(default_factory=list)


def parse_drop_output(
    content: str, threshold: int = 2, thinking_mode: bool = False,
) -> DropResult:
    analysis, result_body, warnings = split_analysis_result(
        content or "", thinking_mode=thinking_mode,
    )

    if not result_body:
        warnings.append("drop: empty Result body, treating as parse_error")
        return DropResult(
            decision="parse_error",
            score=_DROP_PARSE_ERROR_FALLBACK_SCORE,
            analysis=analysis,
            warnings=warnings,
        )

    m = _DROP_SCORE_RE.search(result_body)
    if not m:
        warnings.append(
            f"drop: no valid score (0-5) found in Result body: {result_body[:80]!r}"
        )
        return DropResult(
            decision="parse_error",
            score=_DROP_PARSE_ERROR_FALLBACK_SCORE,
            analysis=analysis,
            warnings=warnings,
        )

    score = int(m.group(1))
    decision = "drop" if score < threshold else "keep"
    return DropResult(
        decision=decision, score=score, analysis=analysis, warnings=warnings
    )


# ── Stage-decision call (Step 2) ───────────────────────────────────────


_STAGE_KEYS = (
    "noise_pruning",
    "surface_rectification",
    "pedagogical_augmentation",
)


@dataclass
class DecisionResult:
    analysis: str
    decision: Optional[str]                  # "untouch" | "clean" | None
    noise_pruning: bool
    surface_rectification: bool
    pedagogical_augmentation: bool
    np_reasoning: str = ""
    sr_reasoning: str = ""
    pa_reasoning: str = ""
    warnings: list[str] = field(default_factory=list)


def _coerce_bool(v) -> tuple[Optional[bool], Optional[str]]:
    if isinstance(v, bool):
        return v, None
    if v is None:
        return False, None
    if isinstance(v, (int, float)):
        return bool(v), f"coerced numeric {v!r} to {bool(v)}"
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "y", "1"):
            return True, f"coerced string {v!r} to True"
        if s in ("false", "no", "n", "0", "null", "none", ""):
            return False, f"coerced string {v!r} to False"
    return None, f"unrecognised bool value {v!r}"


def _parse_subq(obj: dict, key: str, warnings: list[str]) -> tuple[bool, str]:
    sub = obj.get(key)
    if sub is None:
        warnings.append(f"{key}: missing; defaulting to False")
        return False, ""
    if isinstance(sub, dict):
        raw_value = sub.get("value")
        raw_reason = sub.get("reasoning")
    else:
        warnings.append(
            f"{key}: expected object with 'reasoning'+'value', got "
            f"{type(sub).__name__}; treating the bare value as 'value'"
        )
        raw_value = sub
        raw_reason = None

    coerced, note = _coerce_bool(raw_value)
    if note is not None:
        warnings.append(f"{key}.value: {note}")
    if coerced is None:
        warnings.append(f"{key}.value: unparseable, defaulting to False")
        coerced = False

    if isinstance(raw_reason, str):
        reason = raw_reason.strip()
    elif raw_reason is None:
        reason = ""
    else:
        warnings.append(
            f"{key}.reasoning: non-string type ({type(raw_reason).__name__}); coercing"
        )
        reason = str(raw_reason).strip()
    if not reason:
        warnings.append(f"{key}.reasoning is empty")

    return coerced, reason


def parse_decision_output(content: str) -> DecisionResult:
    warnings: list[str] = []
    obj = extract_json_object(content or "")
    if obj is None:
        warnings.append("response is not valid JSON")
        return DecisionResult(
            analysis=(content or "").strip(),
            decision=None,
            noise_pruning=False,
            surface_rectification=False,
            pedagogical_augmentation=False,
            warnings=warnings,
        )

    np_val, np_reason = _parse_subq(obj, "noise_pruning", warnings)
    sr_val, sr_reason = _parse_subq(obj, "surface_rectification", warnings)
    pa_val, pa_reason = _parse_subq(obj, "pedagogical_augmentation", warnings)

    extra = set(obj.keys()) - set(_STAGE_KEYS)
    if extra:
        warnings.append(f"unexpected JSON keys: {sorted(extra)}")

    decision = "clean" if (np_val or sr_val or pa_val) else "untouch"

    return DecisionResult(
        analysis="",
        decision=decision,
        noise_pruning=np_val,
        surface_rectification=sr_val,
        pedagogical_augmentation=pa_val,
        np_reasoning=np_reason,
        sr_reasoning=sr_reason,
        pa_reasoning=pa_reason,
        warnings=warnings,
    )
