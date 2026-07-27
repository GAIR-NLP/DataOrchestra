"""Parsers for the three LLM call types in V3 student inference:

- orchestrator   : a single JSON object — `decision` + 3 stage sub-objects
                   `{enabled, instruction}`. Lenient: malformed output
                   collapses to a `fallback_untouched` plan so a partial
                   parse failure doesn't drop the chunk.
- noise_pruning  : one or more `remove_lines(N, M)` calls. Any output
                   without parseable `remove_lines` (literal `skip()`,
                   empty body, off-distribution prose) collapses to
                   `skip=True` with zero operations.
- surface_rectification / pedagogical_augmentation: a plain rewritten chunk.
"""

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


# ── Plan shape helpers (orchestrator output — flat schema) ────────────


def make_fallback_untouch_plan() -> dict:
    """The canonical "do nothing" plan, used when orchestrator output is
    unparseable. Flat shape: NP=false, SR/PA=null."""
    return {
        "decision": "untouch",
        "noise_pruning": False,
        "surface_rectification": None,
        "pedagogical_augmentation": None,
    }


def stage_enabled(plan: Optional[dict], name: str) -> bool:
    """For NP: bool truth. For SR/PA: enabled iff value is a non-empty
    string (instruction-form) OR a bool ``True`` (bool-only ablation form)."""
    if not isinstance(plan, dict):
        return False
    v = plan.get(name)
    if name == "noise_pruning":
        return bool(v) if isinstance(v, bool) else False
    if isinstance(v, bool):
        return v
    return isinstance(v, str)


def stage_instruction(plan: Optional[dict], name: str) -> Optional[str]:
    """For NP always None. For SR/PA: the non-empty instruction string,
    or None when the stage is gated by a bool (ablation form, no hint)."""
    if name == "noise_pruning":
        return None
    if not isinstance(plan, dict):
        return None
    v = plan.get(name)
    if isinstance(v, bool):
        return None
    return v if isinstance(v, str) and v.strip() else None


# ── Orchestrator parser ────────────────────────────────────────────────


@dataclass
class OrchestratorResult:
    plan: dict
    fallback: bool = False  # True iff we fell back to untouch (parse failed)
    warnings: list[str] = field(default_factory=list)


def _coerce_np(raw, warnings: list[str]) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    if isinstance(raw, dict):
        # legacy nested {enabled, instruction}
        return bool(raw.get("enabled"))
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        return False
    return False


def _coerce_sr_pa(raw, stage: str, warnings: list[str]):
    if raw is None or raw is False:
        return None
    if raw is True:
        return True
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.lower() in ("null", "none"):
            return None
        return s
    if isinstance(raw, dict):
        # legacy nested {enabled, instruction}
        if not bool(raw.get("enabled")):
            return None
        instr = raw.get("instruction")
        if isinstance(instr, str) and instr.strip():
            return instr.strip()
        return None
    return None


def parse_orchestrator_output(content: str) -> OrchestratorResult:
    """Parse the trained orchestrator student's response into a flat plan dict.

    Expected schema (matches plan_evolution evolver output):
        {
          "decision": "drop" | "untouch" | "clean",
          "noise_pruning": bool,
          "surface_rectification":    "<text>" | null,
          "pedagogical_augmentation": "<text>" | null
        }

    Lenient: any failure (no JSON, bad decision, schema mismatch) falls
    back to an ``untouch`` plan so the chunk passes through unmodified
    rather than getting dropped. Caller inspects ``fallback`` for counters.
    """
    warnings: list[str] = []
    if not content or not content.strip():
        warnings.append("orchestrator: empty response")
        return OrchestratorResult(
            plan=make_fallback_untouch_plan(), fallback=True, warnings=warnings,
        )

    body = strip_outer_code_fence(content)
    raw_plan = extract_json_object(body) if body else None
    if raw_plan is None:
        warnings.append(
            f"orchestrator: response is not valid JSON; first 120 chars: {content[:120]!r}"
        )
        return OrchestratorResult(
            plan=make_fallback_untouch_plan(), fallback=True, warnings=warnings,
        )

    decision_raw = raw_plan.get("decision")
    decision = (
        (decision_raw or "").strip().lower()
        if isinstance(decision_raw, str) else ""
    )
    if decision not in ("drop", "untouch", "clean"):
        warnings.append(
            f"orchestrator: decision={decision_raw!r} unrecognised; falling back to untouch"
        )
        return OrchestratorResult(
            plan=make_fallback_untouch_plan(), fallback=True, warnings=warnings,
        )

    np_val = _coerce_np(raw_plan.get("noise_pruning"), warnings)
    sr_val = _coerce_sr_pa(
        raw_plan.get("surface_rectification"), "surface_rectification", warnings,
    )
    pa_val = _coerce_sr_pa(
        raw_plan.get("pedagogical_augmentation"), "pedagogical_augmentation", warnings,
    )

    if decision in ("drop", "untouch"):
        np_val = False
        sr_val = None
        pa_val = None
    elif decision == "clean":
        if not (np_val or sr_val is not None or pa_val is not None):
            warnings.append(
                "orchestrator: decision=clean but all three stages are disabled; "
                "falling back to untouch"
            )
            return OrchestratorResult(
                plan=make_fallback_untouch_plan(), fallback=True, warnings=warnings,
            )

    plan = {
        "decision": decision,
        "noise_pruning": np_val,
        "surface_rectification": sr_val,
        "pedagogical_augmentation": pa_val,
    }
    return OrchestratorResult(plan=plan, fallback=False, warnings=warnings)


# ── Noise pruning parser ──────────────────────────────────────────────


@dataclass
class NoisePruningResult:
    skip: bool
    operations: list[Operation] = field(default_factory=list)
    analysis: str = ""
    warnings: list[str] = field(default_factory=list)


def parse_noise_pruning_output(
    content: str, thinking_mode: bool = True,
) -> NoisePruningResult:
    """Parse V3 NP output. Mirrors the unified semantics shipped with
    plan_evolution: the only signal is whether the body contains parseable
    `remove_lines(N, M)` ops; anything else collapses to `skip=True` with
    no operations."""
    analysis, result_body, _warnings = split_analysis_result(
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
        skip=False, operations=ops, analysis=analysis, warnings=[],
    )


# ── Rewrite (SR / PA) parser ──────────────────────────────────────────


@dataclass
class RewriteResult:
    skip: bool
    new_chunk: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


def parse_rewrite_output(content: str, stage_name: str = "rewrite") -> RewriteResult:
    """Parse an SR / PA rewrite stage response. The body IS the rewritten
    chunk (optionally inside a code fence). Empty output → skip."""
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

    # Defensive: a stale model emitting `## Analysis ... ## Result <chunk>`
    # would have its Analysis prose leak into the new chunk. Fall back to
    # v2-style split if both headers are present.
    if "## Analysis" in body and "## Result" in body:
        _analysis, result_body, split_warns = split_analysis_result(body)
        warnings.append(
            f"{stage_name}: response carried legacy Analysis/Result headers; "
            "extracted the Result body as the new chunk"
        )
        warnings.extend(split_warns)
        body = strip_outer_code_fence(result_body)
        body = unwrap_doc(body)
        body = strip_line_numbers(body)
        body = body.strip("\n")
        if not body.strip():
            warnings.append(f"{stage_name}: legacy Result body was empty, treating as skip")
            return RewriteResult(skip=True, warnings=warnings)

    return RewriteResult(skip=False, new_chunk=body, warnings=warnings)
