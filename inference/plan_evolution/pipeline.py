from __future__ import annotations

import logging
from typing import Optional

from ..common import (
    add_line_numbers,
    apply_noise_pruning_ops,
    strip_line_numbers,
    wrap_doc,
)

try:
    from rapidfuzz.distance import Levenshtein as _Levenshtein

    def _rewrite_similarity(a: str, b: str) -> float:
        a = a or ""
        b = b or ""
        max_len = max(len(a), len(b), 1)
        return 1.0 - _Levenshtein.distance(a, b) / max_len
except ImportError:
    import difflib

    def _rewrite_similarity(a: str, b: str) -> float:
        a = a or ""
        b = b or ""
        if not a and not b:
            return 1.0
        return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()

from .config import PlanEvoConfig
from .llm_router import ClientRouter
from .parsers import (
    parse_noise_pruning_output,
    parse_np_verifier_output,
    parse_rewrite_output,
    parse_rewrite_verifier_output,
)
from .prompts import np_verifier as np_verifier_prompts
from .prompts import noise_pruning as np_prompts
from .prompts import pedagogical_augmentation as pa_prompts
from .prompts import rewrite_verifier as rewrite_verifier_prompts
from .prompts import surface_rectification as sr_prompts

logger = logging.getLogger(__name__)


_TERMINAL_STATUSES = (
    "completed", "skipped_drop", "skipped_untouch", "error", "ineligible",
)


def is_chunk_evolution_done(chunk: dict) -> bool:
    evo = chunk.get("evolution")
    if not isinstance(evo, dict):
        return False
    return evo.get("status") in _TERMINAL_STATUSES


def _seed_plan_from_chunk(chunk: dict) -> Optional[dict]:
    decision = chunk.get("decision")
    if decision not in ("drop", "untouch", "clean"):
        return None
    if decision != "clean":
        return {
            "decision": decision,
            "noise_pruning": False,
            "surface_rectification": False,
            "pedagogical_augmentation": False,
        }
    return {
        "decision": "clean",
        "noise_pruning": bool(chunk.get("noise_pruning")),
        "surface_rectification": bool(chunk.get("surface_rectification")),
        "pedagogical_augmentation": bool(chunk.get("pedagogical_augmentation")),
    }


def _new_evolution_record(seed_plan: Optional[dict]) -> dict:
    return {
        "status": "pending",
        "seed_plan": seed_plan,
        "noise_pruning": None,
        "surface_rectification": None,
        "pedagogical_augmentation": None,
        "cleaned_chunk": None,
        "final_plan": None,
        "error": None,
    }


# ── NP stage (run NP small model, then optionally NP verifier) ─────────


def _align_after_for_verifier(
    numbered_before: str, applied_ops: list[dict],
) -> str:
    lines = numbered_before.split("\n")
    n = len(lines)
    removed = [False] * n
    for op in applied_ops:
        if op.get("func") != "remove_lines":
            continue
        a = op.get("args") or {}
        ls = int(a.get("line_start", 0))
        le = int(a.get("line_end", ls))
        ls = max(0, min(ls, n - 1))
        le = max(ls, min(le, n - 1))
        for i in range(ls, le + 1):
            removed[i] = True
    out: list[str] = []
    for i, line in enumerate(lines):
        if removed[i]:
            out.append(f"[{i:03d}] <removed>")
        else:
            out.append(line)
    return "\n".join(out)


async def _run_np(
    evo: dict, input_chunk: str, router: ClientRouter, config: PlanEvoConfig,
) -> str:
    existing = evo.get("noise_pruning")
    if isinstance(existing, dict) and existing.get("output_chunk") is not None \
            and existing.get("verdict") is not None:
        verdict = existing.get("verdict")
        if verdict == "reverted":
            return existing["input_chunk"]
        return existing["output_chunk"]

    numbered_before = add_line_numbers(input_chunk)
    sampling = router.get_sampling("noise_pruning")
    messages = np_prompts.build_messages(
        wrap_doc(numbered_before), thinking_mode=sampling.is_thinking_mode(),
    )
    np_response = await router.get("noise_pruning").chat(
        messages,
        temperature=sampling.temperature,
        max_tokens=sampling.max_tokens,
        **sampling.extra_kwargs(),
    )

    parsed = parse_noise_pruning_output(np_response.content or "", thinking_mode=True)
    warnings = list(parsed.warnings)
    pruned_chunk = input_chunk
    applied_ops: list[dict] = []
    if not parsed.skip and parsed.operations:
        apply_result = apply_noise_pruning_ops(numbered_before, parsed.operations)
        warnings.extend(apply_result.warnings)
        pruned_chunk = strip_line_numbers(apply_result.text)
        applied_ops = apply_result.operations

    rec: dict = {
        "input_chunk": input_chunk,
        "raw_response": np_response.content,
        "thinking": np_response.thinking_content,
        "parsed": {"skip": parsed.skip, "operations": applied_ops},
        "output_chunk": pruned_chunk,
        "warnings": warnings,
        "tokens": {"input": np_response.input_tokens, "output": np_response.output_tokens},
        "verifier": None,
        "verdict": None,
    }
    evo["noise_pruning"] = rec

    if parsed.skip or not applied_ops:
        rec["verdict"] = "no_op"
        return input_chunk

    numbered_after_aligned = _align_after_for_verifier(numbered_before, applied_ops)
    v_sampling = router.get_sampling("np_verifier")
    v_messages = np_verifier_prompts.build_messages(
        wrap_doc(numbered_before), wrap_doc(numbered_after_aligned),
        thinking_mode=v_sampling.is_thinking_mode(),
    )
    v_response = await router.get("np_verifier").chat(
        v_messages,
        temperature=v_sampling.temperature,
        max_tokens=v_sampling.max_tokens,
        **v_sampling.extra_kwargs(),
    )
    v_parsed = parse_np_verifier_output(v_response.content or "")
    rec["verifier"] = {
        "raw_response": v_response.content,
        "thinking": v_response.thinking_content,
        "parsed": {
            "verdict": v_parsed.verdict,
            "reasoning": v_parsed.reasoning,
        },
        "warnings": v_parsed.warnings,
        "tokens": {"input": v_response.input_tokens, "output": v_response.output_tokens},
    }

    if v_parsed.verdict == "revert":
        rec["verdict"] = "reverted"
        return input_chunk
    rec["verdict"] = "kept"
    return pruned_chunk


# ── SR / PA single rewrite ─────────────────────────────────────────────


async def _run_rewrite(
    stage: str, build_messages_fn, input_chunk: str,
    instruction: Optional[str],
    router: ClientRouter, config: PlanEvoConfig,
) -> dict:
    sampling = router.get_sampling(stage)
    messages = build_messages_fn(
        wrap_doc(input_chunk), instruction,
        thinking_mode=sampling.is_thinking_mode(),
    )
    response = await router.get(stage).chat(
        messages,
        temperature=sampling.temperature,
        max_tokens=sampling.max_tokens,
        **sampling.extra_kwargs(),
    )
    parsed = parse_rewrite_output(response.content or "", stage_name=stage)
    output_chunk = input_chunk if parsed.skip else (parsed.new_chunk or input_chunk)
    return {
        "raw_response": response.content,
        "thinking": response.thinking_content,
        "parsed": {"skip": parsed.skip},
        "output_chunk": output_chunk,
        "warnings": parsed.warnings,
        "tokens": {"input": response.input_tokens, "output": response.output_tokens},
    }


# ── SR / PA verifier (rubric + instruction in one call) ────────────────


async def _run_rewrite_verifier(
    verifier_role: str,
    before: str, after: str,
    router: ClientRouter, config: PlanEvoConfig,
) -> dict:
    sampling = router.get_sampling(verifier_role)
    messages = rewrite_verifier_prompts.build_messages(
        wrap_doc(before), wrap_doc(after),
        thinking_mode=sampling.is_thinking_mode(),
    )
    response = await router.get(verifier_role).chat(
        messages,
        temperature=sampling.temperature,
        max_tokens=sampling.max_tokens,
        **sampling.extra_kwargs(),
    )
    parsed = parse_rewrite_verifier_output(
        response.content or "", stage_name=verifier_role,
    )
    return {
        "raw_response": response.content,
        "thinking": response.thinking_content,
        "passed": parsed.passed,
        "dimensions": parsed.dimensions,
        "instruction": parsed.instruction,
        "raw_json": parsed.raw_json,
        "warnings": parsed.warnings,
        "tokens": {"input": response.input_tokens, "output": response.output_tokens},
    }


# ── SR / PA verified-rewrite loop ──────────────────────────────────────


_STAGE_BUILDERS = {
    "surface_rectification":    (sr_prompts.build_messages, "sr_verifier"),
    "pedagogical_augmentation": (pa_prompts.build_messages, "pa_verifier"),
}


async def _run_verified_stage(
    evo: dict, stage: str, input_chunk: str,
    router: ClientRouter, config: PlanEvoConfig,
) -> str:
    existing = evo.get(stage)
    if isinstance(existing, dict) and existing.get("final_output") is not None:
        return existing["final_output"]

    if not input_chunk.strip():
        evo[stage] = {
            "skipped_empty_input": True,
            "input_chunk": input_chunk,
            "attempts": [],
            "final_output": "",
            "final_instruction": None,
            "passed": False,
        }
        return ""

    build_rewrite, verifier_role = _STAGE_BUILDERS[stage]

    attempts: list[dict] = []
    cur_instruction: Optional[str] = None
    last_rewrite_output = input_chunk
    final_instruction: Optional[str] = None
    passed = False
    cancelled_trivial = False
    trivial_similarity: Optional[float] = None
    trivial_threshold = config.trivial_rewrite_similarity_threshold

    for attempt_idx in range(config.max_refine_attempts):
        rewrite_rec = await _run_rewrite(
            stage, build_rewrite, input_chunk, cur_instruction, router, config,
        )
        out = rewrite_rec["output_chunk"]

        sim = _rewrite_similarity(input_chunk, out)
        rewrite_rec["similarity_to_input"] = sim
        if sim >= trivial_threshold:
            attempts.append({
                "attempt_idx": attempt_idx,
                "instruction_in": cur_instruction,
                "rewrite": rewrite_rec,
                "verifier": None,
                "cancelled_trivial": True,
                "similarity_to_input": sim,
            })
            last_rewrite_output = out
            cancelled_trivial = True
            trivial_similarity = sim
            break

        verifier_rec = await _run_rewrite_verifier(
            verifier_role, input_chunk, out, router, config,
        )
        attempt = {
            "attempt_idx": attempt_idx,
            "instruction_in": cur_instruction,
            "rewrite": rewrite_rec,
            "verifier": verifier_rec,
            "cancelled_trivial": False,
            "similarity_to_input": sim,
        }
        attempts.append(attempt)
        last_rewrite_output = out
        final_instruction = verifier_rec.get("instruction") or final_instruction

        if verifier_rec["passed"]:
            passed = True
            break

        next_instruction = verifier_rec.get("instruction")
        if next_instruction:
            cur_instruction = next_instruction

    # If all attempts failed OR rewrite was trivial, drop this stage:
    # revert to input (downstream stages run on pre-stage text, plan loses
    # this stage via passed=False in _final_plan_from_evo).
    propagated = last_rewrite_output if passed else input_chunk

    evo[stage] = {
        "skipped_empty_input": False,
        "input_chunk": input_chunk,
        "attempts": attempts,
        "final_output": propagated,
        "last_rewrite_output": last_rewrite_output,
        "final_instruction": final_instruction,
        "passed": passed,
        "cancelled_trivial": cancelled_trivial,
        "trivial_similarity": trivial_similarity,
        "trivial_threshold": trivial_threshold,
    }
    return propagated


# ── final plan extraction ──────────────────────────────────────────────


def _final_plan_from_evo(evo: dict) -> dict:
    seed = evo.get("seed_plan") or {}
    decision = seed.get("decision")
    plan: dict = {
        "decision": decision,
        "noise_pruning": False,
        "surface_rectification": False,
        "pedagogical_augmentation": False,
    }
    if decision != "clean":
        return plan

    cleaned = evo.get("cleaned_chunk")
    if isinstance(cleaned, str) and not cleaned.strip():
        plan["decision"] = "drop"
        return plan

    np_rec = evo.get("noise_pruning")
    if isinstance(np_rec, dict):
        plan["noise_pruning"] = np_rec.get("verdict") == "kept"

    for stage in ("surface_rectification", "pedagogical_augmentation"):
        rec = evo.get(stage)
        if not (isinstance(rec, dict) and not rec.get("skipped_empty_input")):
            continue
        if not rec.get("passed"):
            plan[stage] = False
            continue
        instr = rec.get("final_instruction")
        if isinstance(instr, str) and instr.strip():
            plan[stage] = instr.strip()
        else:
            plan[stage] = False

    if not (plan["noise_pruning"]
            or plan["surface_rectification"]
            or plan["pedagogical_augmentation"]):
        plan["decision"] = "untouch"
    return plan


# ── Top-level chunk advance ────────────────────────────────────────────


async def advance_chunk(
    chunk: dict, router: ClientRouter, config: PlanEvoConfig,
) -> None:
    if config.overwrite:
        chunk.pop("evolution", None)

    evo = chunk.get("evolution")
    if not isinstance(evo, dict):
        evo = _new_evolution_record(_seed_plan_from_chunk(chunk))
        chunk["evolution"] = evo

    if is_chunk_evolution_done(chunk):
        return

    seed_plan = evo.get("seed_plan")
    if seed_plan is None:
        evo["status"] = "ineligible"
        evo["error"] = "no usable seed plan from decision_generation (chunk.decision missing/invalid)"
        return

    decision = seed_plan["decision"]
    if decision == "drop":
        evo["status"] = "skipped_drop"
        evo["cleaned_chunk"] = ""
        evo["final_plan"] = _final_plan_from_evo(evo)
        return
    if decision == "untouch":
        evo["status"] = "skipped_untouch"
        evo["cleaned_chunk"] = (chunk.get("raw_chunk") or "").strip()
        evo["final_plan"] = _final_plan_from_evo(evo)
        return

    try:
        cur = (chunk.get("raw_chunk") or "").strip()

        if seed_plan["noise_pruning"]:
            cur = await _run_np(evo, cur, router, config)
            if not cur.strip():
                evo["cleaned_chunk"] = ""
                evo["final_plan"] = _final_plan_from_evo(evo)
                evo["status"] = "completed"
                return

        if seed_plan["surface_rectification"]:
            cur = await _run_verified_stage(
                evo, "surface_rectification", cur, router, config,
            )
            if not cur.strip():
                evo["cleaned_chunk"] = ""
                evo["final_plan"] = _final_plan_from_evo(evo)
                evo["status"] = "completed"
                return

        if seed_plan["pedagogical_augmentation"]:
            cur = await _run_verified_stage(
                evo, "pedagogical_augmentation", cur, router, config,
            )

        evo["cleaned_chunk"] = cur
        evo["final_plan"] = _final_plan_from_evo(evo)
        evo["status"] = "completed"
    except Exception as e:
        logger.exception(
            "plan_evolution failed for chunk %s: %s",
            chunk.get("chunk_idx", -1), e,
        )
        evo["status"] = "error"
        evo["error"] = str(e)
