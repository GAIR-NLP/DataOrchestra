from __future__ import annotations

import logging

from ..common import wrap_doc

from .config import DecisionGenConfig
from .llm_router import ClientRouter
from .parsers import parse_decision_output, parse_drop_output
from .prompts import decision as decision_prompts
from .prompts import drop as drop_prompts

logger = logging.getLogger(__name__)


_STAGE_KEYS = (
    "noise_pruning",
    "surface_rectification",
    "pedagogical_augmentation",
)


def new_chunk_record(chunk_idx: int, raw_chunk: str) -> dict:
    return {
        "chunk_idx": chunk_idx,
        "raw_chunk": raw_chunk,
        "status": "active",
        "drop_record": None,
        "stages_record": None,
        "decision": None,
        "noise_pruning": False,
        "surface_rectification": False,
        "pedagogical_augmentation": False,
        "error": None,
    }


def is_chunk_done(chunk: dict) -> bool:
    """A chunk is done once the integrated ``decision`` field is set, OR when
    the chunk is in a terminal error state. Partial states (only drop done,
    or drop=keep but stages call hasn't run yet) are not done — advance_chunk
    will resume from whichever step is missing."""
    if chunk.get("status") == "error":
        return True
    return chunk.get("decision") is not None


async def _run_drop_call(
    chunk: dict, router: ClientRouter, config: DecisionGenConfig,
) -> None:
    input_chunk = (chunk["raw_chunk"] or "").strip()
    chunk_doc = wrap_doc(input_chunk)
    sampling = router.get_sampling("drop")
    thinking_mode = sampling.is_thinking_mode()
    messages = drop_prompts.build_messages(chunk_doc, thinking_mode=thinking_mode)

    response = await router.get("drop").chat(
        messages,
        temperature=sampling.temperature,
        max_tokens=sampling.max_tokens,
        **sampling.extra_kwargs(),
    )

    parsed = parse_drop_output(
        response.content or "",
        threshold=config.drop_threshold,
        thinking_mode=thinking_mode,
    )

    chunk["drop_record"] = {
        "raw_response": response.content,
        "thinking": response.thinking_content,
        "parsed": {
            "decision": parsed.decision,
            "score": parsed.score,
            "threshold": config.drop_threshold,
            "analysis": parsed.analysis,
        },
        "warnings": parsed.warnings,
        "tokens": {"input": response.input_tokens, "output": response.output_tokens},
    }


async def _run_stages_call(
    chunk: dict, router: ClientRouter, config: DecisionGenConfig,
) -> None:
    input_chunk = (chunk["raw_chunk"] or "").strip()
    chunk_doc = wrap_doc(input_chunk)
    sampling = router.get_sampling("stage_decision")
    messages = decision_prompts.build_messages(chunk_doc)

    response = await router.get("stage_decision").chat(
        messages,
        temperature=sampling.temperature,
        max_tokens=sampling.max_tokens,
        **sampling.extra_kwargs(),
    )

    parsed = parse_decision_output(response.content or "")

    chunk["stages_record"] = {
        "raw_response": response.content,
        "thinking": response.thinking_content,
        "parsed": {
            "analysis": parsed.analysis,
            "decision": parsed.decision,
            "noise_pruning": parsed.noise_pruning,
            "surface_rectification": parsed.surface_rectification,
            "pedagogical_augmentation": parsed.pedagogical_augmentation,
            "np_reasoning": parsed.np_reasoning,
            "sr_reasoning": parsed.sr_reasoning,
            "pa_reasoning": parsed.pa_reasoning,
        },
        "warnings": parsed.warnings,
        "tokens": {"input": response.input_tokens, "output": response.output_tokens},
    }


def _integrate_decision(chunk: dict) -> None:
    """Promote the integrated verdict to chunk-level flat fields.

    Pure function of the two raw records:
        - If drop_record.decision == "drop"  -> decision=drop, all booleans false
        - Else                                -> decision/booleans from stages_record

    Analysis / warnings / tokens are NOT copied — consumers read those from
    whichever raw record contributed (drop_record.parsed.analysis when drop
    fired, otherwise stages_record.parsed.analysis)."""
    drop_parsed = (chunk.get("drop_record") or {}).get("parsed") or {}
    stages_parsed = (chunk.get("stages_record") or {}).get("parsed") or {}

    if drop_parsed.get("decision") == "drop":
        chunk["decision"] = "drop"
        for k in _STAGE_KEYS:
            chunk[k] = False
    else:
        chunk["decision"] = stages_parsed.get("decision")
        for k in _STAGE_KEYS:
            chunk[k] = bool(stages_parsed.get(k))


async def advance_chunk(
    chunk: dict,
    router: ClientRouter,
    config: DecisionGenConfig,
    overwrite: bool = False,
) -> None:
    if not overwrite and chunk.get("decision") is not None:
        return
    if overwrite:
        chunk["drop_record"] = None
        chunk["stages_record"] = None
        chunk["decision"] = None
        for k in _STAGE_KEYS:
            chunk[k] = False
        chunk["status"] = "active"
        chunk["error"] = None

    try:
        if chunk.get("drop_record") is None:
            await _run_drop_call(chunk, router, config)

        drop_decision = (
            (chunk["drop_record"].get("parsed") or {}).get("decision")
        )

        if drop_decision == "drop":
            chunk["stages_record"] = None
        else:
            if chunk.get("stages_record") is None:
                await _run_stages_call(chunk, router, config)

        _integrate_decision(chunk)
        chunk["status"] = "active"
        chunk["error"] = None
    except Exception as e:
        logger.exception(
            "chunk %s decision pipeline failed: %s",
            chunk.get("chunk_idx", -1), e,
        )
        chunk["status"] = "error"
        chunk["error"] = str(e)
