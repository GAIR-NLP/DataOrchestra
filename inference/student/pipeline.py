"""V3 student inference state machine.

Per-chunk flow:

    orchestrator -> decision == "drop"     -> status=dropped (terminate)
                    decision == "untouch"  -> status=untouched (cleaned=raw)
                    decision == "clean"
                        NP (if enabled) -> post_np
                        SR (if enabled) -> post_sr
                        PA (if enabled) -> cleaned_chunk
                        (any stage producing empty output flips to status=dropped
                         with emptied_by_stage=<stage>)
                        otherwise status=cleaned, cleaned_chunk = final stage output

The per-chunk record persisted to JSONL:

    {
      "chunk_idx": int,
      "raw_chunk": str,        # canonical raw text for this chunk
      "status": "dropped" | "untouched" | "cleaned" | "error" |
                "plan_only" | "np_done",
                 # plan_only / np_done are intermediate statuses set when
                 # --phase stops at the corresponding step:
                 #   plan_only  ← --phase=orchestrator (only plan written)
                 #   np_done    ← --phase=np            (NP step done or skipped)
                 # The next phase in the chain (np → sr_pa, or sr_pa) resumes.
      "plan": {                          # flat schema (matches plan_evolution)
          "decision": "drop"|"untouch"|"clean",
          "noise_pruning": bool,
          "surface_rectification":    str | None,
          "pedagogical_augmentation": str | None,
      },
      "orch_raw_response": str,  # raw orchestrator content (pre-parse)
      "np_ops": [{"func":"remove_lines","args":{"line_start":N,"line_end":M}}],
                                # NP ops actually applied; [] if NP returned skip
      "post_np": str,          # only when NP ran successfully
      "post_sr": str,          # only when SR ran successfully
      "cleaned_chunk": str,    # final text; null for dropped/error
      "tokens": {
          "orchestrator": {"input": N, "output": N},
          "noise_pruning": {...},        # only when NP ran
          "surface_rectification": {...},
          "pedagogical_augmentation": {...}
      },
      "emptied_by_stage": str,
      "orch_fallback": bool,
      "error": str
    }

Doc-level record carries:
- ``raw_text``  : original input doc.text (preserved verbatim)
- ``text``      : final post-pipeline text, rebuilt by ``finalize_doc()`` from
                  all chunks' ``cleaned_chunk`` joined with paragraph
                  separators. ``shard_io merge --keep_fields id,meta,text``
                  consumes this for clean training-data export.
- ``chunks``    : list of per-chunk records (raw_chunk + plan + cleaned_chunk
                  + tokens + status + raw orch response + intermediate
                  post_np / post_sr fields, when relevant).

Storing the per-chunk raw text mirrors the decision_generation_v2 and
plan_evolution conventions and makes resume + visualization trivial.
"""

from __future__ import annotations

import copy
import logging
from typing import Optional

from ..common import (
    add_line_numbers,
    apply_noise_pruning_ops,
    strip_line_numbers,
    wrap_doc,
)
from .config import StudentConfig, TOOL_STAGE_ORDER
from .llm_router import ClientRouter
from .parsers import (
    OrchestratorResult,
    make_fallback_untouch_plan,
    parse_noise_pruning_output,
    parse_orchestrator_output,
    parse_rewrite_output,
    stage_enabled,
    stage_instruction,
)
from .prompts import noise_pruning as np_prompts
from .prompts import orchestrator as orch_prompts
from .prompts import pedagogical_augmentation as pa_prompts
from .prompts import surface_rectification as sr_prompts

logger = logging.getLogger(__name__)


# Per-phase terminal status sets. A chunk is "done" for a given phase iff its
# status is in that phase's terminal set; otherwise advance_chunk picks up
# where it left off.
#
# Status progression (monotone — each value subsumes prior ones):
#   (no status)  → plan_only → np_done → cleaned
#                  └─ orchestrator step set this
#                            └─ NP step (or NP-skip) finished
#                                        └─ SR + PA step (or skip) finished
# Terminal-divergent branches:
#   dropped     — orchestrator said drop, OR a stage emptied the chunk
#   untouched   — orchestrator said untouch
#   error       — exception / no plan / etc.
_FULLY_TERMINAL: frozenset[str] = frozenset({
    "dropped", "untouched", "cleaned", "error",
})
_TERMINAL_BY_PHASE: dict[str, frozenset[str]] = {
    "all":          _FULLY_TERMINAL,
    "tools":        _FULLY_TERMINAL,
    "sr_pa":        _FULLY_TERMINAL,
    "np":           _FULLY_TERMINAL | {"np_done"},
    "orchestrator": _FULLY_TERMINAL | {"np_done", "plan_only"},
}


# ── chunk record helpers ──────────────────────────────────────────────


def new_chunk_record(chunk_idx: int, raw_chunk: str) -> dict:
    return {"chunk_idx": chunk_idx, "raw_chunk": raw_chunk}


def is_chunk_done(chunk: dict, phase: str = "all") -> bool:
    terminal = _TERMINAL_BY_PHASE.get(phase, _FULLY_TERMINAL)
    return chunk.get("status") in terminal


def clear_for_stage(chunk: dict, stage: str) -> None:
    """In-place: clear fields from the named stage onwards. Called before
    re-running with --stage X --overwrite."""
    if stage in ("all", "orchestrator"):
        for k in (
            "plan", "orch_raw_response",
            "np_ops", "post_np", "post_sr", "cleaned_chunk", "tokens",
            "status", "emptied_by_stage", "orch_fallback", "error",
        ):
            chunk.pop(k, None)
        return

    if stage == "noise_pruning":
        for k in (
            "np_ops", "post_np", "post_sr", "cleaned_chunk",
            "status", "emptied_by_stage", "error",
        ):
            chunk.pop(k, None)
        for k in ("noise_pruning", "surface_rectification", "pedagogical_augmentation"):
            (chunk.get("tokens") or {}).pop(k, None)
        return

    if stage == "surface_rectification":
        for k in (
            "post_sr", "cleaned_chunk",
            "status", "emptied_by_stage", "error",
        ):
            chunk.pop(k, None)
        for k in ("surface_rectification", "pedagogical_augmentation"):
            (chunk.get("tokens") or {}).pop(k, None)
        return

    if stage == "pedagogical_augmentation":
        for k in (
            "cleaned_chunk",
            "status", "emptied_by_stage", "error",
        ):
            chunk.pop(k, None)
        for k in ("pedagogical_augmentation",):
            (chunk.get("tokens") or {}).pop(k, None)
        return


def _set_tokens(chunk: dict, role: str, in_tok: int, out_tok: int) -> None:
    tok = chunk.setdefault("tokens", {})
    tok[role] = {"input": int(in_tok or 0), "output": int(out_tok or 0)}


# ── per-stage executors ───────────────────────────────────────────────


async def _run_orchestrator(
    chunk: dict, router: ClientRouter, config: StudentConfig,
) -> None:
    raw_chunk = chunk.get("raw_chunk") or ""
    sampling = router.get_sampling("orchestrator")
    thinking_mode = sampling.is_thinking_mode()
    chunk_doc = wrap_doc(raw_chunk)
    messages = orch_prompts.build_messages(chunk_doc, thinking_mode=thinking_mode)

    response = await router.get("orchestrator").chat(
        messages,
        temperature=sampling.temperature,
        max_tokens=sampling.max_tokens,
        **sampling.extra_kwargs(),
    )
    _set_tokens(chunk, "orchestrator", response.input_tokens, response.output_tokens)

    raw_response = response.content or ""
    chunk["orch_raw_response"] = raw_response
    parsed: OrchestratorResult = parse_orchestrator_output(raw_response)
    chunk["plan"] = parsed.plan
    if parsed.fallback:
        chunk["orch_fallback"] = True


async def _run_noise_pruning(
    chunk: dict, input_text: str, router: ClientRouter, config: StudentConfig,
) -> str:
    """Run NP on `input_text`. Returns the post-NP text. Stores tokens +
    post_np on the chunk. Caller decides what to do if output is empty."""
    sampling = router.get_sampling("noise_pruning")
    thinking_mode = sampling.is_thinking_mode()
    numbered = add_line_numbers(input_text)
    chunk_doc = f"[DOC]\n{numbered}\n[/DOC]"
    messages = np_prompts.build_messages(chunk_doc, thinking_mode=thinking_mode)

    response = await router.get("noise_pruning").chat(
        messages,
        temperature=sampling.temperature,
        max_tokens=sampling.max_tokens,
        **sampling.extra_kwargs(),
    )
    _set_tokens(chunk, "noise_pruning", response.input_tokens, response.output_tokens)

    parsed = parse_noise_pruning_output(
        response.content or "", thinking_mode=True,
    )
    output_text = input_text
    ops_payload: list[dict] = []
    if not parsed.skip and parsed.operations:
        apply_result = apply_noise_pruning_ops(numbered, parsed.operations)
        output_text = strip_line_numbers(apply_result.text)
        ops_payload = [
            {"func": op.func, "args": dict(op.args)} for op in parsed.operations
        ]

    chunk["np_ops"] = ops_payload
    chunk["post_np"] = output_text
    return output_text


async def _run_rewrite(
    chunk: dict, input_text: str, stage_name: str, plan_instruction: Optional[str],
    build_messages_fn, router: ClientRouter, config: StudentConfig,
) -> str:
    """Run SR or PA on `input_text`. Returns the rewritten text. Stores
    tokens + (post_sr or cleaned_chunk) on the chunk. Caller decides what
    to do if the output is empty."""
    sampling = router.get_sampling(stage_name)
    thinking_mode = sampling.is_thinking_mode()
    chunk_doc = wrap_doc(input_text)
    messages = build_messages_fn(
        chunk_doc, plan_instruction, thinking_mode=thinking_mode,
    )

    response = await router.get(stage_name).chat(
        messages,
        temperature=sampling.temperature,
        max_tokens=sampling.max_tokens,
        **sampling.extra_kwargs(),
    )
    _set_tokens(chunk, stage_name, response.input_tokens, response.output_tokens)

    parsed = parse_rewrite_output(response.content or "", stage_name=stage_name)
    output_text = input_text if parsed.skip else (parsed.new_chunk or input_text)

    if not parsed.skip and parsed.new_chunk is not None:
        ratio_cap = config.rewrite_max_expansion_ratio
        base = max(len(input_text), 1)
        if len(parsed.new_chunk) > base * ratio_cap:
            logger.warning(
                "%s: output is %d chars vs input %d (ratio>%.1f); downgrading to no-op",
                stage_name, len(parsed.new_chunk), len(input_text), ratio_cap,
            )
            output_text = input_text

    return output_text


# ── top-level chunk driver ────────────────────────────────────────────


async def advance_chunk(
    chunk: dict, router: ClientRouter, config: StudentConfig,
) -> None:
    """Drive one chunk through the pipeline. Idempotent and resume-safe:
    re-entering with a partially-filled record continues from wherever
    the existing fields leave off.

    ``chunk["raw_chunk"]`` is the canonical raw text for this chunk; the
    caller must have populated it (via ``new_chunk_record`` or by reading
    an existing record).

    The caller is responsible for calling ``clear_for_stage`` first when
    --stage / --overwrite indicate a partial re-run.

    Respects ``config.phase`` STRICTLY — each phase only runs the LLM
    servers it owns:

        phase=orchestrator : runs only orchestrator. clean → status="plan_only".
        phase=np           : runs only NP. requires plan in input. → "np_done".
        phase=sr_pa        : runs only SR + PA (same model). requires plan +
                             post_np (if NP enabled in plan). → "cleaned".
        phase=tools        : NP + SR/PA in one go (requires plan).
        phase=all          : full pipeline.

    If a precondition is missing (e.g. phase=sr_pa but NP enabled and post_np
    not present), the chunk is marked status="error" with a clear message —
    we DO NOT lazily catch up, because that would require a server the
    current invocation didn't start.

    Drop / untouch decisions always terminate. A stage emptying the chunk
    forces status="dropped".
    """
    phase = getattr(config, "phase", "all") or "all"
    raw_chunk = chunk.get("raw_chunk") or ""
    if is_chunk_done(chunk, phase):
        return

    runs_orch  = phase in ("orchestrator", "all")
    runs_np    = phase in ("np", "tools", "all")
    runs_srpa  = phase in ("sr_pa", "tools", "all")

    try:
        # ─── Step 1: Orchestrator ──────────────────────────────────────
        if "plan" not in chunk:
            if not runs_orch:
                chunk["status"] = "error"
                chunk["error"] = (
                    f"phase={phase} but chunk has no plan in input "
                    "(run --phase=orchestrator first)"
                )
                chunk["cleaned_chunk"] = None
                return
            await _run_orchestrator(chunk, router, config)
        plan = chunk["plan"]

        decision = plan.get("decision")
        if decision not in ("drop", "untouch", "clean"):
            chunk["plan"] = make_fallback_untouch_plan()
            chunk["orch_fallback"] = True
            plan = chunk["plan"]
            decision = plan["decision"]

        # Terminal decisions always terminate, regardless of phase.
        if decision == "drop":
            chunk["status"] = "dropped"
            chunk["cleaned_chunk"] = None
            return
        if decision == "untouch":
            chunk["status"] = "untouched"
            chunk["cleaned_chunk"] = raw_chunk
            return

        # Stop point: orchestrator
        if phase == "orchestrator":
            chunk["status"] = "plan_only"
            return

        # ─── Step 2: NP ────────────────────────────────────────────────
        cur_text = raw_chunk
        if runs_np:
            if stage_enabled(plan, "noise_pruning"):
                if "post_np" not in chunk:
                    cur_text = await _run_noise_pruning(chunk, cur_text, router, config)
                else:
                    cur_text = chunk["post_np"]
                if not cur_text.strip():
                    chunk["status"] = "dropped"
                    chunk["cleaned_chunk"] = None
                    chunk["emptied_by_stage"] = "noise_pruning"
                    return
        else:
            # phase=sr_pa: NP must already be done (or NP disabled in plan).
            if stage_enabled(plan, "noise_pruning") and "post_np" not in chunk:
                chunk["status"] = "error"
                chunk["error"] = (
                    f"phase={phase} but plan enables NP and post_np missing "
                    "(run --phase=np first)"
                )
                chunk["cleaned_chunk"] = None
                return
            if "post_np" in chunk:
                cur_text = chunk["post_np"]

        # Stop point: NP
        if phase == "np":
            chunk["status"] = "np_done"
            return

        # ─── Step 3: SR + PA (combined; both run on the same model) ────
        if not runs_srpa:
            # Shouldn't reach here for non-srpa phases that already stopped,
            # but defensive: if we're somehow here and can't run, error.
            chunk["status"] = "error"
            chunk["error"] = f"phase={phase} reached SR/PA stage but is not allowed to run it"
            chunk["cleaned_chunk"] = None
            return

        if stage_enabled(plan, "surface_rectification"):
            if "post_sr" not in chunk:
                instruction = (
                    None if config.ignore_orchestrator_instructions
                    else stage_instruction(plan, "surface_rectification")
                )
                new_text = await _run_rewrite(
                    chunk, cur_text, "surface_rectification", instruction,
                    sr_prompts.build_messages, router, config,
                )
                chunk["post_sr"] = new_text
                cur_text = new_text
            else:
                cur_text = chunk["post_sr"]
            if not cur_text.strip():
                chunk["status"] = "dropped"
                chunk["cleaned_chunk"] = None
                chunk["emptied_by_stage"] = "surface_rectification"
                return

        if stage_enabled(plan, "pedagogical_augmentation"):
            if "cleaned_chunk" not in chunk:
                instruction = (
                    None if config.ignore_orchestrator_instructions
                    else stage_instruction(plan, "pedagogical_augmentation")
                )
                new_text = await _run_rewrite(
                    chunk, cur_text, "pedagogical_augmentation", instruction,
                    pa_prompts.build_messages, router, config,
                )
                chunk["cleaned_chunk"] = new_text
                cur_text = new_text
            else:
                cur_text = chunk["cleaned_chunk"]
            if not (cur_text or "").strip():
                chunk["status"] = "dropped"
                chunk["cleaned_chunk"] = None
                chunk["emptied_by_stage"] = "pedagogical_augmentation"
                return

        if chunk.get("cleaned_chunk") is None:
            chunk["cleaned_chunk"] = cur_text
        chunk["status"] = "cleaned"

    except Exception as e:
        logger.exception(
            "student pipeline failed on chunk %s: %s",
            chunk.get("chunk_idx"), e,
        )
        chunk["status"] = "error"
        chunk["error"] = str(e)
        chunk["cleaned_chunk"] = None


# ── doc-level helpers ─────────────────────────────────────────────────


def is_doc_done(doc: dict, phase: str = "all") -> bool:
    chunks = doc.get("chunks") or []
    if not chunks:
        return False
    return all(is_chunk_done(c, phase) for c in chunks)


def make_is_doc_done(overwrite: bool, phase: str = "all"):
    if overwrite:
        return lambda doc: False
    return lambda doc: is_doc_done(doc, phase)


def init_or_resume_doc(
    input_idx: int,
    doc: dict,
    existing: dict | None,
    chunks_text: list[str],
    overwrite: bool,
    stage: str,
    phase: str = "all",
) -> dict:
    """Produce a doc_record (fresh or resumed from `existing`).

    For ``phase`` ∈ {"np", "sr_pa", "tools"}: the input doc comes from a prior
    phase run, so its ``chunks`` array already carries raw_chunk + plan
    + (likely) intermediate status (plan_only / np_done / etc.). We adopt
    those chunks DIRECTLY instead of re-running the chunker on doc.text —
    this avoids chunk-boundary drift (esp. dangerous when doc.text was
    rewritten by a prior finalize_doc to the partial cleaned-chunks join)
    and lets the worker proceed straight to its phase's step.
    ``chunks_text`` is ignored in this branch.

    For ``phase`` ∈ {"all", "orchestrator"}: fresh chunks are built from
    ``chunks_text`` (the chunker's output) when there's no existing record.
    On overwrite + non-'all' stage, existing per-chunk fields are cleared
    so re-runs start at the targeted stage.

    On chunker-output mismatch (different chunk count between this run
    and the stored record), the doc is re-initialised from scratch.
    """
    if phase in ("np", "sr_pa", "tools"):
        # input doc IS the partial state (from a prior phase).
        source = existing if existing is not None else doc
        source_chunks = list(source.get("chunks") or [])
        if not source_chunks:
            logger.warning(
                "doc %s: phase=%s requires chunks in input "
                "(produced by --phase=orchestrator); got empty/missing chunks",
                str(doc.get("id", ""))[:32], phase,
            )
        rec = {
            "id": doc["id"],
            "input_idx": input_idx,
            "meta": doc.get("meta", {}),
            "raw_text": doc.get("raw_text") or doc.get("text") or "",
            "num_chunks": len(source_chunks),
            "chunks": (
                source_chunks if existing is not None
                else copy.deepcopy(source_chunks)
            ),
        }
        if overwrite:
            for ch in rec["chunks"]:
                clear_for_stage(ch, stage)
        return rec

    if existing is None or len(existing.get("chunks") or []) != len(chunks_text):
        if existing is not None:
            logger.warning(
                "doc %s: existing chunk count (%d) doesn't match re-chunked count (%d); "
                "re-initialising",
                str(doc.get("id", ""))[:32],
                len(existing.get("chunks") or []), len(chunks_text),
            )
        return {
            "id": doc["id"],
            "input_idx": input_idx,
            "meta": doc.get("meta", {}),
            "raw_text": doc.get("text") or "",
            "num_chunks": len(chunks_text),
            "chunks": [new_chunk_record(i, t) for i, t in enumerate(chunks_text)],
        }

    existing["input_idx"] = input_idx
    # If raw_text is missing (e.g., older outputs), backfill from input.
    if "raw_text" not in existing:
        existing["raw_text"] = doc.get("text") or ""
    if "num_chunks" not in existing:
        existing["num_chunks"] = len(existing["chunks"])
    # Ensure each chunk has raw_chunk (backfill from re-chunked text).
    for ch, raw in zip(existing["chunks"], chunks_text):
        if "raw_chunk" not in ch:
            ch["raw_chunk"] = raw
    if overwrite:
        for ch in existing["chunks"]:
            clear_for_stage(ch, stage)
    return existing


def chunk_targets(
    doc_record: dict, overwrite: bool, phase: str = "all",
) -> list[dict]:
    """Per-chunk records that still need work (or all, if --overwrite)."""
    out: list[dict] = []
    for ch in doc_record["chunks"]:
        if overwrite or not is_chunk_done(ch, phase):
            out.append(ch)
    return out


# ── doc-level finalization ────────────────────────────────────────────


def rebuild_text(doc_record: dict) -> str:
    """Join non-dropped chunks' ``cleaned_chunk`` with paragraph separator.

    Skip rules:
    - ``cleaned_chunk is None`` (dropped / error)  → contributes nothing
    - ``cleaned_chunk`` missing (plan_only — phase=orchestrator only set the
      plan, NP/SR/PA never ran)                     → contributes nothing
    - blank / whitespace-only ``cleaned_chunk``     → contributes nothing
    - status=untouched chunks                       → contribute their raw
                                                      text (cleaned_chunk
                                                      was set = raw_chunk)
    - status=cleaned chunks                         → contribute their
                                                      final post-PA / post-SR
                                                      / post-NP text

    Mirrors inference/baseline/pipeline.rebuild_text. For
    ``--phase=orchestrator`` runs, most chunks are ``plan_only`` and the
    result is the concatenation of only the ``untouched`` chunks — that's
    partial output but a faithful reflection of "what we've decided to
    keep so far". Downstream consumers (SFT / training) should run
    ``--phase=tools`` or ``--phase=all`` to get the fully cleaned text.
    """
    parts: list[str] = []
    for ch in doc_record.get("chunks") or []:
        out = ch.get("cleaned_chunk")
        if not isinstance(out, str):
            continue
        if not out.strip():
            continue
        parts.append(out)
    return "\n\n".join(parts)


def finalize_doc(doc_record: dict) -> None:
    """Populate ``doc_record['text']`` from chunks' ``cleaned_chunk`` — but
    only once EVERY chunk has reached a fully-terminal status (cleaned /
    dropped / untouched / error). While any chunk is still intermediate
    (plan_only / np_done) the doc is mid-pipeline and ``text`` is left
    untouched, since a partial join would be misleading.

    Phase-agnostic on purpose: untouch / drop docs terminate already at
    --phase=orchestrator and a later phase would never revisit them
    (is_doc_done filters them out of pending_docs), so the write decision
    must hinge on chunk state, not on the phase name."""
    chunks = doc_record.get("chunks") or []
    if all(ch.get("status") in _FULLY_TERMINAL for ch in chunks):
        doc_record["text"] = rebuild_text(doc_record)
