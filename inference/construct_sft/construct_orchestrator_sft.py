from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Optional


SYSTEM_PROMPT = "You are an excellent orchestrator for pretraining data cleaning."

DECISIONS: frozenset[str] = frozenset({"drop", "untouch", "clean"})
ELIGIBLE_STATUSES: frozenset[str] = frozenset({
    "completed", "skipped_drop", "skipped_untouch",
})


def _build_user_content(raw_chunk: str) -> str:
    return f"[DOC]\n{raw_chunk}\n[/DOC]"


def _normalize_stage(v) -> Optional[str]:
    if isinstance(v, str):
        s = v.strip()
        if not s or s.lower() in ("null", "none"):
            return None
        return s
    return None


def _normalize_plan(raw_plan: dict) -> tuple[Optional[dict], bool]:
    """Returns (normalized_plan, coerced_to_untouch). `coerced_to_untouch=True`
    flags the `clean + all-stages-false` degenerate case (NP was reverted and
    SR/PA were never enabled → cleaned_chunk == raw_chunk → semantically
    untouch for orchestrator distillation)."""
    if not isinstance(raw_plan, dict):
        return None, False
    decision = raw_plan.get("decision")
    if decision not in DECISIONS:
        return None, False
    np_raw = raw_plan.get("noise_pruning")
    np_val = bool(np_raw) if isinstance(np_raw, bool) else False
    sr = _normalize_stage(raw_plan.get("surface_rectification"))
    pa = _normalize_stage(raw_plan.get("pedagogical_augmentation"))

    if decision in ("drop", "untouch"):
        if np_val or sr is not None or pa is not None:
            return None, False
        return {
            "decision": decision,
            "noise_pruning": False,
            "surface_rectification": None,
            "pedagogical_augmentation": None,
        }, False

    if not (np_val or sr is not None or pa is not None):
        return {
            "decision": "untouch",
            "noise_pruning": False,
            "surface_rectification": None,
            "pedagogical_augmentation": None,
        }, True
    return {
        "decision": "clean",
        "noise_pruning": np_val,
        "surface_rectification": sr,
        "pedagogical_augmentation": pa,
    }, False


def _format_plan_json(plan: dict) -> str:
    return (
        "{\n"
        f"  \"decision\": {json.dumps(plan['decision'], ensure_ascii=False)},\n"
        f"  \"noise_pruning\": {json.dumps(bool(plan['noise_pruning']), ensure_ascii=False)},\n"
        f"  \"surface_rectification\": {json.dumps(plan['surface_rectification'], ensure_ascii=False)},\n"
        f"  \"pedagogical_augmentation\": {json.dumps(plan['pedagogical_augmentation'], ensure_ascii=False)}\n"
        "}"
    )


def _extract_sample(chunk: dict) -> tuple[Optional[dict], Optional[str]]:
    evo = chunk.get("evolution")
    if not isinstance(evo, dict):
        return None, "no_evolution"
    status = str(evo.get("status") or "")
    if status not in ELIGIBLE_STATUSES:
        return None, f"status_{status or 'unknown'}"
    raw_plan = evo.get("final_plan")
    if not isinstance(raw_plan, dict):
        return None, "malformed_plan"
    plan, coerced = _normalize_plan(raw_plan)
    if plan is None:
        return None, "malformed_plan"
    raw_chunk = (chunk.get("raw_chunk") or "").strip()
    if not raw_chunk:
        return None, "empty_input"
    return {
        "raw_chunk": raw_chunk,
        "final_plan": plan,
        "decision": plan["decision"],
        "coerced_to_untouch": coerced,
    }, None


def _scan_file(path: str) -> tuple[list[dict], dict]:
    out: list[dict] = []
    rejects: dict[str, int] = {}
    fname = os.path.basename(path)
    parent = os.path.basename(os.path.dirname(path)) or ""
    with open(path, "rb") as f:
        for raw in f:
            if not raw.strip():
                continue
            try:
                doc = json.loads(raw)
            except Exception:
                rejects["parse_error"] = rejects.get("parse_error", 0) + 1
                continue
            doc_id = doc.get("id") or doc.get("doc_id") or ""
            for ch in doc.get("chunks") or ():
                samp, reason = _extract_sample(ch)
                if samp is None:
                    rejects[reason] = rejects.get(reason, 0) + 1
                    continue
                samp["_key"] = (
                    f"{parent}/{fname}|{doc_id}|{ch.get('chunk_idx', -1)}"
                )
                out.append(samp)
    return out, rejects


def _iter_jsonl(root: Path) -> Iterable[Path]:
    skip = ("_logs", "_rendezvous")
    for p in sorted(root.rglob("*.jsonl")):
        parts = set(p.relative_to(root).parts)
        if parts & set(skip):
            continue
        yield p


def _to_llama_factory(samples: list[dict]) -> list[dict]:
    out: list[dict] = []
    for s in samples:
        out.append({
            "instruction": _build_user_content(s["raw_chunk"]),
            "input": "",
            "output": _format_plan_json(s["final_plan"]),
            "system": SYSTEM_PROMPT,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Build LLaMA-Factory SFT JSON for the V5 orchestrator role. "
            "System prompt + user message match the student orchestrator "
            "wire shape (one-line system + bare [DOC]...[/DOC] user); output "
            "is the chunk's evolution.final_plan rendered as flat JSON with "
            "SR/PA disabled stages canonicalised to JSON null."
        ),
    )
    ap.add_argument(
        "input_dir", type=Path,
        help="plan_evolution output directory (scanned recursively for *.jsonl).",
    )
    ap.add_argument("--output", "-o", type=Path, required=True, help="Output .json path.")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    if not args.input_dir.is_dir():
        print(f"not a directory: {args.input_dir}", file=sys.stderr)
        return 2

    files = list(_iter_jsonl(args.input_dir))
    if not files:
        print(f"no *.jsonl files under {args.input_dir}", file=sys.stderr)
        return 1

    samples: list[dict] = []
    rejects: dict[str, int] = {}
    if args.workers <= 1 or len(files) == 1:
        for p in files:
            s, r = _scan_file(str(p))
            samples.extend(s)
            for k, v in r.items():
                rejects[k] = rejects.get(k, 0) + v
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed(ex.submit(_scan_file, str(p)) for p in files):
                s, r = fut.result()
                samples.extend(s)
                for k, v in r.items():
                    rejects[k] = rejects.get(k, 0) + v

    samples.sort(key=lambda s: s["_key"])

    n_drop    = sum(1 for s in samples if s["decision"] == "drop")
    n_untouch = sum(1 for s in samples if s["decision"] == "untouch")
    n_clean   = sum(1 for s in samples if s["decision"] == "clean")
    n_coerced = sum(1 for s in samples if s.get("coerced_to_untouch"))

    clean_combo: dict[str, int] = {}
    for s in samples:
        if s["decision"] != "clean":
            continue
        fp = s["final_plan"]
        bits = []
        if fp["noise_pruning"]: bits.append("NP")
        if fp["surface_rectification"]: bits.append("SR")
        if fp["pedagogical_augmentation"]: bits.append("PA")
        key = "+".join(bits) or "(none)"
        clean_combo[key] = clean_combo.get(key, 0) + 1

    out = _to_llama_factory(samples)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    print(f"files scanned:           {len(files)}")
    print(f"orchestrator samples:    {len(out)}")
    print(f"  decision=drop:         {n_drop}")
    print(f"  decision=untouch:      {n_untouch}  (incl. {n_coerced} coerced from degenerate clean+all-false)")
    print(f"  decision=clean:        {n_clean}")
    if clean_combo:
        print(f"  clean stage combos:")
        for k in sorted(clean_combo, key=lambda x: -clean_combo[x]):
            print(f"    {k:<10}  {clean_combo[k]}")
    print(f"rejected chunks:")
    for k in sorted(rejects):
        print(f"  {k:<24} {rejects[k]}")
    print(f"output written to:       {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
