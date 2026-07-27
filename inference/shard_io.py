"""inference shard_io — split a .jsonl tree into shard-NNNNN.jsonl
subdirectories, or merge them back.

Most V3 distributed pipelines (decision_generation / plan_evolution / student /
baseline) treat each input .jsonl file as a single claim unit and write a
mirrored output file. That works when the data is already sliced into shards
of a reasonable size (~10k docs per file). When the upstream dataset is one
giant .jsonl per topic / per crawl, you want to slice it up first so workers
can share the load at finer granularity — that's what this module does.

Both directions are:
  - idempotent (skipped via `.done` marker on the unit's output);
  - crash-safe (writes go to `<output>.partial`, then atomic rename);
  - safe for multi-node distributed runs (per-unit O_EXCL claim + heartbeat
    via inference.file_claim, same pattern as the inference workers);
  - parallel within a single host (ProcessPoolExecutor, default = cpu_count).

Usage:
    # Slice raw tree → sharded tree
    python -m inference.shard_io split \\
        --input_dir RAW --output_dir SHARDED --shard_size 10000

    # Merge sharded tree → flat per-file tree
    python -m inference.shard_io merge \\
        --input_dir SHARDED --output_dir MERGED

Distributed: run the same command on every node, they auto-race for per-unit
claims under OUTPUT_DIR. Stale locks (older than 300s) get lazy-GC'd.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Optional

from .file_claim import (
    STALE_LOCK_SEC,
    done_marker,
    is_stale_lock,
    lock_path,
    try_claim,
)

logger = logging.getLogger(__name__)


# Zero-padded so lexicographic sort matches numeric sort.
_SHARD_NAME_FMT = "shard-{:05d}.jsonl"
_SHARD_GLOB = "shard-*.jsonl"


def _shard_filename(idx: int) -> str:
    return _SHARD_NAME_FMT.format(idx)


def _count_shards(shard_dir: Path) -> int:
    return sum(1 for _ in shard_dir.glob(_SHARD_GLOB))


# ── input enumeration ──────────────────────────────────────────────────


def _iter_input_jsonls(input_dir: Path) -> Iterable[Path]:
    """For split: iterate raw .jsonl files. Skip sidecars left by other
    pipelines (.lock / .done / .partial)."""
    skip_suffix = (".lock", ".done")
    for p in sorted(input_dir.rglob("*.jsonl")):
        if not p.is_file():
            continue
        if any(p.name.endswith(s) for s in skip_suffix):
            continue
        if ".partial" in p.parts:
            continue
        yield p


def _iter_shard_dirs(shard_root: Path) -> Iterable[Path]:
    """For merge: iterate unique directories containing shard-*.jsonl files."""
    seen: set[Path] = set()
    for p in sorted(shard_root.rglob("shard-*.jsonl")):
        if p.parent in seen:
            continue
        if ".partial" in p.parts:
            continue
        seen.add(p.parent)
        yield p.parent


def _detect_merge_marker_suffix(input_dir: Path) -> Optional[str]:
    """Auto-detect which `.done`-style sidecar to filter by when merging.

    Precedence (first match wins, both checks are recursive over input_dir):
      1. ANY ``*.jsonl.done.sr_pa`` present  → ".done.sr_pa"
         (final chain phase produced these — only fully-cleaned shards)
      2. ANY ``*.jsonl.done`` (literal, no further suffix) present → ".done"
         (single-phase pipeline like decision_generation / plan_evolution)
      3. neither → None (no filter; merge every shard)

    Intermediate chain states (e.g. ``.done.orchestrator`` / ``.done.np``
    present but no ``.done.sr_pa``) fall through to (3) and merge nothing-
    filtered. Callers who want to merge those should pass ``marker_suffix``
    explicitly to ``merge_all`` instead of relying on auto-detection.
    """
    for _ in input_dir.rglob("*.jsonl.done.sr_pa"):
        return ".done.sr_pa"
    for _ in input_dir.rglob("*.jsonl.done"):
        return ".done"
    return None


def _filter_shards_by_marker(
    shards: list[Path], marker_suffix: Optional[str],
) -> list[Path]:
    if not marker_suffix:
        return shards
    return [
        s for s in shards
        if (s.parent / (s.name + marker_suffix)).exists()
    ]


# ── split: one unit ────────────────────────────────────────────────────


def _split_one_file(src: Path, shard_dir: Path, shard_size: int) -> int:
    """Slice `src` into shard_size-line shards under `shard_dir`. Crash-safe
    via `<shard_dir>.partial` atomic rename. Returns the shard count.
    Caller is responsible for claiming the unit + writing the .done marker."""
    partial = Path(str(shard_dir) + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True, exist_ok=True)

    shard_idx = 0
    line_count = 0
    fout = None
    try:
        with open(src, "r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                if fout is None:
                    fout = open(
                        partial / _shard_filename(shard_idx),
                        "w", encoding="utf-8",
                    )
                    line_count = 0
                if not line.endswith("\n"):
                    line += "\n"
                fout.write(line)
                line_count += 1
                if line_count >= shard_size:
                    fout.close()
                    fout = None
                    shard_idx += 1
        if fout is not None:
            fout.close()
            fout = None
            shard_idx += 1
    except BaseException:
        if fout is not None:
            fout.close()
        raise

    shard_dir.parent.mkdir(parents=True, exist_ok=True)
    os.rename(str(partial), str(shard_dir))
    return shard_idx


def _claim_and_split(
    src_s: str, shard_dir_s: str, shard_size: int,
) -> tuple[str, str, int]:
    """Returns (status, src_path, shard_count). Status is one of:
    ``done`` | ``skipped_done`` | ``claimed_by_other`` | ``error: <msg>``."""
    src = Path(src_s)
    shard_dir = Path(shard_dir_s)
    done = done_marker(shard_dir)

    # Cheap early-skip on the .done marker (no lock contention needed).
    if done.exists():
        return ("skipped_done", src_s,
                _count_shards(shard_dir) if shard_dir.is_dir() else 0)

    # Lazy-GC stale leftover lock from a dead worker.
    lock = lock_path(shard_dir)
    if lock.exists() and is_stale_lock(lock, STALE_LOCK_SEC):
        try:
            lock.unlink()
        except OSError:
            pass

    if not try_claim(shard_dir, payload=f"{os.getpid()}\n"):
        return ("claimed_by_other", src_s, 0)

    try:
        # Re-check .done after winning the lock — another worker may have
        # finished + released between our first check and the try_claim.
        if done.exists():
            return ("skipped_done", src_s,
                    _count_shards(shard_dir) if shard_dir.is_dir() else 0)

        # Clear any incomplete state from a crashed prior attempt.
        if shard_dir.exists() and not shard_dir.is_dir():
            shard_dir.unlink()
        elif shard_dir.is_dir():
            shutil.rmtree(shard_dir)
        partial = Path(str(shard_dir) + ".partial")
        if partial.exists():
            shutil.rmtree(partial)

        n = _split_one_file(src, shard_dir, shard_size)
        done.write_text(f"{os.getpid()}\n")
        return ("done", src_s, n)
    except BaseException as e:
        logger.exception("split failed on %s: %s", src_s, e)
        return (f"error: {e}", src_s, 0)
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


# ── merge: one unit ────────────────────────────────────────────────────


def _merge_one_file(
    shard_dir: Path,
    merged_path: Path,
    keep_fields: Optional[tuple[str, ...]] = None,
    marker_suffix: Optional[str] = None,
) -> int:
    """Concatenate shard-*.jsonl under `shard_dir` into `merged_path`.
    Crash-safe via `<merged_path>.partial` atomic rename. Returns line count.

    If ``keep_fields`` is None: pass-through (fastest path; lines copied verbatim).
    Otherwise: each line is parsed as JSON and re-serialised retaining only
    those keys (extra keys dropped, malformed lines skipped). Useful at the
    very end of a baseline pipeline to drop intermediate trace fields
    (chunks / raw_text / baseline / tokens / …) and keep only the canonical
    {id, meta, text} record.

    If ``marker_suffix`` is set (e.g. ".done" or ".done.sr_pa"), only shards
    whose sibling ``<shard>${marker_suffix}`` file exists are merged. Shards
    without the marker are silently skipped — useful for partial pipeline
    output where some shards aren't ready yet."""
    shards = sorted(shard_dir.glob(_SHARD_GLOB))
    shards = _filter_shards_by_marker(shards, marker_suffix)
    if not shards:
        return 0

    merged_path.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(merged_path) + ".partial")
    if partial.exists():
        partial.unlink()

    keep = set(keep_fields) if keep_fields else None
    line_count = 0
    malformed = 0
    try:
        with open(partial, "w", encoding="utf-8") as fout:
            for shard in shards:
                with open(shard, "r", encoding="utf-8") as fin:
                    for line in fin:
                        if not line.strip():
                            continue
                        if keep is None:
                            if not line.endswith("\n"):
                                line += "\n"
                            fout.write(line)
                            line_count += 1
                            continue
                        # field-filter mode
                        try:
                            doc = json.loads(line)
                        except Exception:
                            malformed += 1
                            continue
                        filtered = {k: doc[k] for k in keep if k in doc}
                        fout.write(
                            json.dumps(filtered, ensure_ascii=False) + "\n"
                        )
                        line_count += 1
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise

    if malformed:
        logger.warning(
            "merge %s: %d malformed line(s) skipped during field-filter",
            merged_path, malformed,
        )

    os.replace(str(partial), str(merged_path))
    return line_count


def _claim_and_merge(
    shard_dir_s: str, merged_path_s: str,
    keep_fields: Optional[tuple[str, ...]] = None,
    marker_suffix: Optional[str] = None,
) -> tuple[str, str, int]:
    """Returns (status, merged_path, line_count).

    Merge intentionally does NOT write a `.done` sidecar — the merged file's
    existence at the canonical path is itself the proof of completion (atomic
    rename guarantees: if the file is there, it's the full content). This
    keeps the merge output directory free of any non-jsonl files, since
    that directory is typically the final 'clean dataset' artifact you'd
    hand off to downstream training."""
    shard_dir = Path(shard_dir_s)
    merged_path = Path(merged_path_s)

    # Use merged file's existence as the canonical "done" signal.
    if merged_path.exists():
        return ("skipped_done", merged_path_s, 0)

    lock = lock_path(merged_path)
    if lock.exists() and is_stale_lock(lock, STALE_LOCK_SEC):
        try:
            lock.unlink()
        except OSError:
            pass

    if not try_claim(merged_path, payload=f"{os.getpid()}\n"):
        return ("claimed_by_other", merged_path_s, 0)

    try:
        # Re-check after winning the lock — another worker may have finished
        # between our first check and try_claim.
        if merged_path.exists():
            return ("skipped_done", merged_path_s, 0)

        partial = Path(str(merged_path) + ".partial")
        if partial.exists():
            partial.unlink()

        n = _merge_one_file(
            shard_dir, merged_path,
            keep_fields=keep_fields, marker_suffix=marker_suffix,
        )
        return ("done", merged_path_s, n)
    except BaseException as e:
        logger.exception("merge failed for %s: %s", shard_dir_s, e)
        return (f"error: {e}", merged_path_s, 0)
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


# ── orchestration ──────────────────────────────────────────────────────


def _accumulate(stats: dict, status: str, count: int, count_key: str) -> None:
    if status.startswith("error"):
        stats["error"] += 1
    else:
        stats[status] = stats.get(status, 0) + 1
    stats[count_key] += count


def _default_workers(n_units: int) -> int:
    return max(1, min(n_units, os.cpu_count() or 1))


def split_all(
    input_dir: Path,
    output_dir: Path,
    shard_size: int,
    workers: int | None = None,
) -> dict[str, int]:
    files = list(_iter_input_jsonls(input_dir))
    if not files:
        logger.warning("no .jsonl files under %s", input_dir)
        return {}

    if workers is None or workers <= 0:
        workers = _default_workers(len(files))

    jobs = [
        (
            str(src),
            str(output_dir / src.relative_to(input_dir).with_suffix("")),
            shard_size,
        )
        for src in files
    ]
    stats = {
        "done": 0, "skipped_done": 0, "claimed_by_other": 0, "error": 0,
        "total_shards": 0,
    }

    logger.info(
        "split: %d input file(s), workers=%d, shard_size=%d",
        len(jobs), workers, shard_size,
    )

    if workers <= 1:
        for src_s, shard_dir_s, sz in jobs:
            status, _, n = _claim_and_split(src_s, shard_dir_s, sz)
            _accumulate(stats, status, n, "total_shards")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_claim_and_split, *j) for j in jobs]
            for fut in as_completed(futures):
                status, _, n = fut.result()
                _accumulate(stats, status, n, "total_shards")
    return stats


def merge_all(
    input_dir: Path,
    output_dir: Path,
    workers: int | None = None,
    keep_fields: Optional[tuple[str, ...]] = None,
    marker_suffix: Optional[str] = "__auto__",
) -> dict[str, int]:
    """Merge each shard-dir under ``input_dir`` into a single .jsonl in ``output_dir``.

    ``marker_suffix`` controls per-shard filtering:
      - ``"__auto__"`` (default): auto-detect via ``_detect_merge_marker_suffix``
        — ``.done.sr_pa`` if any present, else ``.done`` if any present, else None
      - ``None``: no filter; merge every shard verbatim
      - ``".done"`` / ``".done.sr_pa"`` / ``".done.np"`` / ``".done.orchestrator"``:
        only merge shards whose ``<shard>.${marker_suffix}`` sidecar exists
    """
    shard_dirs = list(_iter_shard_dirs(input_dir))
    if not shard_dirs:
        logger.warning("no shard-*.jsonl files found under %s", input_dir)
        return {}

    if marker_suffix == "__auto__":
        marker_suffix = _detect_merge_marker_suffix(input_dir)
        if marker_suffix:
            logger.info(
                "merge: auto-detected marker suffix '%s'; only shards with a "
                "sibling '<shard>%s' sidecar will be merged",
                marker_suffix, marker_suffix,
            )
        else:
            logger.info(
                "merge: no .done sidecar found anywhere under %s; merging every shard",
                input_dir,
            )

    if workers is None or workers <= 0:
        workers = _default_workers(len(shard_dirs))

    jobs = []
    for shard_dir in shard_dirs:
        rel = shard_dir.relative_to(input_dir)
        merged = output_dir / rel.with_suffix(".jsonl")
        jobs.append((str(shard_dir), str(merged)))

    stats = {
        "done": 0, "skipped_done": 0, "claimed_by_other": 0, "error": 0,
        "total_lines": 0,
    }

    logger.info(
        "merge: %d shard dir(s), workers=%d, keep_fields=%s, marker_filter=%s",
        len(jobs), workers,
        ",".join(keep_fields) if keep_fields else "(passthrough)",
        marker_suffix or "(none)",
    )

    if workers <= 1:
        for sd, mp in jobs:
            status, _, n = _claim_and_merge(
                sd, mp, keep_fields=keep_fields, marker_suffix=marker_suffix,
            )
            _accumulate(stats, status, n, "total_lines")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [
                ex.submit(_claim_and_merge, sd, mp, keep_fields, marker_suffix)
                for sd, mp in jobs
            ]
            for fut in as_completed(futures):
                status, _, n = fut.result()
                _accumulate(stats, status, n, "total_lines")
    return stats


# ── CLI ────────────────────────────────────────────────────────────────


def _main() -> int:
    p = argparse.ArgumentParser(
        description=(
            "inference shard_io — split a .jsonl tree into shard-NNNNN.jsonl "
            "subdirectories, or merge them back. Both directions are "
            "idempotent + crash-safe + safe for multi-node distributed runs "
            "(per-unit O_EXCL claim + .done marker via inference.file_claim)."
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("split", help="Split .jsonl tree into shards.")
    sp.add_argument(
        "--input_dir", type=str, required=True,
        help="Raw .jsonl tree (recursively scanned for *.jsonl).",
    )
    sp.add_argument(
        "--output_dir", type=str, required=True,
        help="Where to write shard-NNNNN.jsonl subdirectories.",
    )
    sp.add_argument(
        "--shard_size", type=int, default=10000,
        help="Non-empty lines per shard (default: 10000).",
    )
    sp.add_argument(
        "--workers", type=int, default=0,
        help="Local multi-process workers (default: cpu_count).",
    )

    mp = sub.add_parser("merge", help="Merge shard tree back into per-file .jsonl.")
    mp.add_argument(
        "--input_dir", type=str, required=True,
        help="Sharded .jsonl tree (each leaf dir contains shard-*.jsonl).",
    )
    mp.add_argument(
        "--output_dir", type=str, required=True,
        help="Where to write merged per-file .jsonl outputs.",
    )
    mp.add_argument(
        "--workers", type=int, default=0,
        help="Local multi-process workers (default: cpu_count).",
    )
    mp.add_argument(
        "--keep_fields", type=str, default="id,meta,text",
        help=(
            "Comma-separated list of top-level JSON fields to retain on each "
            "merged line. Default (empty): pass-through (concat lines verbatim). "
            "Typical use at end of a baseline pipeline: --keep_fields id,meta,text "
            "to strip intermediate trace fields (chunks / raw_text / baseline / "
            "tokens / …) and emit a clean canonical record."
        ),
    )
    mp.add_argument(
        "--marker_suffix", type=str, default="auto",
        help=(
            "Per-shard inclusion filter. 'auto' (default) detects: .done.sr_pa "
            "if any present anywhere in input_dir, else literal .done, else no "
            "filter. 'none' forces no filter (merge every shard). Otherwise pass "
            "the literal suffix (e.g. '.done', '.done.sr_pa', '.done.np', "
            "'.done.orchestrator') to force merging only shards whose "
            "<shard>${marker_suffix} sidecar exists."
        ),
    )

    args = p.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    workers = args.workers if args.workers > 0 else None
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    if not in_dir.is_dir():
        print(f"--input_dir does not exist: {in_dir}", file=sys.stderr)
        return 2

    if args.cmd == "split":
        stats = split_all(in_dir, out_dir, args.shard_size, workers=workers)
    else:
        keep_fields = tuple(
            f.strip() for f in args.keep_fields.split(",") if f.strip()
        ) if args.keep_fields else None
        ms_raw = (args.marker_suffix or "").strip().lower()
        if ms_raw in ("auto", ""):
            marker_suffix = "__auto__"
        elif ms_raw == "none":
            marker_suffix = None
        else:
            marker_suffix = args.marker_suffix.strip()
            if not marker_suffix.startswith("."):
                marker_suffix = "." + marker_suffix
        stats = merge_all(
            in_dir, out_dir, workers=workers,
            keep_fields=keep_fields, marker_suffix=marker_suffix,
        )

    if not stats:
        return 1
    logger.info("%s: %s", args.cmd,
                ", ".join(f"{k}={v}" for k, v in stats.items()))
    return 0 if stats.get("error", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(_main())
