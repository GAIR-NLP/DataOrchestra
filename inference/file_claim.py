"""File-level claim primitives for inference distributed workers.

Workers race for per-output-file claims under a shared FS:
    output.lock   present  -> someone is processing this file
    output.done   present  -> someone finished it; skip
    (no lock, no done)     -> up for grabs

Owners refresh the lock's mtime every HEARTBEAT_INTERVAL_SEC seconds; locks
older than STALE_LOCK_SEC are treated as dead leftovers and lazy-GC'd."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

HEARTBEAT_INTERVAL_SEC = float(os.environ.get("HEARTBEAT_INTERVAL_SEC", "60"))
STALE_LOCK_SEC = float(os.environ.get("STALE_LOCK_SEC", "300"))


def lock_path(output_path: Path) -> Path:
    return Path(str(output_path) + ".lock")


def done_marker(output_path: Path, phase: str | None = None) -> Path:
    """Sidecar that marks ``output_path`` as terminal-for-this-phase.

    Without ``phase``: ``<output_path>.done`` (single-stage pipelines).
    With ``phase``:    ``<output_path>.done.<phase>`` — different phases
    share the same OUTPUT_DIR safely; each phase's worker only sees its
    own done marker, so an earlier phase's marker doesn't make a later
    phase skip the file. Used by multi-phase pipelines (e.g. student
    ``--phase=orchestrator/np/sr_pa``) to enable in-place INPUT=OUTPUT.
    """
    if phase:
        return Path(f"{output_path}.done.{phase}")
    return Path(str(output_path) + ".done")


def try_claim(output_path: Path, payload: str | None = None) -> bool:
    lock = lock_path(output_path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        text = payload if payload is not None else f"{os.getpid()}\n"
        os.write(fd, text.encode("utf-8"))
    finally:
        os.close(fd)
    return True


def _unlink_all_matching(root: Path, pattern: str) -> int:
    count = 0
    for p in root.rglob(pattern):
        try:
            p.unlink()
            count += 1
        except OSError:
            pass
    return count


def clear_stale_locks(output_dir: Path) -> int:
    return _unlink_all_matching(output_dir, "*.lock")


def clear_done_markers(output_dir: Path) -> int:
    # Match both legacy ``*.done`` and phase-suffixed ``*.done.<phase>``.
    return _unlink_all_matching(output_dir, "*.done*")


async def heartbeat_lock(
    lock: Path, interval_sec: float = HEARTBEAT_INTERVAL_SEC,
) -> None:
    lock_s = str(lock)
    while True:
        try:
            await asyncio.sleep(interval_sec)
        except asyncio.CancelledError:
            return
        try:
            os.utime(lock_s, None)
        except FileNotFoundError:
            return
        except OSError as e:
            logger.debug("heartbeat utime(%s) failed: %s", lock_s, e)


def is_stale_lock(lock: Path, max_age_sec: float = STALE_LOCK_SEC) -> bool:
    try:
        age = time.time() - lock.stat().st_mtime
    except FileNotFoundError:
        return False
    except OSError:
        return False
    return age > max_age_sec


def prune_stale_locks(
    output_dir: Path, max_age_sec: float = STALE_LOCK_SEC,
) -> int:
    count = 0
    for p in output_dir.rglob("*.lock"):
        if is_stale_lock(p, max_age_sec):
            try:
                p.unlink()
                count += 1
            except OSError:
                pass
    return count


def iter_input_files(input_dir: Path, suffix: str = ".jsonl") -> Iterator[Path]:
    skip = (".lock", ".done", ".partial")
    for p in sorted(input_dir.rglob(f"*{suffix}")):
        if not p.is_file():
            continue
        if any(p.name.endswith(s) for s in skip):
            continue
        yield p


def _main() -> int:
    import argparse

    p = argparse.ArgumentParser(
        description=(
            "inference file_claim maintenance CLI. Sidecar files live "
            "next to each output .jsonl: <out>.lock and <out>.done."
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prune = sub.add_parser("prune-stale")
    p_prune.add_argument("--output_dir", type=str, required=True)
    p_prune.add_argument("--max_age_sec", type=float, default=STALE_LOCK_SEC)

    p_clear = sub.add_parser("clear-locks")
    p_clear.add_argument("--output_dir", type=str, required=True)

    p_clear_done = sub.add_parser("clear-done")
    p_clear_done.add_argument("--output_dir", type=str, required=True)

    args = p.parse_args()
    out = Path(args.output_dir)
    if not out.is_dir():
        print(f"output_dir does not exist: {out}")
        return 2

    if args.cmd == "prune-stale":
        n = prune_stale_locks(out, args.max_age_sec)
        print(f"pruned {n} stale lock(s) older than {args.max_age_sec}s")
    elif args.cmd == "clear-locks":
        n = clear_stale_locks(out)
        print(f"cleared {n} lock(s)")
    elif args.cmd == "clear-done":
        n = clear_done_markers(out)
        print(f"cleared {n} done marker(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
