"""inference student — per-unit worker.

Each invocation races peer units on a shared FS for per-output-file
O_EXCL claims under ``--output_dir``. Uses the V3 ``file_claim`` helpers
(heartbeat lock + stale-lock GC + .done marker) shared with the rest of
the V3 pipelines."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import random
import socket
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from ..common import (
    TextChunker,
    compact_and_sort,
    dump_doc_line,
    prepare_pending_docs,
    write_line,
)
from ..file_claim import (
    STALE_LOCK_SEC,
    done_marker,
    heartbeat_lock,
    is_stale_lock,
    iter_input_files,
    lock_path,
    try_claim,
)

from .cli_common import add_shared_args
from .config import StudentConfig
from .llm_router import ClientRouter, build_router
from .pipeline import (
    advance_chunk,
    chunk_targets,
    finalize_doc,
    init_or_resume_doc,
    make_is_doc_done,
)

logger = logging.getLogger(__name__)


async def _process_one_file(
    input_path: str,
    output_path: str,
    router: ClientRouter,
    chunker: TextChunker,
    config: StudentConfig,
) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    total_docs, pending_docs = await asyncio.to_thread(
        prepare_pending_docs, input_path, output_path,
        make_is_doc_done(config.overwrite, config.phase),
    )

    logger.info(
        "[%s] overwrite=%s stage=%s phase=%s total=%d terminal=%d pending=%d",
        os.path.basename(input_path),
        config.overwrite, config.stage, config.phase,
        total_docs, total_docs - len(pending_docs), len(pending_docs),
    )
    if not pending_docs:
        await asyncio.to_thread(compact_and_sort, output_path)
        return

    write_lock = asyncio.Lock()

    with open(output_path, "a", encoding="utf-8") as fout:

        async def _persist(doc_record: dict) -> None:
            line = await asyncio.to_thread(dump_doc_line, doc_record)
            async with write_lock:
                await asyncio.to_thread(write_line, fout, line)

        async def _finalize(doc_state: dict) -> None:
            doc_record = doc_state["doc_record"]
            finalize_doc(doc_record)
            try:
                await asyncio.shield(_persist(doc_record))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.exception(
                    "doc %s persist failed: %s",
                    str(doc_record.get("id", ""))[:16], e,
                )

        async def _process_chunk(chunk: dict, doc_state: dict) -> None:
            try:
                await advance_chunk(chunk, router, config)
            except Exception as e:
                doc_id = str(doc_state["doc_record"].get("id", ""))[:16]
                logger.exception(
                    "student task failed for doc %s: %s", doc_id, e,
                )
                doc_state["doc_record"]["doc_error"] = f"chunk task: {e}"
            should_finalize = False
            async with doc_state["lock"]:
                doc_state["remaining"] -= 1
                if doc_state["remaining"] == 0:
                    should_finalize = True
            if should_finalize:
                await _finalize(doc_state)

        tasks: list[asyncio.Task] = []
        for input_idx, doc, existing in pending_docs:
            if config.phase in ("np", "sr_pa", "tools"):
                # These phases require plans from a prior phase. Input doc
                # already carries chunks; skip the chunker entirely — re-
                # chunking doc.text would drift chunk boundaries (esp. if
                # a prior finalize had overwritten doc.text to the partial
                # cleaned-chunks join). init_or_resume_doc adopts chunks.
                chunks_text: list[str] = []
            else:
                chunks_text = await asyncio.to_thread(
                    chunker.split_into_chunks, doc.get("text") or "",
                )
            doc_record = await asyncio.to_thread(
                init_or_resume_doc,
                input_idx, doc, existing, chunks_text,
                config.overwrite, config.stage, config.phase,
            )
            targets = chunk_targets(doc_record, config.overwrite, config.phase)
            if not targets:
                await _finalize({"doc_record": doc_record})
                continue
            doc_state = {
                "doc_record": doc_record,
                "remaining": len(targets),
                "lock": asyncio.Lock(),
            }
            for chunk in targets:
                tasks.append(
                    asyncio.create_task(_process_chunk(chunk, doc_state))
                )

        if tasks:
            await asyncio.gather(*tasks)

    await asyncio.to_thread(compact_and_sort, output_path)


async def _claim_loop(
    input_dir: Path,
    output_dir: Path,
    router: ClientRouter,
    chunker: TextChunker,
    config: StudentConfig,
    unit_tag: str,
) -> None:
    files = list(iter_input_files(input_dir))
    if not files:
        logger.warning("no .jsonl under %s", input_dir)
        return

    rng = random.Random(f"{unit_tag}|{os.getpid()}|{time.time_ns()}")
    rng.shuffle(files)

    logger.info("[%s] %d input file(s) under %s", unit_tag, len(files), input_dir)

    processed = 0
    skipped = 0
    failed = 0
    for src in files:
        rel = src.relative_to(input_dir)
        out = output_dir / rel
        # Phase-suffixed done marker — allows in-place INPUT=OUTPUT runs
        # across phases (each phase only "sees" its own marker).
        if done_marker(out, phase=config.phase).exists():
            skipped += 1
            continue

        out.parent.mkdir(parents=True, exist_ok=True)

        lp = lock_path(out)
        if lp.exists() and is_stale_lock(lp, STALE_LOCK_SEC):
            logger.info(
                "[%s] pruning stale lock (>%.0fs since last heartbeat) on %s",
                unit_tag, STALE_LOCK_SEC, rel,
            )
            try:
                lp.unlink()
            except OSError:
                pass

        if not await asyncio.to_thread(
            try_claim, out, f"{unit_tag}\n{os.getpid()}\n",
        ):
            skipped += 1
            continue

        logger.info("[%s] claim %s", unit_tag, rel)
        t0 = time.time()
        hb_task = asyncio.create_task(heartbeat_lock(lp))
        try:
            try:
                await _process_one_file(
                    input_path=str(src),
                    output_path=str(out),
                    router=router,
                    chunker=chunker,
                    config=config,
                )
            except Exception as e:
                logger.exception("[%s] %s failed: %s", unit_tag, rel, e)
                failed += 1
                continue
        finally:
            hb_task.cancel()
            try:
                await hb_task
            except asyncio.CancelledError:
                pass

        marker = done_marker(out, phase=config.phase)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(f"{unit_tag}\n{os.getpid()}\n")
        lp.unlink(missing_ok=True)

        processed += 1
        logger.info(
            "[%s] done %s in %.1fs (processed=%d skipped=%d failed=%d)",
            unit_tag, rel, time.time() - t0, processed, skipped, failed,
        )

    logger.info(
        "[%s] loop exit. processed=%d skipped=%d failed=%d",
        unit_tag, processed, skipped, failed,
    )


async def run_unit(
    input_dir: Path,
    output_dir: Path,
    config: StudentConfig,
    unit_tag: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    chunker = TextChunker(
        chunk_size=config.chunk_size,
        tokenizer_path=config.chunk_tokenizer,
    )
    async with build_router(config) as router:
        await _claim_loop(input_dir, output_dir, router, chunker, config, unit_tag)

    logger.info("[%s] unit complete", unit_tag)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "inference student — per-unit worker. Each invocation races "
            "peer units on a shared FS for per-output-file O_EXCL claims."
        ),
    )
    p.add_argument("--input_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument(
        "--unit_id", type=str, default="",
        help="Optional log tag (default: <hostname>).",
    )
    # Distributed-only: layer per-role sampling overrides on top of direct
    # endpoint flags. Intentionally NOT exposed on runner.py.
    p.add_argument(
        "--sampling_overrides_path", type=str, default="",
        help=(
            "Optional JSON file with per-role 'sampling' blocks ONLY "
            "(endpoint fields are ignored). Pair with the direct endpoint "
            "flags to override sampling per role; mutually exclusive with "
            "--role_config_path."
        ),
    )
    add_shared_args(p)
    return p


_DRIVER_ONLY = frozenset({"input_dir", "output_dir", "unit_id"})


def _parse_args() -> tuple[argparse.Namespace, StudentConfig]:
    args = _build_arg_parser().parse_args()
    cfg_kwargs = {k: v for k, v in vars(args).items() if k not in _DRIVER_ONLY}
    cfg_kwargs.setdefault("input_path", "")
    cfg_kwargs.setdefault("output_path", "")
    return args, StudentConfig(**cfg_kwargs)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    args, config = _parse_args()
    unit_tag = args.unit_id or socket.gethostname()

    in_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    if not in_dir.is_dir():
        raise SystemExit(f"--input_dir does not exist: {in_dir}")

    asyncio.run(run_unit(in_dir, out_dir, config, unit_tag))


if __name__ == "__main__":
    main()
