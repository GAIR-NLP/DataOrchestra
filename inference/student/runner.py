"""inference student — single-file driver.

Reads raw-doc JSONL (each line: ``{id, meta, text}``), chunks every doc
via the V3 TextChunker, runs the orchestrator → NP / SR / PA pipeline on
each chunk, and writes one output doc per input doc with a `chunks`
array of per-chunk records (see ``pipeline.py`` for the chunk schema).
Raw chunk texts are re-derived from the input on resume — they are NOT
persisted in the output."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from tqdm import tqdm

from ..common import (
    TextChunker,
    compact_and_sort,
    dump_doc_line,
    prepare_pending_docs,
    write_line,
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


async def run_one_file(
    input_path: str,
    output_path: str,
    router: ClientRouter,
    chunker: TextChunker,
    config: StudentConfig,
    show_pbar: bool = True,
) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    total, pending_docs = await asyncio.to_thread(
        prepare_pending_docs, input_path, output_path,
        make_is_doc_done(config.overwrite, config.phase),
    )
    logger.info(
        "[%s] overwrite=%s stage=%s phase=%s total=%d terminal=%d pending=%d",
        os.path.basename(input_path),
        config.overwrite, config.stage, config.phase,
        total, total - len(pending_docs), len(pending_docs),
    )
    if not pending_docs:
        await asyncio.to_thread(compact_and_sort, output_path)
        return

    write_lock = asyncio.Lock()
    pbar = tqdm(total=len(pending_docs), desc="student") if show_pbar else None

    try:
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
                if pbar is not None:
                    pbar.update(1)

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
                    # These phases require plans from a prior phase. Input
                    # doc already carries chunks; skip the chunker — re-
                    # chunking doc.text would drift chunk boundaries.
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
    finally:
        if pbar is not None:
            pbar.close()

    await asyncio.to_thread(compact_and_sort, output_path)


async def run(config: StudentConfig) -> None:
    chunker = TextChunker(
        chunk_size=config.chunk_size,
        tokenizer_path=config.chunk_tokenizer,
    )
    async with build_router(config) as router:
        await run_one_file(
            config.input_path, config.output_path,
            router, chunker, config,
            show_pbar=True,
        )
    logger.info("Output ready at %s", config.output_path)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "inference student — single-file driver. Consumes a raw-doc "
            "JSONL (id/meta/text), chunks each doc with the V3 TextChunker, "
            "and writes orchestrator → NP / SR / PA records per chunk."
        ),
    )
    p.add_argument("--input_path", type=str, required=True)
    p.add_argument("--output_path", type=str, required=True)
    add_shared_args(p)
    return p


def parse_args() -> StudentConfig:
    args = _build_arg_parser().parse_args()
    return StudentConfig(**vars(args))


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
