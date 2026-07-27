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
from .config import DecisionGenConfig
from .llm_router import ClientRouter, build_router
from .pipeline import advance_chunk, is_chunk_done, new_chunk_record

logger = logging.getLogger(__name__)


def _make_is_doc_done(overwrite: bool):
    def _fn(doc: dict) -> bool:
        if overwrite:
            return False
        chunks = doc.get("chunks") or []
        if not chunks:
            return False
        for c in chunks:
            if not is_chunk_done(c):
                return False
        return True
    return _fn


def _init_or_resume_doc(
    input_idx: int,
    doc: dict,
    existing: dict | None,
    chunker: TextChunker,
) -> dict:
    if existing is not None:
        existing["input_idx"] = input_idx
        return existing
    chunks_text = chunker.split_into_chunks(doc["text"])
    return {
        "id": doc["id"],
        "input_idx": input_idx,
        "meta": doc.get("meta", {}),
        "raw_text": doc["text"],
        "num_chunks": len(chunks_text),
        "chunks": [new_chunk_record(i, c) for i, c in enumerate(chunks_text)],
    }


def _chunk_targets(doc_record: dict, overwrite: bool) -> list[dict]:
    chunks = doc_record["chunks"]
    if overwrite:
        return list(chunks)
    return [c for c in chunks if not is_chunk_done(c)]


async def run_one_file(
    input_path: str,
    output_path: str,
    router: ClientRouter,
    chunker: TextChunker,
    config: DecisionGenConfig,
    show_pbar: bool = True,
) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    is_done = _make_is_doc_done(config.overwrite)
    total, pending_docs = await asyncio.to_thread(
        prepare_pending_docs, input_path, output_path, is_done,
    )
    logger.info(
        "[%s] overwrite=%s total=%d terminal=%d pending=%d",
        os.path.basename(input_path),
        config.overwrite,
        total, total - len(pending_docs), len(pending_docs),
    )
    if not pending_docs:
        await asyncio.to_thread(compact_and_sort, output_path)
        return

    write_lock = asyncio.Lock()
    pbar = tqdm(total=len(pending_docs), desc="decision") if show_pbar else None

    try:
        with open(output_path, "a", encoding="utf-8") as fout:

            async def _persist(doc_record: dict) -> None:
                line = await asyncio.to_thread(dump_doc_line, doc_record)
                async with write_lock:
                    await asyncio.to_thread(write_line, fout, line)

            async def _finalize(doc_state: dict) -> None:
                doc_record = doc_state["doc_record"]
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
                    await advance_chunk(
                        chunk, router, config, config.overwrite,
                    )
                except Exception as e:
                    doc_id = str(doc_state["doc_record"].get("id", ""))[:16]
                    logger.exception(
                        "decision task failed for doc %s: %s", doc_id, e,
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
                doc_record = await asyncio.to_thread(
                    _init_or_resume_doc, input_idx, doc, existing, chunker,
                )
                targets = _chunk_targets(doc_record, config.overwrite)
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


async def run(config: DecisionGenConfig) -> None:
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
            "inference decision_generation — single-file driver. One "
            "teacher call per chunk produces a (decision, NP/SR/PA bools) "
            "record."
        ),
    )
    p.add_argument("--input_path", type=str, required=True)
    p.add_argument("--output_path", type=str, required=True)
    add_shared_args(p)
    return p


def parse_args() -> DecisionGenConfig:
    args = _build_arg_parser().parse_args()
    return DecisionGenConfig(**vars(args))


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
