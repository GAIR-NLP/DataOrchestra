# Byte-identical to the V3 orchestrator SFT distribution emitted by
# inference_v3.plan_evolution.construct_orchestrator_sft:
#   system : one-line role declaration
#   user   : `[DOC]\n<raw_chunk>\n[/DOC]`
# The trained orchestrator's output is the canonical plan JSON
# (`decision` + 3 stage objects with `enabled` / `instruction`).
# Keep this file in sync with construct_orchestrator_sft.py or the
# deployed orchestrator will go out of distribution.


_SYSTEM_PROMPT = "You are an excellent orchestrator for pretraining data cleaning."


def build_messages(
    chunk_doc: str,
    thinking_mode: bool = False,
) -> list[dict]:
    del thinking_mode
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": chunk_doc},
    ]
