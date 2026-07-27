# Mirrors the V3 NP SFT wire shape used in data/dev_3/np_sft.json
# (see inference_v3.prox_sft.construct_np_sft):
#   system : one-line role declaration
#   user   : `[DOC]\n[NNN] <line>\n...\n[/DOC]` — no `## Input` header,
#            no HINT prefix
# Valid outputs the SFT distribution teaches: one or more
# `remove_lines(N, M)` lines, OR the bare sentinel `skip()`.
# Keep this file byte-identical with the SFT-training side or the deployed
# NP model will go out of distribution.


_SYSTEM_PROMPT = "You are an excellent noise pruning model for pretraining data cleaning."


def build_messages(
    chunk_doc: str,
    thinking_mode: bool = False,
) -> list[dict]:
    del thinking_mode
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": chunk_doc},
    ]
