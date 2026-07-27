"""Orchestrator-hint user-content shape — byte-anchored to SFT.

The NP tool model was SFT-trained on a strict user-message shape:
- when there is an orchestrator hint, the user content opens with
  ``## Orchestrator Hint\\n...\\n[HINT]\\n<hint>\\n[/HINT]\\n\\n## Input\\n<doc>``;
- when there is no hint, the user content reduces to just ``## Input\\n<doc>``.

Any drift here puts the SFT-trained tool model out of distribution, so this
file MUST stay byte-identical to inference_v2/prompt_utils.py (and to the
construct_np_sft._HINT_PREFIX it was trained against).
"""

from __future__ import annotations


def build_orchestrator_hint_prefix(role_clause: str) -> str:
    """Build the ``## Orchestrator Hint`` header for a tool-prompt user message.

    ``role_clause`` is the trailing phrase describing what the tool should
    pay attention to (no leading space, no trailing period — both are baked
    into the template). For NP it is ``"when deciding which lines, if any,
    to prune"`` so the output matches construct_np_sft._HINT_PREFIX byte-for-byte.
    """
    return (
        "## Orchestrator Hint\n"
        "A data-processing orchestrator has already reviewed this chunk and provided "
        "the following hint to focus your attention. Pay particular attention to it "
        f"{role_clause}.\n\n"
    )


def build_hinted_user_content(
    chunk_doc: str, hint: str | None, hint_prefix: str,
) -> str:
    """Assemble the user-message content for a hint-aware tool prompt.

    Matches construct_np_sft._build_user_content's truthiness check: a falsy
    hint (None / empty string) drops the hint section entirely so the user
    message reduces to ``## Input\\n{chunk_doc}`` — same shape SFT sees on
    its no-hint-half samples.
    """
    body = f"## Input\n{chunk_doc}"
    if hint:
        return f"{hint_prefix}[HINT]\n{hint.strip()}\n[/HINT]\n\n{body}"
    return body
