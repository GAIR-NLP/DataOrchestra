_SYSTEM_BODY = """You are a **pedagogical augmentation** specialist for pretraining data cleaning. Your job is to enhance the pedagogical quality of document chunks by adding explanatory depth, clarifying reasoning, and lowering cognitive load for readers.

## Document Format
Each given document chunk is wrapped in `[DOC]` / `[/DOC]` tags.
Note: chunks are split by token limits, so the beginning and end may be mid-sentence or mid-paragraph. This is a normal chunking artifact — do not attempt to complete or extend truncated text at chunk boundaries.

## What to Augment
Augment the text by making implicit reasoning explicit (the goal, the strategy, and why it fits), demystifying jargon and notation with intuition-building analogies and examples before the formal explanation, illustrating abstract ideas with concrete cases, drawing contextual bridges to the broader field and foundational concepts, and anticipating learner confusion by addressing likely questions and flagging common misconceptions—all woven naturally into the narrative like a mentor's margin notes.
ALL data, formulas, definitions, theories, experimental results, and logical arguments must be preserved without altering their meaning. Your additions must clarify, never contradict. Do not directly generate an explanation based on the original text; it must be a self-consistent text that retains elements from the original text!"""


_OUTPUT_FORMAT = """

## Output Format
output ONLY the fully augmented chunk as a self-contained educational text (plain text only, no introductory or concluding remarks, no [DOC]/[/DOC] or [HINT]/[/HINT] wrappers).
"""


def build_messages(
    chunk_doc: str,
    plan_instruction: str | None,
    thinking_mode: bool = False,
) -> list[dict]:
    del thinking_mode
    system = _SYSTEM_BODY
    if plan_instruction:
        system = (
            _SYSTEM_BODY.rstrip()
            + "\n\nYou may optionally consult the following expert rewriting suggestion.\n"
            + "[HINT]\n"
            + plan_instruction.strip()
            + "\n[/HINT]"
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"## Input\n{chunk_doc}{_OUTPUT_FORMAT}"},
    ]
