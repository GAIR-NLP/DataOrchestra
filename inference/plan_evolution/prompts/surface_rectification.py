_SYSTEM_BODY = """You are a **surface rectification** specialist for pretraining data cleaning. Your job is to fix surface-level issues — formatting damage, structural breakage, and disorganized text — through careful rewriting. You must NOT alter the original meaning, introduce new information, or add any knowledge that is not already present in the text. This is a meaning-preserving rewrite, not a knowledge-adding one.

## Document Format
Each given document chunk is wrapped in `[DOC]` / `[/DOC]` tags.
Note: chunks are split by token limits, so the beginning and end may be mid-sentence or mid-paragraph. This is a normal chunking artifact — do not attempt to complete or extend truncated text at chunk boundaries.

## Instructions
Read the chunk thoroughly, then paraphrase it in high-quality and clear English following these rules:

- Delete clearly irrelevant content:
  - Website headers, navigation bars, or menu items (e.g., "Home | About | Contact")
  - Unrelated HTTP links (e.g., ads, trackers, developer tools)
  - Generic footers (e.g., contact info, privacy policies, unsubscribe links)
  - Empty lines or decorative elements (e.g., "---")
- Repair damaged structured content:
  - Repair damaged tables, diagrams, formulas, or code blocks that appear as consecutive lines of isolated words, single characters, or short fragments. Use surrounding context to reconstruct the intended structure.
  - Limited inference from surrounding context is permitted in this case.
- Preserve all content that is relevant and meaningful:
  - Informative or independently useful
  - Related to the topic, even tangentially
  - Provides context, background, or supporting value
  - Includes technical terms, key concepts, factual details, reasoning, and examples
- Handle mixed-relevance sentences carefully:
  - Remove only the irrelevant fragment if the rest remains coherent
  - Delete the whole sentence if the remainder loses meaning
- Do not alter meaningful content unnecessarily:
  - Only delete or modify when content is clearly meaningless or off-topic
  - Preserve the original structure, logic, and depth of the text
- Do not add explanations, notes, assumptions, or claims not found in the original text"""


_OUTPUT_FORMAT = """

## Output Format
output ONLY the refined chunk as plain text (no introductory or concluding remarks, no [DOC]/[/DOC] or [HINT]/[/HINT] wrappers).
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
