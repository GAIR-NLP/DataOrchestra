"""Shared response-format parsing for V3 pipelines: the ``## Analysis`` /
``## Result`` splitter used by the drop gate, plus the JSON-object extractor
used by the stage-decision parser."""

from __future__ import annotations

import json
import re
from typing import Optional

from .common import sanitize_json_text, strip_outer_code_fence


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


# ── ## Analysis / ## Result split ──────────────────────────────────────


_RESULT_HEADER_RE = re.compile(
    r"^[ \t]*##[ \t]*Result[ \t]*$", re.MULTILINE | re.IGNORECASE
)
_ANALYSIS_HEADER_RE = re.compile(
    r"^[ \t]*##[ \t]*Analysis[ \t]*$", re.MULTILINE | re.IGNORECASE
)
_RESULT_HEADER_LENIENT_RE = re.compile(
    r"^[ \t]*"
    r"(?:#{1,6}[ \t]*)?"
    r"(?:\*{1,3}|_{1,3})?"
    r"[ \t]*Result[ \t]*"
    r"(?:\*{1,3}|_{1,3})?"
    r"[ \t]*[:：]?[ \t]*"
    r"$",
    re.MULTILINE | re.IGNORECASE,
)
_ANALYSIS_HEADER_LENIENT_RE = re.compile(
    r"^[ \t]*"
    r"(?:#{1,6}[ \t]*)?"
    r"(?:\*{1,3}|_{1,3})?"
    r"[ \t]*Analysis[ \t]*"
    r"(?:\*{1,3}|_{1,3})?"
    r"[ \t]*[:：]?[ \t]*"
    r"$",
    re.MULTILINE | re.IGNORECASE,
)


def split_analysis_result(
    content: str, thinking_mode: bool = False,
) -> tuple[str, str, list[str]]:
    """Returns (analysis, result_body, warnings). Takes the LAST
    ``## Result`` / ``## Analysis`` header so mid-stream drafts don't win."""
    warnings: list[str] = []
    if not content:
        return "", "", ["empty response"]

    content = strip_outer_code_fence(content)
    if not content:
        return "", "", ["empty response"]

    strict_result_matches = list(_RESULT_HEADER_RE.finditer(content))
    if strict_result_matches:
        result_match = strict_result_matches[-1]
    else:
        lenient_result_matches = list(_RESULT_HEADER_LENIENT_RE.finditer(content))
        if not lenient_result_matches:
            if thinking_mode:
                return "", content.strip(), warnings
            warnings.append("`## Result` header not found in response")
            return content.strip(), "", warnings
        result_match = lenient_result_matches[-1]
        matched_text = content[result_match.start():result_match.end()]
        warnings.append(
            f"used lenient `Result` header match (matched {matched_text!r})"
        )

    result_body = content[result_match.end():].strip()

    before_result = content[: result_match.start()]
    strict_analysis_matches = list(_ANALYSIS_HEADER_RE.finditer(before_result))
    if strict_analysis_matches:
        analysis_match = strict_analysis_matches[-1]
    else:
        lenient_analysis_matches = list(
            _ANALYSIS_HEADER_LENIENT_RE.finditer(before_result)
        )
        analysis_match = (
            lenient_analysis_matches[-1] if lenient_analysis_matches else None
        )
        if analysis_match is not None:
            matched_a = before_result[analysis_match.start():analysis_match.end()]
            warnings.append(
                f"used lenient `Analysis` header match (matched {matched_a!r})"
            )

    if analysis_match is not None:
        analysis = before_result[analysis_match.end():].strip()
    elif thinking_mode:
        analysis = ""
    else:
        warnings.append(
            "`## Analysis` header not found; using pre-Result text as analysis"
        )
        analysis = before_result.strip()

    return analysis, result_body, warnings


def extract_json_object(text: str) -> Optional[dict]:
    """Extract a single JSON object from LLM output. Tolerates raw object,
    ```json ...``` fence, leading/trailing prose, and the three most common
    emission bugs (raw control chars, invalid escapes, unescaped inner
    quotes)."""
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    m = _JSON_FENCE_RE.search(text)
    if m:
        fenced = m.group(1)
        try:
            obj = json.loads(fenced)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            try:
                obj = json.loads(sanitize_json_text(fenced))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        sliced = text[start:end + 1]
        try:
            obj = json.loads(sliced)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        try:
            obj = json.loads(sanitize_json_text(sliced))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    return None
