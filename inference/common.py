"""Standalone infrastructure for inference. Mirrors inference_v2/common.py
but is intentionally trimmed to what V3 pipelines need: TextChunker,
LLMClient, JSONL streaming primitives, doc-level resume helpers, and the
JSON sanitisation pass used by the single-shot decision parser."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
from dataclasses import dataclass, field
from typing import Callable, List

import httpx
import openai
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


class TextChunker:
    def __init__(self, chunk_size: int = 1024, tokenizer_path: str = "Qwen/Qwen3-8B"):
        self.chunk_size = chunk_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, trust_remote_code=True
        )

    def split_into_chunks(self, text: str) -> List[str]:
        text = normalize_blank_lines(text)
        paragraphs = text.split("\n\n")
        chunks: list[str] = []
        current_parts: list[str] = []
        current_tokens = 0

        for para in paragraphs:
            if not para:
                continue
            para_tokens = self._count_tokens(para)

            if para_tokens > self.chunk_size + 1024:
                if current_parts:
                    chunks.append("\n\n".join(current_parts))
                    current_parts, current_tokens = [], 0
                self._split_long_paragraph(para, chunks)
                continue

            if current_tokens + para_tokens > self.chunk_size and current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = [para]
                current_tokens = para_tokens
            else:
                current_parts.append(para)
                current_tokens += para_tokens

        if current_parts:
            chunks.append("\n\n".join(current_parts))
        return chunks

    def _split_long_paragraph(self, para: str, out: list[str]) -> None:
        lines = para.split("\n")
        current_parts: list[str] = []
        current_tokens = 0

        for line in lines:
            if not line:
                continue
            line_tokens = self._count_tokens(line)

            if line_tokens > self.chunk_size:
                if current_parts:
                    out.append("\n\n".join(current_parts))
                    current_parts, current_tokens = [], 0
                for chunk_text in self._split_by_tokens(line):
                    out.append(chunk_text)
            elif current_tokens + line_tokens > self.chunk_size and current_parts:
                out.append("\n\n".join(current_parts))
                current_parts = [line]
                current_tokens = line_tokens
            else:
                current_parts.append(line)
                current_tokens += line_tokens

        if current_parts:
            out.append("\n\n".join(current_parts))

    def _split_by_tokens(self, text: str) -> List[str]:
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        chunks: list[str] = []
        for i in range(0, len(tokens), self.chunk_size):
            chunk_tokens = tokens[i : i + self.chunk_size]
            chunks.append(
                self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            )
        return chunks

    def _count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))


_BLANK_LINE_RUN_RE = re.compile(r"\n{3,}")


def normalize_blank_lines(text: str) -> str:
    return _BLANK_LINE_RUN_RE.sub("\n\n", text)


def wrap_doc(text: str) -> str:
    """Uppercase ``[DOC]`` wrapper — V3 standardises on uppercase across all
    roles, matching the V2 wire format and the V3 NP SFT distribution."""
    return f"[DOC]\n{text}\n[/DOC]"


def unwrap_doc(wrapped: str) -> str:
    """Remove ``[DOC]`` / ``[/DOC]`` wrapper if present. Tolerates the
    transient lowercase ``[doc]`` form so resume / re-parse paths that hit
    older outputs still round-trip."""
    text = wrapped.strip()
    for opener in ("[DOC]", "[doc]"):
        if text.startswith(opener):
            text = text[len(opener):].lstrip("\n")
            break
    for closer in ("[/DOC]", "[/doc]"):
        if text.endswith(closer):
            text = text[:-len(closer)].rstrip("\n")
            break
    return text


def add_line_numbers(text: str) -> str:
    """Add ``[NNN] `` line-number prefix to every line (space after the
    closing bracket). Matches the format the V2 SFT-trained NP model
    expects."""
    lines = text.split("\n")
    return "\n".join(f"[{i:03d}] {line}" for i, line in enumerate(lines))


def strip_line_numbers(text: str) -> str:
    """Remove ``[NNN] `` prefixes added by ``add_line_numbers``. Tolerates
    the legacy no-space ``[NNN]`` form so older outputs still round-trip."""
    return re.sub(r"^\[\d{3,}\] ?", "", text, flags=re.MULTILINE)


def _strip_single_line_number(line: str) -> str:
    m = re.match(r"^\[\d{3,}\] ", line)
    return line[m.end():] if m else line


@dataclass
class Operation:
    func: str   # "remove_lines"
    args: dict  # {"line_start": int, "line_end": int}


@dataclass
class ApplyResult:
    text: str                              # re-numbered text
    operations: list[dict]
    warnings: list[str] = field(default_factory=list)


def apply_noise_pruning_ops(
    numbered_text: str, operations: list[Operation]
) -> ApplyResult:
    """Apply remove_lines ops bottom-up; out-of-range clamps and overlaps
    truncate with a warning. Output is re-numbered from zero (call
    ``strip_line_numbers`` at the call site if you want raw text)."""
    lines = numbered_text.split("\n")
    raw_lines = [_strip_single_line_number(l) for l in lines]
    total = len(raw_lines)
    warnings: list[str] = []

    range_ops: list[Operation] = []
    for op in operations:
        if op.func == "remove_lines":
            range_ops.append(op)
        else:
            warnings.append(f"Unknown op dropped: {op.func}")

    if total == 0:
        return ApplyResult(text="", operations=[], warnings=warnings)

    range_ops.sort(key=lambda op: op.args.get("line_start", 0), reverse=True)
    modified_above: int | None = None
    applied_ops: list[dict] = []
    for op in range_ops:
        raw_ls = op.args.get("line_start", 0)
        raw_le = op.args.get("line_end", raw_ls)
        ls = max(0, min(raw_ls, total - 1))
        le = max(ls, min(raw_le, total - 1))
        if (ls, le) != (raw_ls, raw_le):
            warnings.append(
                f"remove_lines({raw_ls}, {raw_le}): out of range for "
                f"{total}-line chunk, clamped to ({ls}, {le})"
            )

        if modified_above is not None and le >= modified_above:
            truncated_le = modified_above - 1
            if truncated_le < ls:
                warnings.append(
                    f"remove_lines({ls}, {le}): fully contained in an "
                    f"already-removed range, skipped"
                )
                continue
            warnings.append(
                f"remove_lines({ls}, {le}): tail overlaps an already-removed "
                f"range, truncated to ({ls}, {truncated_le})"
            )
            le = truncated_le

        del raw_lines[ls : le + 1]
        modified_above = ls
        applied_ops.append({
            "func": op.func,
            "args": {"line_start": ls, "line_end": le},
        })

    result_text = "\n".join(
        f"[{i:03d}] {line}" for i, line in enumerate(raw_lines)
    )
    applied_ops.reverse()
    return ApplyResult(
        text=result_text, operations=applied_ops, warnings=warnings
    )


REMOVE_LINES_RE = re.compile(
    r"remove_lines\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)"
)


def strip_outer_code_fence(text: str | None) -> str:
    s = (text or "").strip()
    if not s.startswith("```"):
        return s
    first_newline = s.find("\n")
    if first_newline != -1:
        s = s[first_newline + 1:]
    else:
        s = s[3:]
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()


_JSON_VALID_ESCAPE_CHARS = set('"\\/bfnrt')
_HEX_DIGITS = set("0123456789abcdefABCDEF")
_JSON_STRUCTURAL_AFTER_STRING = set(",}]:")
_JSON_WHITESPACE = set(" \t\r\n")


def _next_nonspace(text: str, i: int, n: int) -> str | None:
    while i < n and text[i] in _JSON_WHITESPACE:
        i += 1
    return text[i] if i < n else None


def sanitize_json_text(text: str) -> str:
    """Fix the three most common LLM JSON-emission bugs: raw control chars,
    invalid \\X escapes, and unescaped inner double quotes."""
    out: list[str] = []
    in_string = False
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if not in_string:
            if c == '"':
                in_string = True
            out.append(c)
            i += 1
            continue
        if c == '"':
            nxt = _next_nonspace(text, i + 1, n)
            if nxt is None or nxt in _JSON_STRUCTURAL_AFTER_STRING:
                in_string = False
                out.append(c)
            else:
                out.append('\\"')
            i += 1
            continue
        if c == "\\":
            if i + 1 >= n:
                out.append("\\\\")
                i += 1
                continue
            nxt = text[i + 1]
            if nxt in _JSON_VALID_ESCAPE_CHARS:
                out.append(c)
                out.append(nxt)
                i += 2
                continue
            if nxt == "u":
                if i + 5 < n and all(
                    ch in _HEX_DIGITS for ch in text[i + 2:i + 6]
                ):
                    out.append(text[i:i + 6])
                    i += 6
                    continue
            out.append("\\\\")
            i += 1
            continue
        if ord(c) < 0x20:
            out.append(f"\\u{ord(c):04x}")
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


_STANDARD_PARAMS = frozenset({
    "top_p", "presence_penalty", "frequency_penalty",
    "stop", "n", "seed", "logprobs", "top_logprobs",
    "response_format", "stream",
})


@dataclass
class LLMResponse:
    content: str | None = None
    thinking_content: str | None = None
    tool_calls: list[dict] | None = None
    input_tokens: int = 0
    output_tokens: int = 0


_GPT_OSS_ANALYSIS_OPEN = "<|channel|>analysis<|message|>"
_GPT_OSS_FINAL_OPEN = "<|channel|>final<|message|>"
_RETRY_MAX_DELAY = 30.0


def _split_gpt_oss_harmony(content: str) -> tuple[str | None, str]:
    final_idx = content.rfind(_GPT_OSS_FINAL_OPEN)
    if final_idx >= 0:
        before_final = content[:final_idx]
        final_body = content[final_idx + len(_GPT_OSS_FINAL_OPEN):]
        analysis_idx = before_final.rfind(_GPT_OSS_ANALYSIS_OPEN)
        if analysis_idx >= 0:
            thinking_raw = before_final[analysis_idx + len(_GPT_OSS_ANALYSIS_OPEN):]
        else:
            thinking_raw = before_final
        thinking = re.sub(r"<\|end\|>[\s\S]*$", "", thinking_raw).strip() or None
        final = re.sub(r"<\|(return|end)\|>\s*$", "", final_body).strip()
        return thinking, final
    analysis_idx = content.find(_GPT_OSS_ANALYSIS_OPEN)
    if analysis_idx >= 0:
        partial = content[analysis_idx + len(_GPT_OSS_ANALYSIS_OPEN):]
        partial = re.sub(r"<\|end\|>[\s\S]*$", "", partial).strip() or None
        return partial, ""
    return None, content


class LLMClient:
    def __init__(self, api_key: str, base_url: str, model_name: str,
                 max_concurrent: int = 64,
                 max_retries: int = 3, retry_base_delay: float = 1.0,
                 request_timeout: float = 1800.0):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.max_concurrent = max_concurrent
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.request_timeout = request_timeout
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._http_client = httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=max_concurrent,
                max_keepalive_connections=max_concurrent,
                keepalive_expiry=30.0,
            ),
            timeout=request_timeout,
        )
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=request_timeout,
            max_retries=0,
            http_client=self._http_client,
        )
        logger.info(
            "LLMClient init: endpoint=%s model=%s req_cap=%d timeout=%.0fs",
            self.base_url, self.model_name, self.max_concurrent,
            self.request_timeout,
        )

    async def close(self):
        await self._client.close()

    async def chat(
        self,
        messages: list[dict],
        temperature: float = 1.0,
        max_tokens: int = 2048,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> LLMResponse:
        standard: dict = {}
        extra_body: dict = {}
        for k, v in kwargs.items():
            if k in _STANDARD_PARAMS:
                standard[k] = v
            else:
                extra_body[k] = v

        create_kwargs: dict = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **standard,
        }
        if tools:
            create_kwargs["tools"] = tools
        if extra_body:
            create_kwargs["extra_body"] = extra_body

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            response = None
            async with self._semaphore:
                try:
                    response = await self._client.chat.completions.create(
                        **create_kwargs
                    )
                except openai.APIStatusError as e:
                    if e.status_code >= 500 or e.status_code == 429:
                        last_error = e
                        logger.warning(
                            "API error %d (attempt %d/%d): %s",
                            e.status_code, attempt + 1, self.max_retries + 1,
                            str(e)[:200],
                        )
                    else:
                        raise
                except (openai.APIConnectionError, openai.APITimeoutError) as e:
                    last_error = e
                    logger.warning(
                        "Request error (attempt %d/%d): %s",
                        attempt + 1, self.max_retries + 1, e,
                    )

            if response is not None:
                return self._parse_response(response)

            if attempt < self.max_retries:
                base = min(self.retry_base_delay * (2 ** attempt), _RETRY_MAX_DELAY)
                delay = base * random.uniform(0.8, 1.2)
                await asyncio.sleep(delay)

        raise RuntimeError(
            f"All {self.max_retries + 1} attempts failed. Last error: {last_error}"
        )

    @staticmethod
    def _parse_response(response: openai.types.chat.ChatCompletion) -> LLMResponse:
        choice = response.choices[0]
        message = choice.message
        usage = response.usage

        content = message.content or ""
        thinking_content = None

        tool_calls = None
        if message.tool_calls:
            tool_calls = []
            for tc in message.tool_calls:
                args_str = tc.function.arguments or "{}"
                try:
                    args = json.loads(args_str)
                except (json.JSONDecodeError, TypeError):
                    args = {"_raw": args_str}
                tool_calls.append({
                    "name": tc.function.name or "",
                    "arguments": args,
                })

        if hasattr(message, "reasoning_content") and message.reasoning_content:
            thinking_content = message.reasoning_content
            if not (content or "").strip():
                content = message.reasoning_content
        elif "<|channel|>" in content:
            thinking_content, content = _split_gpt_oss_harmony(content)
        else:
            think_match = re.match(r"<think>([\s\S]*?)</think>\s*", content)
            if think_match:
                thinking_content = think_match.group(1).strip()
                content = content[think_match.end():]
            else:
                idx = content.find("<think>")
                if idx == 0:
                    thinking_content = content[len("<think>"):].strip()
                    content = ""

        return LLMResponse(
            content=content.strip() if content else None,
            thinking_content=thinking_content,
            tool_calls=tool_calls,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()


def load_latest_by_id(output_path: str) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    if not os.path.exists(output_path):
        return by_id
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            doc_id = rec.get("id")
            if doc_id is not None:
                by_id[doc_id] = rec
    logger.info(
        "Loaded %d existing doc record(s) from %s", len(by_id), output_path,
    )
    return by_id


def compact_and_sort(output_path: str) -> None:
    if not os.path.exists(output_path):
        return

    by_id: dict[str, dict] = {}
    orphan_lines: list[str] = []
    with open(output_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                orphan_lines.append(raw.rstrip("\n"))
                continue
            doc_id = rec.get("id")
            if doc_id is None:
                orphan_lines.append(raw.rstrip("\n"))
                continue
            by_id[doc_id] = rec

    if orphan_lines:
        logger.warning(
            "Compact: %d unparseable / id-less line(s) preserved at end of file",
            len(orphan_lines),
        )

    sorted_records = sorted(
        by_id.values(), key=lambda r: r.get("input_idx", float("inf")),
    )

    tmp = output_path + ".compact"
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in sorted_records:
            rec.pop("input_idx", None)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        for orphan in orphan_lines:
            f.write(orphan + "\n")
    os.replace(tmp, output_path)
    logger.info(
        "Compact complete: %d unique doc record(s) written", len(sorted_records),
    )


def dump_doc_line(doc_record: dict) -> str:
    return json.dumps(doc_record, ensure_ascii=False) + "\n"


def write_line(fout, line: str) -> None:
    fout.write(line)
    fout.flush()


def prepare_pending_docs(
    input_path: str,
    output_path: str,
    is_doc_done: Callable[[dict], bool],
) -> tuple[int, list[tuple[int, dict, dict | None]]]:
    existing_by_id = load_latest_by_id(output_path)
    pending: list[tuple[int, dict, dict | None]] = []
    total = 0
    with open(input_path, "r", encoding="utf-8") as f:
        idx = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            total += 1
            existing = existing_by_id.get(doc.get("id"))
            if existing is not None and is_doc_done(existing):
                idx += 1
                continue
            pending.append((idx, doc, existing))
            idx += 1
    return total, pending
