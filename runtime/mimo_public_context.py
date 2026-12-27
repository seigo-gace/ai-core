"""Small, read-only adapters for fixed public MiMo Code context components.

This module adapts ``packages/cli/src/session/budgeted-read.ts`` from the
pinned MiMo Code source.  It intentionally contains no model call, loop, or
state store: the native mimoagent loop remains the only execution owner.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any


MIMOCODE_REVISION = "044040f973cdcfbc0dc56ca89e68e1930e305ddc"
CHARS_PER_TOKEN = 4
MAX_BUDGET_TOKENS = 2_048
INDEX_LINE = re.compile(r"^- See \S+\.md \(\d+")


def estimate_tokens(text: str) -> int:
    """Match MiMo Code's public compact token estimate."""
    return max(0, round((text or "").__len__() / CHARS_PER_TOKEN))


def _read_text(file_path: str | Path, workspace: str | Path) -> tuple[Path, str, bool]:
    root = Path(workspace).resolve()
    candidate = Path(file_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=True)
    if resolved != root and root not in resolved.parents:
        raise ValueError("file_path must remain inside the workspace")
    if not resolved.is_file():
        raise ValueError("file_path must refer to a regular file")
    # Keep the old normalized display text, but observe its raw newline
    # convention before normalization. Native read's tail/head/nl ranges
    # count LF, not every universal-newline boundary.
    with resolved.open(encoding="utf-8", errors="replace", newline="") as stream:
        raw = stream.read()
    safe_line_offsets = not re.search(r"\r(?!\n)", raw)
    return resolved, raw.replace("\r\n", "\n").replace("\r", "\n"), safe_line_offsets


# Bound the projected text by the public approximate four-character
# estimate, not the actual serialized Tool message or native tokenizer.
# The structured continuation stays visible even at very small budgets.
_TRUNCATION_HINT = "\n\n[Truncated; use native read with native_read.arguments.]"


def _projection_space(budget_tokens: int) -> tuple[int, str]:
    bound = budget_tokens * CHARS_PER_TOKEN
    hint = _TRUNCATION_HINT if len(_TRUNCATION_HINT) < bound else ""
    return bound - len(hint), hint


def _bounded_prefix(text: str, limit: int) -> str:
    prefix = text[:limit]
    if len(prefix) == len(text):
        return prefix
    # Preserve complete source lines when possible. If the first line is
    # longer than the budget keep a partial prefix and re-read that line.
    newline = prefix.rfind("\n")
    return prefix[:newline + 1] if newline >= 0 else prefix


def _truncated_result(file_path: Path, text: str, hint: str, total_tokens: int, *, offset: int) -> dict[str, Any]:
    return {
        "text": text + hint, "truncated": True, "total_tokens": total_tokens,
        "native_read": {
            "tool": "read",
            "arguments": {"file_path": str(file_path), "offset": offset},
            "offset_unit": "LINE_1_INDEXED",
        },
    }


def _plain_projection(file_path: Path, text: str, budget_tokens: int, total_tokens: int, *, safe_line_offsets: bool) -> dict[str, Any]:
    limit, hint = _projection_space(budget_tokens)
    prefix = _bounded_prefix(text, limit)
    # Native mimoagent read uses 1-based lines, NOT character offsets.
    # Re-read a partially observed line; never skip unobserved source.
    # Bare CR anywhere means normalized display lines cannot establish
    # source offsets. Re-read from line 1 instead of skipping unseen text.
    offset = prefix.count("\n") + 1 if safe_line_offsets else 1
    return _truncated_result(file_path, prefix, hint, total_tokens, offset=offset)


def _parse_sections(text: str) -> tuple[list[str], list[dict[str, Any]]]:
    preamble: list[str] = []
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    italic_seen = False
    for line in text.split("\n"):
        if line.startswith("## "):
            if current is not None:
                sections.append(current)
            current = {"header": line, "italic": "", "body": [], "index_lines": []}
            italic_seen = False
            continue
        if current is None:
            preamble.append(line)
            continue
        if not italic_seen and line.startswith("_") and line.endswith("_"):
            current["italic"] = line
            italic_seen = True
            continue
        if INDEX_LINE.match(line.strip()):
            current["index_lines"].append(line)
        current["body"].append(line)
    if current is not None:
        sections.append(current)
    return preamble, sections


def _section_projection(file_path: Path, text: str, budget_tokens: int, total_tokens: int) -> dict[str, Any]:
    preamble, sections = _parse_sections(text)
    limit, hint = _projection_space(budget_tokens)
    structural = [
        [section["header"], section["italic"], *section["index_lines"], ""]
        for section in sections
    ]
    skeleton = "\n".join([*preamble, *[line for part in structural for line in part]])
    # Do not send an unbounded skeleton. If it cannot all fit, preserve
    # a bounded structural prefix and explicitly require native re-read
    # from line 1: the projection is not contiguous source coverage.
    if len(skeleton) >= limit:
        return _truncated_result(file_path, _bounded_prefix(skeleton, limit), hint,
                                 total_tokens, offset=1)
    remaining = limit - len(skeleton)
    out = list(preamble)
    for section, structure in zip(sections, structural):
        out.extend(structure[:-1])
        index_lines = set(section["index_lines"])
        body = "\n".join(line for line in section["body"] if line not in index_lines)
        # Reserve every heading/index line before spending on body text.
        # Inserting one additional row costs its text plus one newline.
        if body and remaining > 1:
            excerpt = _bounded_prefix(body, remaining - 1)
            if excerpt:
                out.append(excerpt)
                remaining -= len(excerpt) + 1
        out.append("")
    projected = "\n".join(out)
    return _truncated_result(file_path, projected, hint, total_tokens, offset=1)


def read_budgeted(
    file_path: str | Path,
    budget_tokens: int,
    *,
    workspace: str | Path = "/workspace",
    section_aware: bool = True,
) -> dict[str, Any]:
    """Read one workspace file with MiMo Code's bounded projection semantics."""
    if type(budget_tokens) is not int or not 1 <= budget_tokens <= MAX_BUDGET_TOKENS:
        raise ValueError(f"budget_tokens must be an integer between 1 and {MAX_BUDGET_TOKENS}")
    resolved, text, safe_line_offsets = _read_text(file_path, workspace)
    total_tokens = estimate_tokens(text)
    if len(text) <= budget_tokens * CHARS_PER_TOKEN:
        result = {"text": text, "truncated": False, "total_tokens": total_tokens}
    elif section_aware:
        _, sections = _parse_sections(text)
        if sections:
            result = _section_projection(resolved, text, budget_tokens, total_tokens)
        else:
            result = _plain_projection(resolved, text, budget_tokens, total_tokens, safe_line_offsets=safe_line_offsets)
    else:
        result = _plain_projection(resolved, text, budget_tokens, total_tokens, safe_line_offsets=safe_line_offsets)
    return {
        "schema": "ai-core.mimo-public-budgeted-read/v1",
        "asset": {"name": "MiMoCode", "component": "session/budgeted-read.ts", "revision": MIMOCODE_REVISION},
        "file_path": str(resolved),
        **result,
    }
