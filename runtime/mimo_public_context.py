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


def _read_text(file_path: str | Path, workspace: str | Path) -> tuple[Path, str]:
    root = Path(workspace).resolve()
    candidate = Path(file_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=True)
    if resolved != root and root not in resolved.parents:
        raise ValueError("file_path must remain inside the workspace")
    if not resolved.is_file():
        raise ValueError("file_path must refer to a regular file")
    return resolved, resolved.read_text(encoding="utf-8", errors="replace")


def _plain_projection(file_path: Path, text: str, budget_tokens: int, total_tokens: int) -> dict[str, Any]:
    ratio = budget_tokens / total_tokens
    truncated = text[: max(1, int(len(text) * ratio * 0.95))]
    last_newline = truncated.rfind("\n")
    clean = truncated[:last_newline] if last_newline > 0 else truncated
    hint = (
        f"\n\n⚠️ Truncated at ~{budget_tokens} tokens. {file_path} is ~{total_tokens} tokens total. "
        f'read("{file_path}", offset={len(clean)}) for the rest.'
    )
    return {"text": clean + hint, "truncated": True, "total_tokens": total_tokens}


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
    headers = [item for section in sections for item in (
        section["header"], section["italic"], *section["index_lines"])]
    header_only = "\n".join([*preamble, *headers])
    if estimate_tokens(header_only) >= budget_tokens:
        skeleton = "\n".join([
            *preamble,
            *[item for section in sections for item in (
                section["header"], section["italic"], *section["index_lines"], "")],
        ])
        hint = (
            f"\n\n⚠️ File extremely large ({total_tokens} tokens vs budget {budget_tokens}). "
            "Only structure shown.\n"
            f'   read("{file_path}") for full content.'
        )
        return {"text": skeleton + hint, "truncated": True, "total_tokens": total_tokens}

    out = list(preamble)
    used = estimate_tokens("\n".join(out))
    for section in sections:
        structural = [section["header"], section["italic"], *section["index_lines"]]
        used += estimate_tokens("\n".join(structural))
        out.extend(structural)
        index_lines = set(section["index_lines"])
        body = "\n".join(line for line in section["body"] if line not in index_lines)
        body_tokens = estimate_tokens(body)
        if used + body_tokens <= budget_tokens:
            out.append(body)
            used += body_tokens
        else:
            remaining = budget_tokens - used
            if remaining > 50 and body_tokens > 0:
                cut_len = max(1, int(len(body) * (remaining / body_tokens) * 0.95))
                out.append(body[:cut_len])
                used += remaining
        out.append("")
    hint = (
        f"\n\n⚠️ Truncated at ~{budget_tokens} tokens. {file_path} is ~{total_tokens} tokens total. "
        f'read("{file_path}") for full content.'
    )
    return {"text": "\n".join(out) + hint, "truncated": True, "total_tokens": total_tokens}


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
    resolved, text = _read_text(file_path, workspace)
    total_tokens = estimate_tokens(text)
    if total_tokens <= budget_tokens:
        result = {"text": text, "truncated": False, "total_tokens": total_tokens}
    elif section_aware:
        _, sections = _parse_sections(text)
        if sections:
            result = _section_projection(resolved, text, budget_tokens, total_tokens)
        else:
            result = _plain_projection(resolved, text, budget_tokens, total_tokens)
    else:
        result = _plain_projection(resolved, text, budget_tokens, total_tokens)
    return {
        "schema": "ai-core.mimo-public-budgeted-read/v1",
        "asset": {"name": "MiMoCode", "component": "session/budgeted-read.ts", "revision": MIMOCODE_REVISION},
        "file_path": str(resolved),
        **result,
    }
