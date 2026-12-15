"""Read-only bridge to an existing repository TypeScript LSP adapter.

The harness does not ship a second language server. When the mounted
repository already owns the DebugAI TypeScript LSP adapter and its pinned
TypeScript dependency, this module reuses them for exact definitions,
references, or document symbols. Missing workspace assets remain explicit
UNKNOWN instead of being replaced with lexical guesses.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
import subprocess
from typing import Any


MAX_RESULTS = 100
MAX_OUTPUT_CHARS = 8_000
_OPERATIONS = {"definition", "references", "documentSymbols"}


def _inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def _unavailable(reason: str, operation: str, file_path: str) -> dict[str, Any]:
    return {
        "schema": "ai-core.mimo-lsp/v1",
        "available": False,
        "reason": reason,
        "operation": operation,
        "file_path": file_path,
        "results": [],
    }


def _relative_location(root: Path, value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    raw = value.get("path")
    if not isinstance(raw, str):
        return None
    candidate = Path(raw).resolve()
    if not _inside(root, candidate):
        return None
    result = dict(value)
    result["path"] = candidate.relative_to(root).as_posix()
    return result


def _normalize_results(root: Path, operation: str, result: Any) -> tuple[list[Any], bool]:
    if not isinstance(result, list):
        return [], False
    if operation == "documentSymbols":
        compact = []
        for item in result[:MAX_RESULTS]:
            if not isinstance(item, dict):
                continue
            row = {key: item[key] for key in ("name", "kind", "range", "selectionRange") if key in item}
            children = item.get("children")
            if isinstance(children, list) and children:
                row["children_count"] = len(children)
            compact.append(row)
        return compact, len(result) > MAX_RESULTS
    locations = []
    for item in result[:MAX_RESULTS]:
        normalized = _relative_location(root, item)
        if normalized is not None:
            locations.append(normalized)
    return locations, len(result) > MAX_RESULTS


def _position_offset(raw: str, position: Any) -> int | None:
    if not isinstance(position, dict):
        return None
    line, char = position.get("line"), position.get("character")
    lines = raw.splitlines(keepends=True)
    if type(line) is not int or type(char) is not int or not (0 <= line < len(lines)) or char < 0:
        return None
    encoded = lines[line].encode("utf-16-le")
    if char * 2 > len(encoded):
        return None
    try:
        count = len(encoded[:char*2].decode("utf-16-le"))
    except UnicodeDecodeError:
        return None
    return sum(len(x) for x in lines[:line]) + count


def _location_key(item: dict[str, Any]) -> tuple[Any, Any, Any]:
    start = (item.get("range") or {}).get("start") or {}
    return item.get("path"), start.get("line"), start.get("character")


def _annotate_reference_kinds(root: Path, rows: list[dict[str, Any]], definitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Classify LSP-bound references without claiming runtime dispatch."""
    try:
        from mimo_repository import _mask_js_noncode, _NAMED_IMPORT
    except ModuleNotFoundError:
        from runtime.mimo_repository import _mask_js_noncode, _NAMED_IMPORT
    keys = {_location_key(x) for x in definitions}
    cache: dict[str, tuple[str, str, list[tuple[int, int]]]] = {}
    out = []
    for row in rows:
        kind = "unknown"
        if _location_key(row) in keys:
            kind = "definition"
        else:
            name = row.get("path", "")
            source = (root / name).resolve()
            if _inside(root, source) and source.is_file() and source.suffix.casefold() in {".js",".cjs",".mjs",".jsx",".ts",".tsx"}:
                if name not in cache:
                    raw = source.read_text(encoding="utf-8", errors="replace")
                    masked = _mask_js_noncode(raw)
                    spans = [m.span() for m in _NAMED_IMPORT.finditer(raw) if masked[m.start():m.start()+6].strip()]
                    cache[name] = raw, masked, spans
                raw, code, spans = cache[name]
                loc = row.get("range") or {}
                start, end = _position_offset(raw, loc.get("start")), _position_offset(raw, loc.get("end"))
                if start is not None and end is not None and start < end:
                    identifier = code[start:end]
                    if re.fullmatch(r"[A-Za-z_$][\w$]*", identifier):
                        before, after = code[max(0,start-100):start], code[end:]
                        if any(a <= start < b for a,b in spans):
                            kind = "import_binding"
                        elif re.search(r"\b(?:function|class)\s+$", before):
                            kind = "definition"
                        elif re.match(r"\s*(?:\?\.)?\s*\(", after):
                            kind = "member_call_syntax" if re.search(r"(?:\.|\?\.)\s*$", before) else "call_syntax"
                        else:
                            kind = "non_call_reference"
        out.append({**row, "reference_kind": kind, "binding_resolution": "lsp_reference"})
    return out


def lookup_lsp(
    workspace: str | Path,
    *,
    file_path: str,
    operation: str,
    symbol: str | None = None,
    offset_chars: int | None = None,
    timeout_seconds: int = 15,
) -> dict[str, Any]:
    """Use the workspace-owned TypeScript LSP when its assets are present."""
    if operation not in _OPERATIONS:
        raise ValueError("LSP_OPERATION_UNSUPPORTED")
    if operation in {"definition", "references"} and not str(symbol or "").strip() and offset_chars is None:
        raise ValueError("LSP_SYMBOL_OR_OFFSET_REQUIRED")
    root = Path(workspace).resolve()
    target = (root / file_path).resolve() if not Path(file_path).is_absolute() else Path(file_path).resolve()
    if not _inside(root, target):
        raise ValueError("LSP_PATH_OUTSIDE_WORKSPACE")
    if not target.is_file():
        raise ValueError("LSP_FILE_NOT_FOUND")
    adapter = root / "server" / "adapters" / "typescript-lsp.js"
    if not adapter.is_file():
        return _unavailable("LSP_ADAPTER_UNAVAILABLE", operation, file_path)
    command = root / "node_modules" / ".bin" / "tsc"
    if not command.is_file():
        return _unavailable("LSP_TYPESCRIPT_DEPENDENCY_UNAVAILABLE", operation, file_path)

    bridge = r"""
const fs = require("node:fs");
const { TypeScript7LspClient } = require(process.env.MIMO_LSP_ADAPTER);
const request = JSON.parse(fs.readFileSync(0, "utf8"));
const client = new TypeScript7LspClient({
  rootDir: request.rootDir,
  command: request.command,
  timeoutMs: request.timeoutMs,
});
(async () => {
  try {
    await client.start();
    const ext = require("node:path").extname(request.filePath).toLowerCase();
    client.open(request.filePath, [".js",".cjs",".mjs",".jsx"].includes(ext) ? "javascript" : "typescript");
    let result, definitions = [], definitionLookupAvailable = false;
    if (request.operation === "documentSymbols") {
      result = await client.documentSymbols(request.filePath);
    } else if (request.operation === "definition") {
      result = await client.definition(request.filePath, request.symbol, request.offsetChars);
    } else {
      try {
        definitions = await client.definition(request.filePath, request.symbol, request.offsetChars);
        definitionLookupAvailable = true;
      } catch (_) { /* keep reference evidence; definition remains unknown */ }
      result = await client.references(request.filePath, request.symbol, request.offsetChars);
    }
    process.stdout.write(JSON.stringify({ ok: true, result, definitions, definitionLookupAvailable }));
  } catch (error) {
    process.stdout.write(JSON.stringify({ ok: false, error: String(error && error.message || error) }));
  } finally {
    await client.stop();
  }
})();
"""
    request = {
        "rootDir": str(root),
        "filePath": str(target),
        "command": str(command),
        "operation": operation,
        "symbol": symbol,
        "offsetChars": offset_chars,
        "timeoutMs": max(1_000, min(int(timeout_seconds) * 1_000, 30_000)),
    }
    env = os.environ.copy()
    env["MIMO_LSP_ADAPTER"] = str(adapter)
    try:
        completed = subprocess.run(
            ["node", "-e", bridge],
            cwd=root,
            input=json.dumps(request),
            text=True,
            capture_output=True,
            timeout=max(2, min(int(timeout_seconds) + 2, 35)),
            check=False,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return _unavailable("LSP_PROCESS_UNAVAILABLE", operation, file_path)
    try:
        response = json.loads(completed.stdout)
    except (TypeError, ValueError):
        return _unavailable("LSP_RESPONSE_INVALID", operation, file_path)
    if completed.returncode != 0 or not response.get("ok"):
        return _unavailable("LSP_QUERY_FAILED", operation, file_path)
    results, truncated = _normalize_results(root, operation, response.get("result"))
    if operation == "references":
        definitions, _ = _normalize_results(root, "definition", response.get("definitions"))
        results = _annotate_reference_kinds(root, results, definitions)
    payload: dict[str, Any] = {
        "schema": "ai-core.mimo-lsp/v1",
        "available": True,
        "operation": operation,
        "file_path": file_path,
        "results": results,
        "truncated": truncated,
    }
    if operation == "references":
        payload["definition_lookup_available"] = response.get("definitionLookupAvailable") is True
        payload["reference_semantics"] = "LSP-bound source reference and call syntax; dynamic execution not proven"
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    while len(encoded) > MAX_OUTPUT_CHARS and len(payload["results"]) > 1:
        payload["results"] = payload["results"][: max(1, len(payload["results"]) // 2)]
        payload["truncated"] = True
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_OUTPUT_CHARS:
        payload["results"] = []
        payload["truncated"] = True
    return payload
