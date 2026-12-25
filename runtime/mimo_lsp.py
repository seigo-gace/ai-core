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
    # Resolve siblings according to this module's actual entrypoint, not
    # whichever import name an earlier caller happened to add to sys.path.
    if __package__:
        from .mimo_repository import _mask_js_noncode, _NAMED_IMPORT
    else:
        from mimo_repository import _mask_js_noncode, _NAMED_IMPORT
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
        out.append({**row, "reference_kind": kind, "binding_resolution": row.get("binding_resolution", "lsp_reference")})
    return out


def _reverse_candidates(root: Path, target: Path, symbol: str | None, coverage: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Use existing bounded import-bound candidates; never promote a lexical hit."""
    def mark_unknown(reason: str) -> None:
        if coverage is not None:
            coverage.update(incomplete=True, unknown=True)
            coverage.setdefault("reason", reason)

    if not symbol or not re.fullmatch(r"[A-Za-z_$][\w$]*", symbol):
        mark_unknown("REVERSE_SYMBOL_UNAVAILABLE")
        return []
    if __package__:
        from .mimo_repository import build_repo_map, MAX_SYMBOL_REFERENCES
    else:
        from mimo_repository import build_repo_map, MAX_SYMBOL_REFERENCES
    try:
        repo = build_repo_map(root, query=symbol, max_chars=24000)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        mark_unknown("REVERSE_REPO_MAP_UNAVAILABLE")
        return []
    references = repo.get("symbol_references") if isinstance(repo, dict) else None
    # A completed LSP check of every returned candidate is not proof that
    # the bounded RepoMap supplied every candidate. Keep partial observations
    # but carry uncertainty even when none survive the output projection.
    if isinstance(repo, dict) and repo.get("truncated") is True:
        mark_unknown("REVERSE_REPO_MAP_TRUNCATED")
    if not isinstance(references, list):
        mark_unknown("REVERSE_REPO_MAP_UNAVAILABLE")
        return []
    if len(references) >= MAX_SYMBOL_REFERENCES:
        mark_unknown("REVERSE_REPO_MAP_TRUNCATED")
    if any(not isinstance(row, dict) for row in references):
        mark_unknown("REVERSE_CANDIDATE_UNAVAILABLE")
        references = [row for row in references if isinstance(row, dict)]
    relative = target.relative_to(root).as_posix()
    out: list[dict[str, Any]] = []
    cache: dict[Path, tuple[str, list[str]]] = {}
    # The existing bounded map can rank test callers first. Do not let a
    # long test file consume the whole semantic verification allowance before
    # real production callers. Keep test candidates after production evidence.
    def priority(row):
        source = str(row.get("source") or "")
        path = Path(source)
        test = any(part in {"test", "tests", "__tests__"} for part in path.parts)
        test = test or ".test." in path.name or ".spec." in path.name
        line = row.get("line")
        column = row.get("column")
        return (test, source, line if type(line) is int else 0, column if type(column) is int else 0)
    for row in sorted(references, key=priority):
        if (row.get("symbol") != symbol or row.get("target") != relative
                or row.get("reference_kind") != "call_syntax_candidate"
                or row.get("binding_resolution") not in {"direct_import_syntax", "direct_require_member_syntax"}):
            continue
        try:
            raw_source = row.get("source")
            if not isinstance(raw_source, str) or not raw_source:
                mark_unknown("REVERSE_CANDIDATE_UNAVAILABLE")
                continue
            source = (root / raw_source).resolve()
            if source == target:
                continue
            if not _inside(root, source) or not source.is_file():
                mark_unknown("REVERSE_CANDIDATE_UNAVAILABLE")
                continue
            if source not in cache:
                raw = source.read_text(encoding="utf-8", errors="replace")
                cache[source] = (raw, raw.splitlines(keepends=True))
        except (OSError, ValueError, RuntimeError):
            mark_unknown("REVERSE_CANDIDATE_UNAVAILABLE")
            continue
        raw, lines = cache[source]
        line, col, name = row.get("line"), row.get("column"), row.get("local_name")
        if type(line) is not int or type(col) is not int or not isinstance(name, str) or not name or not (1 <= line <= len(lines)) or col < 1:
            mark_unknown("REVERSE_CANDIDATE_UNAVAILABLE")
            continue
        if lines[line-1][col-1:col-1+len(name)] != name:
            mark_unknown("REVERSE_CANDIDATE_UNAVAILABLE")
            continue
        start = len(lines[line-1][:col-1].encode("utf-16-le")) // 2
        end = start + len(name.encode("utf-16-le")) // 2
        offset = len(( "".join(lines[:line-1]) + lines[line-1][:col-1]).encode("utf-16-le")) // 2
        out.append({"path":str(source),"symbol":name,"offset":offset,
                    "range":{"start":{"line":line-1,"character":start},"end":{"line":line-1,"character":end}}})
        if len(out) >= 24:
            mark_unknown("REVERSE_CANDIDATE_LIMIT_REACHED")
            break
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
    // MiMo-Code language.ts (044040f9): use the same didOpen language for
    // the requested source and each reverse-definition candidate.
    const languageId = file => {
      const ext = require("node:path").extname(file).toLowerCase();
      if (ext === ".jsx") return "javascriptreact";
      if (ext === ".tsx") return "typescriptreact";
      return [".js",".cjs",".mjs"].includes(ext) ? "javascript" : "typescript";
    };
    client.open(request.filePath, languageId(request.filePath));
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
      result = Array.isArray(result) ? result : [];
      // TS inferred CommonJS projects can omit external callers from references.
      // Check only existing bounded candidates against the exact target definition.
      const key = x => JSON.stringify([x.path,x.range?.start?.line,x.range?.start?.character]);
      const targets = new Set(definitions.filter(x=>x.path===request.filePath).map(key));
      const found = new Set(result.map(key));
      const opened = new Set([request.filePath]);
      const deadline = Date.now() + Math.max(0,request.timeoutMs - 3500);
      let checked = 0, matched = 0, incomplete = (request.reverseCandidates || []).length >= 24;
      for (const item of request.reverseCandidates || []) {
        if (!targets.size || Date.now() >= deadline) { incomplete = true; break; }
        try {
          if (!opened.has(item.path)) {
            client.open(item.path, languageId(item.path));
            opened.add(item.path);
          }
          client.timeoutMs = Math.max(1,Math.min(2000,deadline-Date.now()));
          const defs = await client.definition(item.path,item.symbol,item.offset);
          checked++;
          if (defs.some(x=>targets.has(key(x)))) {
            const row={path:item.path,uri:require("node:url").pathToFileURL(item.path).href,range:item.range,binding_resolution:"lsp_reverse_definition"};
            if(!found.has(key(row))){result.push(row);found.add(key(row));matched++;}
          }
        } catch (_) { incomplete=true; }
      }
      process.stdout.write(JSON.stringify({ok:true,result,definitions,definitionLookupAvailable,reverse:{checked,matched,incomplete,candidates:(request.reverseCandidates||[]).length}}));
      return;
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
    reverse_supply: dict[str, Any] = {}
    if operation == "references":
        request["reverseCandidates"] = _reverse_candidates(root, target, symbol, reverse_supply)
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
        payload["reference_semantics"] = "LSP references plus exact reverse-definition matches of bounded static candidates; not exhaustive and dynamic execution not proven"
        payload["reverse_coverage"] = response.get("reverse") or {"checked":0,"matched":0,"incomplete":True,"candidates":0}
        if reverse_supply:
            payload["reverse_coverage"].update(reverse_supply)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    while len(encoded) > MAX_OUTPUT_CHARS and len(payload["results"]) > 1:
        payload["results"] = payload["results"][: max(1, len(payload["results"]) // 2)]
        payload["truncated"] = True
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_OUTPUT_CHARS:
        payload["results"] = []
        payload["truncated"] = True
    return payload
