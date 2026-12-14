"""Bounded repository context for the local MiMo development harness.

This is a deterministic, read-only adapter for the repository-analysis pattern
used by public coding agents. It keeps file selection, manifests, and a small
symbol index outside the model's prompt construction while leaving interpretation
and implementation to MiMo. It never writes the workspace or starts a second loop.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any


DEFAULT_MAX_CHARS = 12_000
MAX_FILES = 96
MAX_EDGES = 320
MAX_SYMBOLS = 160
_MANIFESTS = {
    "package.json",
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "Cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "Makefile",
    "Dockerfile",
    "docker-compose.yml",
    "compose.yml",
}
_SOURCE_EXTENSIONS = {".c", ".cc", ".cpp", ".go", ".java", ".js", ".cjs", ".mjs", ".jsx", ".py", ".rb", ".rs", ".ts", ".tsx"}
_SYMBOL_PATTERNS = (
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][\w$]*)"),
    re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*="),
    re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*class\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait)\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)"),
)


def _git(workspace: Path, *args: str) -> list[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=workspace,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return [line for line in result.stdout.splitlines() if line]


def _tokens(value: str) -> set[str]:
    return {token.casefold() for token in re.findall(r"[A-Za-z0-9_]+", value) if token}


def _symbols(path: Path, relative: str) -> list[dict[str, Any]]:
    if path.suffix.casefold() not in _SOURCE_EXTENSIONS:
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    found: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines()[:20_000], start=1):
        for pattern in _SYMBOL_PATTERNS:
            match = pattern.match(line)
            if match:
                found.append({"file": relative, "name": match.group(1), "line": line_number})
                break
        if len(found) >= 8:
            break
    return found


def _manifest(path: Path, relative: str) -> dict[str, Any]:
    item: dict[str, Any] = {"file": relative, "kind": path.name}
    if path.name == "package.json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return item
        for key in ("name", "private", "type"):
            if key in data:
                item[key] = data[key]
        dependencies: set[str] = set()
        for key in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
            value = data.get(key)
            if isinstance(value, dict):
                dependencies.update(str(name) for name in value)
        if dependencies:
            item["dependencies"] = sorted(dependencies)[:80]
        scripts = data.get("scripts")
        if isinstance(scripts, dict):
            item["scripts"] = sorted(str(name) for name in scripts)[:40]
        return item
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return item
    preview = [line.strip() for line in lines[:80] if line.strip() and not line.lstrip().startswith(("#", "//"))]
    if preview:
        item["preview"] = preview[:16]
    return item


def _render(result: dict[str, Any], max_files: int, max_symbols: int) -> str:
    value = dict(result)
    value["files"] = result["files"][:max_files]
    value["symbols"] = result["symbols"][:max_symbols]
    value["truncated"] = len(value["files"]) < len(result["files"]) or len(value["symbols"]) < len(result["symbols"])
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def build_repo_map(workspace: str | Path, query: str = "", max_chars: int = DEFAULT_MAX_CHARS) -> dict[str, Any]:
    """Return a bounded map of the mounted repository without modifying it."""
    root = Path(workspace).resolve()
    if not root.is_dir():
        raise ValueError("repository workspace does not exist")
    try:
        revision = _git(root, "rev-parse", "HEAD")[0]
        paths = _git(root, "ls-files", "-co", "--exclude-standard")
        status = _git(root, "status", "--short")
    except (OSError, IndexError, subprocess.CalledProcessError) as error:
        raise ValueError("repository git metadata unavailable") from error

    query_tokens = _tokens(query)
    file_items: list[dict[str, Any]] = []
    symbol_items: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    for relative in paths:
        path = root / relative
        if not path.is_file():
            continue
        path_tokens = _tokens(relative)
        symbols = _symbols(path, relative)
        symbol_tokens = _tokens(" ".join(item["name"] for item in symbols))
        if query_tokens and not (query_tokens & (path_tokens | symbol_tokens)):
            continue
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        file_items.append({"path": relative, "bytes": size, "symbols": [item["name"] for item in symbols]})
        symbol_items.extend(symbols)
        if path.name in _MANIFESTS:
            manifests.append(_manifest(path, relative))

    result: dict[str, Any] = {
        "schema": "ai-core.mimo-repository-map/v1",
        "revision": revision,
        "query": query,
        "status_lines": status[:32],
        "files": file_items,
        "manifests": manifests[:32],
        "symbols": symbol_items,
        "limits": {"max_chars": max_chars, "max_files": MAX_FILES, "max_symbols": MAX_SYMBOLS},
        "truncated": False,
    }
    max_chars = max(2_000, min(int(max_chars), 24_000))
    for file_limit, symbol_limit in ((MAX_FILES, MAX_SYMBOLS), (48, 96), (24, 48), (12, 24), (6, 12)):
        encoded = _render(result, file_limit, symbol_limit)
        if len(encoded) <= max_chars:
            return json.loads(encoded)
    compact = {
        "schema": result["schema"],
        "revision": revision,
        "query": query,
        "file_count": len(file_items),
        "manifest_count": len(manifests),
        "symbol_count": len(symbol_items),
        "files": [item["path"] for item in file_items[:12]],
        "manifests": manifests[:8],
        "truncated": True,
    }
    return compact

_IMPORT_PATTERNS = (
    re.compile(r"^\s*import\s+(?:.+?\s+from\s+)?[\"']([^\"']+)[\"']"),
    re.compile(r"require\(\s*[\"']([^\"']+)[\"']\s*\)"),
    re.compile(r"^\s*(?:from|import)\s+([.A-Za-z_][\w.]*)"),
    re.compile(r"^\s*(?:use|mod)\s+([A-Za-z_][\w:]*)"),
)

def _local_imports(path: Path, relative: str, known_paths: set[str]) -> list[dict[str, Any]]:
    """Extract conservative local import edges; unresolved imports stay unknown."""
    if path.suffix.casefold() not in _SOURCE_EXTENSIONS:
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[:20_000]
    except OSError:
        return []
    raw: list[str] = []
    for line in lines:
        for pattern in _IMPORT_PATTERNS:
            match = pattern.search(line)
            if match:
                value = match.group(1)
                if value.startswith((".", "/")) or ("." in value and not value.startswith(("http:", "https:"))):
                    raw.append(value)
                break
    result: list[dict[str, Any]] = []
    parent = Path(relative).parent
    suffixes = ("", ".js", ".cjs", ".mjs", ".ts", ".tsx", ".py", ".rs", ".go")
    for value in dict.fromkeys(raw):
        candidates: list[str] = []
        if value.startswith("."):
            base = (parent / value).as_posix()
            candidates.extend(base + suffix for suffix in suffixes)
            candidates.extend((base + "/index" + suffix) for suffix in suffixes)
        normalized = value.lstrip("./")
        if normalized in known_paths:
            candidates.append(normalized)
        target = next((candidate for candidate in candidates if candidate in known_paths), None)
        result.append({"import": value, "target": target, "resolved": target is not None})
    return result
