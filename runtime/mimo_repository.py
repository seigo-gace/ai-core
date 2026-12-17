"""Bounded repository context for the local MiMo development harness.

This is a deterministic, read-only adapter for the repository-analysis pattern
used by public coding agents. It keeps file selection, manifests, and a small
symbol index outside the model's prompt construction while leaving interpretation
and implementation to MiMo. It never writes the workspace or starts a second loop.
"""
from __future__ import annotations

import json
import posixpath
import re
import subprocess
from pathlib import Path
from typing import Any


DEFAULT_MAX_CHARS = 12_000
MAX_FILES = 96
MAX_EDGES = 320
MAX_SYMBOLS = 160
MAX_SYMBOL_REFERENCES = 320
_AIDER_REPOMAP_REVISION = "5dc9490b"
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


def _symbols(path: Path, relative: str, query_names: set[str] | None = None) -> list[dict[str, Any]]:
    if path.suffix.casefold() not in _SOURCE_EXTENSIONS:
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    found: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines()[:20_000], start=1):
        for pattern_index, pattern in enumerate(_SYMBOL_PATTERNS):
            match = pattern.match(line)
            if match and (len(found) < 64 or (query_names and match.group(1).casefold() in query_names)):
                found.append({"file": relative, "name": match.group(1), "line": line_number, "kind": "callable" if pattern_index in (0, 2, 4, 5) else "binding"})
                break
        if len(found) >= 64 and not query_names:
            break
    return found




_JS_EXTENSIONS = {".js", ".cjs", ".mjs", ".jsx", ".ts", ".tsx"}
_JS_NONCODE = re.compile(r"""//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\x60(?:\\.|[^\x60\\])*\x60""")
_NAMED_IMPORT = re.compile(
    r"""(?:(?:\b(?:const|let|var)\s*\{(?P<cjs>[^{}]*)\}\s*=\s*require\s*\(\s*)|(?:\bimport\s*\{(?P<esm>[^{}]*)\}\s*from\s*))["'](?P<module>[^"']+)["']""",
    re.MULTILINE,
)
_IDENTIFIER = r"[A-Za-z_$][\w$]*"
_INLINE_REQUIRE_MEMBER = re.compile(
    r"""(?<![\w$.])require\s*\(\s*["'](?P<module>[^"']+)["']\s*\)\s*\.\s*(?P<member>[A-Za-z_$][\w$]*)\s*(?=\()"""
)


def _mask_js_noncode(text: str) -> str:
    """Keep source offsets; quoted/comment text is not a call expression."""
    return _JS_NONCODE.sub(lambda m: re.sub(r"[^\r\n]", " ", m.group(0)), text)


def _resolve_relative_module(relative: str, module: str, known: set[str]) -> str | None:
    if not module.startswith("."):
        return None
    base = posixpath.normpath(posixpath.join(posixpath.dirname(relative), module))
    suffixes = ("", ".js", ".cjs", ".mjs", ".ts", ".tsx", ".jsx")
    return next((p for p in [*(base + x for x in suffixes), *(base + "/index" + x for x in suffixes)] if p in known), None)


def _symbol_call_candidates(root: Path, paths: list[str], symbols: list[dict[str, Any]],
                            matched_paths: set[str], priority_paths: set[str] | frozenset[str] = frozenset(),
                            query: str = "") -> list[dict[str, Any]]:
    """Return typed source observations, never claim semantic LSP resolution.

    Named import aliases are bound to their resolved module candidate. Ordinary
    references, definitions, exports and unknown receivers are not callers.
    Full semantic binding (shadowing, dynamic dispatch, re-export chains) still
    requires the existing LSP/targeted source investigation.
    """
    targets: dict[str, list[dict[str, Any]]] = {}
    for symbol in symbols:
        if symbol.get("file") in matched_paths and symbol.get("kind") == "callable" and isinstance(symbol.get("name"), str):
            targets.setdefault(symbol["name"], []).append(symbol)
    if not targets:
        return []
    known = set(paths)
    refs: list[dict[str, Any]] = []
    query_names = _tokens(query)
    for relative in sorted(paths, key=lambda v: (0 if v in priority_paths and "/test" not in v else 1 if v in priority_paths else 2, v)):
        path = root / relative
        if not path.is_file() or root not in path.resolve().parents or path.suffix.casefold() not in _SOURCE_EXTENSIONS:
            continue
        try:
            raw = "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[:20_000])
        except OSError:
            continue
        js = path.suffix.casefold() in _JS_EXTENSIONS
        code = _mask_js_noncode(raw) if js else raw
        bindings: dict[str, list[tuple[dict[str, Any], str]]] = {}
        import_spans: list[tuple[int, int]] = []
        inline_bindings: dict[int, list[tuple[dict[str, Any], str]]] = {}
        if js:
            for inline in _INLINE_REQUIRE_MEMBER.finditer(raw):
                member = inline.group("member")
                if code[inline.start():inline.start()+7] != "require" or code[inline.start("member"):inline.end("member")] != member:
                    continue
                target_file = _resolve_relative_module(relative, inline.group("module"), known)
                for target in targets.get(member, []):
                    if target["file"] == target_file:
                        inline_bindings.setdefault(inline.start("member"), []).append((target, member))
            for m in _NAMED_IMPORT.finditer(raw):
                if not code[m.start():m.start()+min(6,len(m.group(0)))].strip():
                    continue
                target_file = _resolve_relative_module(relative, m.group("module"), known)
                import_spans.append(m.span())
                if target_file is None:
                    continue
                for part in (m.group("cjs") or m.group("esm") or "").split(","):
                    pair = re.fullmatch(r"\s*("+_IDENTIFIER+r")(?:\s*(?::|\bas\b)\s*("+_IDENTIFIER+r"))?\s*", part)
                    if not pair:
                        continue
                    original, alias = pair.group(1), pair.group(2) or pair.group(1)
                    for target in targets.get(original, []):
                        if target["file"] == target_file:
                            bindings.setdefault(alias, []).append((target, original))
        names = set(targets) | set(bindings)
        pattern = re.compile(r"(?<![\w$])(?:" + "|".join(re.escape(n) for n in sorted(names, key=lambda n: (-len(n), n))) + r")(?![\w$])")
        offset = 0
        for line_number, line in enumerate(code.splitlines(keepends=True), start=1):
            for match in pattern.finditer(line):
                name = match.group(0)
                pos = offset + match.start()
                before = code[max(0,pos-100):pos]
                after = code[pos+len(name):]
                in_import = any(a <= pos < b for a,b in import_spans)
                if pos in inline_bindings:
                    kind = "call_syntax_candidate"
                elif in_import:
                    kind = "import_binding"
                elif re.search(r"\b(?:function|class|def|fn|struct|enum|trait|func)\s+$", before):
                    kind = "definition"
                elif re.match(r"\s*(?:\?\.)?\s*\(", after):
                    kind = "member_call_unknown" if re.search(r"(?:\.|\?\.)\s*$",before) else "call_syntax_candidate"
                else:
                    kind = "non_call_reference"
                choices = inline_bindings.get(pos) or bindings.get(name) or [(t,name) for t in targets.get(name, [])]
                for target, original in choices:
                    if relative == target["file"] and line_number == target["line"]:
                        continue
                    resolution = ("direct_require_member_syntax" if pos in inline_bindings else
                                  "direct_import_syntax" if name in bindings else
                                  "same_file_syntax" if relative == target["file"] else "unresolved")
                    if kind == "member_call_unknown":
                        resolution = "unresolved"
                    refs.append({"source": relative, "symbol": original, "local_name": name,
                                 "line": line_number, "column": match.start()+1,
                                 "target": target["file"], "target_line": target["line"],
                                 "reference_kind": kind, "binding_resolution": resolution})
            offset += len(line)
    refs.sort(key=lambda x: (0 if x["symbol"].casefold() in query_names else 1,
                             0 if x["reference_kind"]=="call_syntax_candidate" and x["binding_resolution"]!="unresolved" else 1,
                             0 if x["source"] in priority_paths else 1,
                             x["source"], x["line"], x["column"]))
    return refs[:MAX_SYMBOL_REFERENCES]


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
    preview = []
    for line in lines[:80]:
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "//")):
            continue
        preview.append(re.sub(r"(?i)(password|secret|token|api[_-]?key)\s*[:=]\s*[^\s,;]+", r"\1=<redacted>", stripped))
        if len(preview) >= 16:
            break
    if preview:
        item["preview"] = preview
    return item


def _render(result: dict[str, Any], max_files: int, max_symbols: int, max_edges: int | None = None) -> str:
    value = dict(result)
    max_edges = max_edges if max_edges is not None else max(20, max_files * 4)
    value["files"] = result["files"][:max_files]
    value["symbols"] = result["symbols"][:max_symbols]
    value["symbol_references"] = result["symbol_references"][:max_edges]
    value["aider_references"] = result.get("aider_references", [])[:max_edges]
    value["edges"] = result["edges"][:max_edges]
    value["impact"] = {
        "matched": result["impact"]["matched"][:max_files],
        "dependencies": result["impact"]["dependencies"][:max_files],
        "dependents": result["impact"]["dependents"][:max_files],
    }
    value["truncated"] = (
        len(value["files"]) < len(result["files"])
        or len(value["symbols"]) < len(result["symbols"])
        or len(value["symbol_references"]) < len(result["symbol_references"])
        or len(value["aider_references"]) < len(result.get("aider_references", []))
        or len(value["edges"]) < len(result["edges"])
    )
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
def _aider_symbols(
    root: Path, paths: list[str], query: str,
) -> tuple[dict[str, list[dict[str, Any]]], list[str], list[dict[str, Any]]] | None:
    """Use Aider's pinned Tree-sitter RepoMap primitives when available."""
    try:
        from aider.repomap import RepoMap
    except (ImportError, OSError):
        return None

    class ReadOnlyRepoMapIO:
        def read_text(self, filename: str) -> str:
            path = Path(filename)
            # grep-ast maps .js/.ts but not the CommonJS/CTS siblings. Reading the
            # real file through the public extension keeps RepoMap's parser.
            if not path.is_file():
                sibling = {".js": ".cjs", ".ts": ".cts"}.get(path.suffix.casefold())
                if sibling:
                    alternate = path.with_suffix(sibling)
                    if alternate.is_file():
                        path = alternate
            try:
                return path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return ""

        def tool_output(self, _message: str) -> None:
            return None

        def tool_warning(self, _message: str) -> None:
            return None

        def tool_error(self, _message: str) -> None:
            return None

    # Do not call RepoMap.__init__: it creates .aider.tags.cache in the
    # mounted workspace. The adapter supplies the public implementation with
    # an in-memory cache and the existing read-only map boundary.
    repo = RepoMap.__new__(RepoMap)
    repo.io = ReadOnlyRepoMapIO()
    repo.verbose = False
    repo.refresh = "manual"
    repo.root = str(root)
    repo.max_map_tokens = 1
    repo.map_mul_no_files = 1
    repo.max_context_window = None
    repo.repo_content_prefix = None
    repo.main_model = None
    repo.tree_cache = {}
    repo.tree_context_cache = {}
    repo.map_cache = {}
    repo.map_processing_time = 0
    repo.last_map = None
    repo.warned_files = set()
    repo.TAGS_CACHE = {}

    tag_by_file: dict[str, list[Any]] = {}
    for relative in paths:
        path = root / relative
        if not path.is_file() or root not in path.resolve().parents:
            continue
        try:
            tag_by_file[relative] = list(repo.get_tags(str(path), relative))
        except (OSError, RuntimeError, ValueError):
            tag_by_file[relative] = []

    try:
        ranked = repo.get_ranked_tags(
            [],
            [str(root / relative) for relative in paths],
            set(),
            _tokens(query),
        )
    except (OSError, RuntimeError, ValueError, ZeroDivisionError):
        ranked = []

    ranked_paths = [
        item[0] for item in ranked
        if isinstance(item, tuple) and item and isinstance(item[0], str)
    ]
    by_file: dict[str, list[dict[str, Any]]] = {}
    for relative, tags in tag_by_file.items():
        definitions = []
        for tag in tags:
            if getattr(tag, "kind", None) != "def":
                continue
            definitions.append({
                "file": relative,
                "name": str(tag.name),
                "line": int(tag.line) + 1,
                "kind": "callable",
                "source": "aider-tree-sitter",
            })
        by_file[relative] = definitions
    try:
        from grep_ast import filename_to_lang
    except (ImportError, OSError):
        filename_to_lang = None
    alias_suffix = {".cjs": ".js", ".cts": ".ts"}
    seen_refs: set[tuple[str, str, int]] = set()
    aider_references: list[dict[str, Any]] = []

    def _collect_refs(relative: str, tags: list[Any]) -> None:
        for tag in tags:
            if getattr(tag, "kind", None) != "ref" or len(aider_references) >= MAX_SYMBOL_REFERENCES:
                continue
            name = str(getattr(tag, "name", "") or "")
            if not name:
                continue
            line = int(tag.line) + 1
            identity = (relative, name, line)
            if identity in seen_refs:
                continue
            seen_refs.add(identity)
            aider_references.append({
                "file": relative,
                "name": name,
                "line": line,
                "kind": "reference",
                "source": "aider-tree-sitter",
            })

    for relative, tags in tag_by_file.items():
        _collect_refs(relative, tags)
        if len(aider_references) >= MAX_SYMBOL_REFERENCES:
            break
    if filename_to_lang is not None and len(aider_references) < MAX_SYMBOL_REFERENCES:
        for relative in paths:
            path = root / relative
            if not path.is_file() or filename_to_lang(path.name):
                continue
            public_suffix = alias_suffix.get(path.suffix.casefold())
            if not public_suffix:
                continue
            try:
                aliased = list(repo.get_tags_raw(str(path.with_suffix(public_suffix)), relative))
            except (OSError, RuntimeError, ValueError):
                continue
            _collect_refs(relative, aliased)
            if len(aider_references) >= MAX_SYMBOL_REFERENCES:
                break
    return by_file, ranked_paths, aider_references


def _serialized_size(value: dict[str, Any]) -> int:


    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _compact_result(result: dict[str, Any], revision: str, query: str, max_chars: int,
                    file_items: list[dict[str, Any]], manifests: list[dict[str, Any]],
                    symbol_items: list[dict[str, Any]], edge_items: list[dict[str, Any]],
                    symbol_references: list[dict[str, Any]], impact: dict[str, list[str]]) -> dict[str, Any]:
    """Return a hard-bounded index while retaining paths for focused retrieval.

    The previous compact branch copied the complete impact lists.  On a broad
    query that made the supposedly smaller result larger than the requested
    limit.  Counts preserve the fact that data was omitted; bounded paths and
    references preserve the handles needed for a subsequent focused query.
    """
    query_preview = query[:256]
    compact: dict[str, Any] = {
        "schema": result["schema"],
        "revision": revision,
        "query": query_preview,
        "query_truncated": len(query_preview) < len(query),
        "file_count": len(file_items),
        "manifest_count": len(manifests),
        "symbol_count": len(symbol_items),
        "edge_count": len(edge_items),
        "symbol_reference_count": len(symbol_references),
        "impact_counts": {key: len(impact[key]) for key in ("matched", "dependencies", "dependents")},
        "files": [],
        "manifests": [],
        "symbol_references": [],
        "impact": {"matched": [], "dependencies": [], "dependents": []},
        "analysis": result["analysis"],
        "truncated": True,
    }

    def append_list(key: str, values: list[Any]) -> None:
        for item in values:
            candidate = dict(compact)
            candidate[key] = [*compact[key], item]
            if _serialized_size(candidate) > max_chars:
                break
            compact[key].append(item)

    append_list("files", [item["path"] for item in file_items[:12]])
    append_list("manifests", manifests[:8])
    for key in ("matched", "dependencies", "dependents"):
        for item in impact[key]:
            candidate = dict(compact)
            candidate["impact"] = {**compact["impact"], key: [*compact["impact"][key], item]}
            if _serialized_size(candidate) > max_chars:
                break
            compact["impact"][key].append(item)
    append_list("symbol_references", symbol_references)

    if _serialized_size(compact) <= max_chars:
        return compact
    # Keep a valid, useful envelope even when metadata itself consumes the
    # caller's unusually small budget. The revision/query are enough to issue
    # a focused follow-up; omitted counts are intentionally not fabricated.
    return {
        "schema": result["schema"],
        "revision": revision,
        "query": query_preview,
        "query_truncated": len(query_preview) < len(query),
        "truncated": True,
    }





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
    aider_result = _aider_symbols(root, paths, query)
    aider_by_file = aider_result[0] if aider_result else None
    aider_ranked_paths = aider_result[1] if aider_result else []
    aider_references = aider_result[2] if aider_result else []
    aider_rank = {path: index for index, path in enumerate(aider_ranked_paths)}
    known_paths = set(paths)
    file_items: list[dict[str, Any]] = []
    symbol_items: list[dict[str, Any]] = []
    edge_items: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    symbol_by_file: dict[str, list[str]] = {}
    for relative in paths:
        path = root / relative
        if not path.is_file() or root not in path.resolve().parents:
            continue
        symbols = (
            aider_by_file.get(relative, [])
            if aider_by_file is not None
            else _symbols(path, relative, query_tokens)
        )
        if aider_by_file is not None and not symbols:
            symbols = _symbols(path, relative, query_tokens)
        symbol_by_file[relative] = [str(item["name"]) for item in symbols]
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        imports = _local_imports(path, relative, known_paths)
        for item in imports:
            edge_items.append({"source": relative, **item})
        file_items.append({"path": relative, "bytes": size, "symbols": [item["name"] for item in symbols], "imports": imports})
        symbol_items.extend(symbols)
        if path.name in _MANIFESTS:
            manifests.append(_manifest(path, relative))

    matched_paths = {
        relative
        for relative in known_paths
        if query_tokens <= (_tokens(relative) | _tokens(" ".join(symbol_by_file.get(relative, []))))
    }
    dependents = {
        edge["source"]
        for edge in edge_items
        if edge.get("target") in matched_paths
    }
    dependencies = {
        edge["target"]
        for edge in edge_items
        if edge["source"] in matched_paths and edge.get("target")
    }
    if query_tokens:
        selected = matched_paths | dependencies | dependents
        file_items = [item for item in file_items if item["path"] in selected]
        symbol_items = [item for item in symbol_items if item["file"] in selected]
        edge_items = [edge for edge in edge_items if edge["source"] in selected or edge.get("target") in selected]
    file_items.sort(key=lambda item: (
        0 if item["path"] in matched_paths else 1,
        aider_rank.get(item["path"], len(aider_rank) + 1),
        item["path"],
    ))
    edge_items.sort(key=lambda item: (item["source"], item.get("target") or item["import"]))
    symbol_references = _symbol_call_candidates(root, paths, symbol_items, matched_paths, set(dependents), query)
    impact = {"matched": sorted(matched_paths), "dependencies": sorted(dependencies), "dependents": sorted(dependents)}

    result: dict[str, Any] = {
        "schema": "ai-core.mimo-repository-map/v1",
        "revision": revision,
        "query": query,
        "status_lines": status[:32],
        "files": file_items,
        "manifests": manifests[:32],
        "symbols": symbol_items,
        "edges": edge_items,
        "symbol_references": symbol_references,
        "aider_references": aider_references,
        "impact": impact,
        "analysis": {
            "mode": "bounded-static",
            "symbol_reference_semantics": "typed syntax candidates; unresolved binding and non-call references are not callers; verify with existing LSP or source",
            "semantic_lsp": "unavailable-in-harness",
            "unresolved_imports": sum(1 for edge in edge_items if not edge.get("resolved")),
            "aider_reference_count": len(aider_references),
            "aider_basis": (
                f"Aider RepoMap { _AIDER_REPOMAP_REVISION } get_tags/get_tags_raw/get_ranked_tags"
                if aider_result is not None
                else "Aider RepoMap unavailable; bounded legacy fallback"
            ),
        },
        "limits": {"max_chars": max_chars, "max_files": MAX_FILES, "max_symbols": MAX_SYMBOLS, "max_edges": MAX_EDGES},
        "truncated": False,
    }
    max_chars = max(2_000, min(int(max_chars), 24_000))
    result["limits"]["max_chars"] = max_chars
    for file_limit, symbol_limit in ((MAX_FILES, MAX_SYMBOLS), (48, 96), (24, 48), (12, 24), (6, 12)):
        encoded = _render(result, file_limit, symbol_limit)
        if len(encoded) <= max_chars:
            return json.loads(encoded)
    return _compact_result(
        result, revision, query, max_chars, file_items, manifests,
        symbol_items, edge_items, symbol_references, impact,
    )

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
        normalized = posixpath.normpath((parent / value).as_posix()) if value.startswith(".") else value.lstrip("./")
        if normalized in known_paths:
            candidates.append(normalized)
        target = next((candidate for candidate in candidates if candidate in known_paths), None)
        result.append({"import": value, "target": target, "resolved": target is not None})
    return result
