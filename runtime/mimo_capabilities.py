"""On-demand development capability discovery for the local MiMo harness.

The public MiMoCode implementation uses exact/alias matching followed by
relevance ranking and loads skill content only after selection.  This module
adapts that small, useful part for AI Core.  It does not create an agent loop,
persist a second state machine, or access paths outside the mounted workspace.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import hashlib
import math
import json
from pathlib import Path
from typing import Any


SUPERPOWERS_REVISION = "522986dabe61efd8bee711a6ffe30df679cf6195"
MIMOCODE_REVISION = "044040f973cdcfbc0dc56ca89e68e1930e305ddc"
MAX_RESULTS = 3
MAX_CONTENT_CHARS = 8_000
STOP_WORDS = {
    "a", "action", "an", "and", "audience", "for", "from", "in", "input", "of", "on",
    "output", "the", "to", "with",
}
BM25_K1 = 1.5
BM25_LENGTH_NORMALIZATION = 0.75
BM25_IDF_SMOOTHING = 0.5
BM25_SCORE_WEIGHT = 0.55
QUERY_COVERAGE_WEIGHT = 0.35
SCORE_PRECISION = 4
STEM_MIN_LENGTH = 3
# The public systematic-debugging description says "test failure". Observed
# failure text says "failing" or "failed". These are the same selection term.
_FAILURE_STEMS = {
    "fail": "fail",
    "failed": "fail",
    "failing": "fail",
    "failure": "fail",
}


@dataclass(frozen=True)
class Capability:
    name: str
    aliases: tuple[str, ...]
    description: str
    content: str
    source: str
    revision: str
    path: str | None = None
    total_chars: int | None = None
    next_offset: int | None = None
    skill_files: tuple[str, ...] = ()


_BUILTIN = (
    Capability(
        name="repository-debug",
        aliases=("code investigation", "debug", "repo analysis"),
        description="Trace a defect through a repository, dependencies, callers, tests, and runtime evidence.",
        content=(
            "Start with the repository tree and package manifests. Locate the failing symbol, "
            "trace direct callers and reverse dependencies, then read only relevant source and tests. "
            "Read the complete error and stack with paths and codes. Reproduce the public failure with exact steps; inspect recent diffs, dependencies and configuration. Trace inputs and outputs across the failing component boundary. State the smallest hypothesis, change the "
            "narrowest file, and rerun the public test plus a separate boundary check."
        ),
        source="MiMoCode skill discovery plus native read/grep/glob/bash/edit tools; adapted guidance: Superpowers systematic-debugging@522986dabe61efd8bee711a6ffe30df679cf6195 (MIT)",
        revision=MIMOCODE_REVISION,
    ),
    Capability(
        name="root-cause-analysis",
        aliases=("causal debugging", "failure diagnosis", "regression analysis", "root cause", "assertion"),
        description="Separate symptom, trigger, mechanism, and contributing configuration from a real failure.",
        content=(
            "Preserve the original failure and its inputs. Compare the observed output with the contract, "
            "identify the first divergent state and its upstream source. Record exact errors, reproducible steps, recent changes and evidence at component boundaries; test one causal hypothesis at a time. Do not repair "
            "a symptom by weakening validation. Keep successful work and use failure evidence for local correction."
        ),
        source="MiMoCode super-research root-cause reference pattern; adapted guidance: Superpowers systematic-debugging@522986dabe61efd8bee711a6ffe30df679cf6195 (MIT)",
        revision=MIMOCODE_REVISION,
    ),
    Capability(
        name="test-and-verify",
        aliases=("testing", "holdout", "verification", "quality check"),
        description="Use a narrow public test, an independent boundary check, and a protected holdout to validate a change.",
        content=(
            "Run the smallest relevant public test first. Inspect the changed-file boundary, then run an "
            "independent case that was not used to write the patch. Preserve the exact command and result. "
            "Match each completion claim to a relevant fresh test command, exit code and failure count; distinguish a changed file from a verified fix. A model-generated test passing is insufficient when an independent oracle is available."
        ),
        source="MiMoCode skill/eval workflow pattern and native bash tool; adapted guidance: Superpowers verification-before-completion@522986dabe61efd8bee711a6ffe30df679cf6195 (MIT)",
        revision=MIMOCODE_REVISION,
    ),
    Capability(
        name="context-recovery",
        aliases=("checkpoint", "memory", "long task", "continuation"),
        description="Keep long development work resumable with compact state, current goal, and bounded context injection.",
        content=(
            "Keep the original request, current repository revision, candidate changes, latest test result, "
            "and the next unfinished action. Retrieve only the relevant checkpoint or memory slice; do not "
            "inject the complete history. Compact at the configured context boundary and continue from the saved state."
        ),
        source="MiMoCode checkpoint, memory, and context-budget implementation pattern",
        revision=MIMOCODE_REVISION,
    ),
)


def _tokens(value: str) -> list[str]:
    spaced = re.sub(r"([a-z\d])([A-Z])", r"\1 \2", value)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    normalized = spaced.casefold()
    words = re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
    tokens: list[str] = []
    for word in words:
        if not word or word in STOP_WORDS:
            continue
        if re.fullmatch(r"[\u3400-\u9fff]+", word):
            tokens.extend(word if len(word) == 1 else word[index:index + 2] for index in range(len(word) - 1))
            continue
        if len(word) > STEM_MIN_LENGTH and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        word = _FAILURE_STEMS.get(word, word)
        tokens.append(word)
    return tokens


def _explicitly_mentions(query: str, value: str) -> bool:
    normalized_query = query.casefold().strip()
    normalized = value.casefold().strip()
    if normalized_query == normalized:
        return True
    if re.search(r"[\u3400-\u9fff]", normalized):
        return normalized in normalized_query
    return bool(re.search(
        rf"(?:^|[^\w]){re.escape(normalized)}(?:$|[^\w])",
        normalized_query,
        flags=re.UNICODE,
    ))


def _frontmatter_value(text: str, key: str) -> str | None:
    for line in text.splitlines()[:32]:
        if line.startswith(f"{key}:"):
            value = line.split(":", 1)[1].strip().strip('"').strip("'")
            return value or None
    return None


class CapabilityCatalog:
    """Bounded, workspace-only catalog with on-demand content loading."""

    def __init__(self, workspace: str | Path, public_roots: tuple[str | Path, ...] = ()):
        self.public_roots = tuple(Path(root).resolve() for root in public_roots)
        self.workspace = Path(workspace).resolve()
        self._entries: dict[str, Capability] = {item.name: item for item in _BUILTIN}
        self._local_metadata = {}
        self._public_assets: dict[str, tuple[Path, dict[str, str]]] = {}
        self.collisions = []
        self._discover_local()

    @staticmethod
    def _pinned_file(base: Path, relative: str, expected: str) -> tuple[Path, bytes] | None:
        # A public skill is data, never execution authority. Only admit files
        # named by the image's fixed, reviewed asset manifest, with exact bytes.
        if not isinstance(relative, str) or not isinstance(expected, str):
            return None
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts or not re.fullmatch(r"[0-9a-f]{64}", expected):
            return None
        try:
            file = base / rel
            resolved = file.resolve(strict=True)
            if resolved != file or base not in resolved.parents or not resolved.is_file():
                return None
            raw = resolved.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                return None
            return resolved, raw
        except (OSError, ValueError):
            return None

    def _discover_local(self) -> None:
        roots = (
            (self.workspace / ".mimocode" / "skills", "workspace SKILL.md", "workspace-unloaded"),
            (self.workspace / ".agents" / "skills", "workspace SKILL.md", "workspace-unloaded"),
            (self.workspace / "skills", "workspace SKILL.md", "workspace-unloaded"),
        )
        self._entries = {item.name: item for item in _BUILTIN}
        self._public_assets = {}
        self.collisions = []
        reserved = set()
        # Manifest belongs to the configured public image mount, never repo input.
        for root in self.public_roots:
            try:
                manifest = json.loads((root / "public-skill-sources.json").read_text(encoding="utf-8"))
                if not isinstance(manifest, dict):
                    continue
            except (OSError, ValueError):
                continue
            for name, entry in sorted(manifest.items()):
                if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
                    continue
                reserved.add(name)
                if not isinstance(entry, dict) or not all(isinstance(entry.get(k), str) for k in ("source", "revision", "upstream")):
                    continue
                files = entry.get("files")
                if not isinstance(files, dict) or "SKILL.md" not in files or len(files) > 11:
                    continue
                base = root / name
                admitted = self._pinned_file(base, "SKILL.md", files["SKILL.md"])
                if admitted is None:
                    continue
                skill, raw = admitted
                # Derive metadata from the same bytes that passed the pinned
                # digest. Avoid a second full read and unauthenticated metadata
                # if the file changes between reads. Match read_text's universal
                # newline behavior before applying the existing character bound.
                text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")[:8192]
                if _frontmatter_value(text, "name") != name or name in self._entries:
                    continue
                source = f"{entry['source']} ({entry['revision']}); {entry['upstream']}"
                description = _frontmatter_value(text, "description") or "Pinned public development skill."
                self._entries[name] = Capability(name, (), description, "", source, entry["revision"], str(skill))
                self._public_assets[name] = (base, files)
        seen = set()
        for root, source, revision in roots:
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("SKILL.md"))[:64]:
                try:
                    resolved = path.resolve(strict=True)
                    if self.workspace not in resolved.parents:
                        raise ValueError("skill outside allowed roots")
                    resolved.relative_to(root.resolve(strict=True))
                    stat = resolved.stat()
                    stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                    seen.add(resolved)
                    cached = self._local_metadata.get(resolved)
                    if cached is not None and cached[0] == stamp:
                        text = cached[1]
                    else:
                        with resolved.open(encoding="utf-8", errors="replace") as stream:
                            text = stream.read(8192)
                        self._local_metadata[resolved] = (stamp, text)
                except (OSError, ValueError):
                    continue
                name = _frontmatter_value(text, "name") or resolved.parent.name
                description = _frontmatter_value(text, "description") or "Workspace-provided development skill."
                if name in self._entries or name in reserved:
                    self.collisions.append(name)
                    continue
                self._entries[name] = Capability(
                    name=name, aliases=(), description=description, content="",
                    source=source, revision=revision, path=str(resolved),
                )
        self._local_metadata = {key: value for key, value in self._local_metadata.items() if key in seen}

    def summary(self) -> list[dict[str, Any]]:
        return [
            {"name": item.name, "description": item.description, "source": item.source, "revision": item.revision}
            for item in sorted(self._entries.values(), key=lambda value: value.name)
        ]

    def search(self, query: str, limit: int = MAX_RESULTS) -> list[dict[str, Any]]:
        self._discover_local()
        entries = list(self._entries.values())
        exact: list[tuple[float, Capability, str]] = []
        for item in entries:
            labels = (item.name, *item.aliases)
            if any(_explicitly_mentions(query, value) for value in labels):
                exact.append((1.0, item, f"The query explicitly mentions the skill ID, name, or alias for {item.name}."))

        query_tokens = list(dict.fromkeys(_tokens(query)))
        documents = [_tokens(" ".join((item.name, *item.aliases, item.description))) for item in entries]
        average_length = sum(len(document) for document in documents) / len(documents) if documents else 1.0
        scores: list[float] = []
        for document in documents:
            score = 0.0
            for token in query_tokens:
                frequency = document.count(token)
                if frequency == 0:
                    continue
                document_frequency = sum(token in candidate for candidate in documents)
                inverse_document_frequency = math.log(
                    1 + (len(documents) - document_frequency + BM25_IDF_SMOOTHING) /
                    (document_frequency + BM25_IDF_SMOOTHING)
                )
                score += inverse_document_frequency * (
                    (frequency * (BM25_K1 + 1)) /
                    (frequency + BM25_K1 * (1 - BM25_LENGTH_NORMALIZATION +
                                             BM25_LENGTH_NORMALIZATION * (len(document) / average_length)))
                )
            scores.append(score)

        maximum = max(scores, default=0.0)
        exact_ids = {item.name for _, item, _ in exact}
        ranked: list[tuple[float, Capability, str]] = []
        for index, item in enumerate(entries):
            if scores[index] <= 0:
                continue
            coverage = sum(token in documents[index] for token in query_tokens) / (len(query_tokens) or 1)
            score = (scores[index] / maximum) * BM25_SCORE_WEIGHT + coverage * QUERY_COVERAGE_WEIGHT if maximum else 0.0
            matched = [token for token in query_tokens if token in _tokens(item.description)]
            ranked.append((round(score, SCORE_PRECISION), item,
                           "The skill description matches these query terms: " + ", ".join(matched) + "."))
        ranked.sort(key=lambda row: (-row[0], row[1].name))
        rows = [*exact, *(row for row in ranked if row[1].name not in exact_ids)]
        return [
            {
                "capability_id": item.name,
                "name": item.name,
                "score": score,
                "reason": reason,
                "source": item.source,
                "revision": item.revision,
                "loadable": True,
            }
            for score, item, reason in rows[: max(1, min(limit, MAX_RESULTS))]
        ]

    def load(
        self,
        name: str,
        offset: int = 0,
        revision: str | None = None,
        *,
        max_content_chars: int | None = None,
    ) -> Capability | None:
        self._discover_local()
        page_chars = MAX_CONTENT_CHARS if max_content_chars is None else max_content_chars
        if type(page_chars) is not int or page_chars < 1:
            return None
        if type(offset) is not int or offset < 0 or (offset and not revision):
            return None
        item = self._entries.get(name)
        if item is None:
            return None
        if item.path is None:
            return item if offset == 0 and revision in (None, item.revision) else None
        try:
            resolved = Path(item.path).resolve(strict=True)
            if not any((resolved == root or root in resolved.parents) for root in (self.workspace, *self.public_roots)):
                return None
            if resolved != Path(item.path).resolve():
                return None
            raw = resolved.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if name in self._public_assets and self._public_assets[name][1]["SKILL.md"] != digest:
                return None
            version = "sha256:" + digest
            # A search result carries the pinned public/workspace discovery
            # revision. Accept that value only for the first page; later
            # pages remain bound to the content hash returned by this load.
            discovery_revision = item.revision
            allowed_revisions = (version,) if offset else (version, discovery_revision)
            if revision is not None and revision not in allowed_revisions:
                return None
            content = raw.decode("utf-8", errors="replace")
            if offset > len(content):
                return None
        except (OSError, ValueError):
            return None
        end = min(len(content), offset + page_chars)
        skill_files: list[str] = []
        if name in self._public_assets:
            base, files = self._public_assets[name]
            for relative, expected in sorted(files.items()):
                admitted = self._pinned_file(base, relative, expected)
                if admitted is None:
                    return None
                target, _ = admitted
                if relative != "SKILL.md":
                    skill_files.append(str(target))
            return Capability(item.name, item.aliases, item.description, content[offset:end], item.source,
                              version, str(resolved), len(content), end if end < len(content) else None,
                              tuple(skill_files))
        try:
            base = resolved.parent
            for candidate in sorted(base.rglob("*")):
                if len(skill_files) >= 10 or not candidate.is_file() or candidate.name == "SKILL.md":
                    continue
                target = candidate.resolve(strict=True)
                if target.parent == base or base in target.parents:
                    skill_files.append(str(target))
        except OSError:
            skill_files = []
        return Capability(item.name, item.aliases, item.description, content[offset:end], item.source,
                          version, str(resolved), len(content), end if end < len(content) else None,
                          tuple(skill_files))


def capability_search_payload(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build the bounded public search response with a load handoff.

    MiMoCode keeps discovery and loading separate. The handoff is metadata,
    not an automatic load: the model still decides whether the top result is
    relevant, but it does not have to reconstruct the exact identifier and
    revision before calling ``skill_load``.
    """
    if not isinstance(results, list):
        raise ValueError("capability search results must be a list")
    payload: dict[str, Any] = {
        "schema": "ai-core.mimo-capability-search/v1",
        "status": "matched" if results else "no_match",
        "results": results,
    }
    if results:
        selected = results[0]
        if not isinstance(selected, dict):
            raise ValueError("capability search result must be an object")
        name = selected.get("capability_id") or selected.get("name")
        revision = selected.get("revision")
        if isinstance(name, str) and name and isinstance(revision, str) and revision:
            payload["recommended_load"] = {
                "tool": "skill_load",
                "name": name,
                "revision": revision,
                "instruction": "Load this selected capability only if it matches the task.",
            }
    return payload
