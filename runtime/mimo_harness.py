#!/usr/bin/env python3
"""MiMo-first local development harness.

The agent loop, MiMo tool catalogue, compaction, and trajectory semantics come
from the pinned ``mimoagent`` release. This module owns only the AI Core
adapter: exact token preflight, local Gate headers, Docker environment setup,
and a CoT-safe completion receipt. It is intentionally independent from the
DebugAI/Lord role and output contracts.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

MIMOAGENT_COMMIT = "c3df8469f250b15e7906487a6d52be4c1827a509"
DEFAULT_MODEL = "/models/MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf"
DEFAULT_CONTEXT_WINDOW = 16_384


class HarnessError(RuntimeError):
    """A fail-closed harness error that does not trigger a model generation."""

    def __init__(self, code: str, details: dict[str, Any] | None = None):
        self.code = code
        self.details = details or {}
        super().__init__(code)


def _request_kwargs(model_kwargs: dict[str, Any], query_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Build the exact chat body without client-only SDK options."""
    merged = dict(model_kwargs)
    merged.update(query_kwargs)
    for key in ("api_key", "base_url", "api_base", "timeout", "max_retries", "extra_headers"):
        merged.pop(key, None)
    return merged


def _context_window(value: int | str | None) -> int:
    """Return the configured model context without silently accepting junk."""
    if value is None:
        value = DEFAULT_CONTEXT_WINDOW
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise HarnessError("MIMO_CONTEXT_WINDOW_INVALID") from error
    if parsed < 1024 or parsed > 262_144:
        raise HarnessError("MIMO_CONTEXT_WINDOW_INVALID", {"context_window": parsed})
    return parsed


def _preflight_url(base_url: str) -> str:
    return base_url.rstrip("/") + "/chat/completions/input_tokens"


def preflight_budget(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    request_kwargs: dict[str, Any],
    expected_context_window: int | None = None,
    timeout: float = 30.0,
    wait_ms: int = 30000,
) -> dict[str, Any]:
    """Ask AI Core for native template/token accounting before generation.

    No character estimate is used for admission. A response with less output
    room than requested is rejected so the caller can compact or adjust the
    task deliberately; it is never silently clamped into a different task.
    """
    requested = request_kwargs.get("max_tokens")
    if type(requested) is not int or requested < 1:
        raise HarnessError("MIMO_OUTPUT_BUDGET_REQUIRED")
    payload = {"model": model, "messages": messages, **request_kwargs, "stream": False}
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "X-AI-Core-Client": "mimo-harness",
        "X-AI-Core-Wait-Ms": str(wait_ms),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(_preflight_url(base_url), data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        try:
            result = json.loads(error.read().decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            result = {}
        code = ((result.get("error") or {}).get("code") if isinstance(result, dict) else None)
        raise HarnessError(str(code or f"MIMO_PREFLIGHT_HTTP_{error.code}"), result if isinstance(result, dict) else {}) from error
    except (OSError, TimeoutError, json.JSONDecodeError) as error:
        raise HarnessError("MIMO_PREFLIGHT_UNAVAILABLE") from error
    if not isinstance(result, dict):
        raise HarnessError("MIMO_PREFLIGHT_INVALID")
    effective = result.get("effective_max_tokens")
    input_tokens = result.get("input_tokens")
    context_tokens = result.get("context_tokens")
    if any(type(value) is not int or value < 0 for value in (effective, input_tokens, context_tokens)):
        raise HarnessError("MIMO_PREFLIGHT_INVALID", result)
    if expected_context_window is not None and context_tokens != expected_context_window:
        raise HarnessError(
            "MIMO_CONTEXT_WINDOW_MISMATCH",
            {"configured_context_tokens": expected_context_window,
             "observed_context_tokens": context_tokens},
        )
    if effective < requested:
        raise HarnessError(
            "MIMO_CONTEXT_BUDGET_EXCEEDED",
            {"requested_max_tokens": requested, "effective_max_tokens": effective,
             "input_tokens": input_tokens, "context_tokens": context_tokens},
        )
    return result


def _safe_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove hidden reasoning fields from persisted receipts."""
    hidden = {"reasoning_content", "reasoning_signature", "encrypted_content", "thinking_blocks"}
    result = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        result.append({key: value for key, value in message.items() if key not in hidden})
    return result


def _prepare_workspace(source_repo: Path, work_repo: Path) -> str:
    """Clone the clean pinned source into the writable container workspace."""
    if not source_repo.is_dir():
        raise HarnessError("MIMO_SOURCE_REPOSITORY_NOT_FOUND")
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source_repo, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=source_repo, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise HarnessError("MIMO_SOURCE_GIT_UNAVAILABLE") from error
    if not revision or dirty:
        raise HarnessError("MIMO_SOURCE_NOT_CLEAN", {"revision": revision})
    work_repo.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(
            source_repo,
            work_repo,
            symlinks=True,
            copy_function=shutil.copy2,
            dirs_exist_ok=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise HarnessError("MIMO_WORKSPACE_PREPARE_FAILED") from error
    return revision


def _collect_candidate(work_repo: Path, candidate_dir: Path, revision: str) -> dict[str, Any]:
    """Persist only the isolated candidate patch and status, never the source Repo."""
    candidate_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["git", "add", "--intent-to-add", "--", "."],
            cwd=work_repo,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        patch = subprocess.check_output(
            ["git", "diff", "--binary", revision], cwd=work_repo, stderr=subprocess.DEVNULL
        )
        status = subprocess.check_output(
            ["git", "status", "--short"], cwd=work_repo, text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise HarnessError("MIMO_CANDIDATE_COLLECTION_FAILED") from error
    patch_path = candidate_dir / "candidate.patch"
    status_path = candidate_dir / "candidate.status"
    patch_path.write_bytes(patch)
    status_path.write_text(status, encoding="utf-8")
    return {"revision": revision, "patch": str(patch_path), "status": str(status_path), "bytes": len(patch)}


def build_receipt(
    agent: Any,
    status: str,
    message: str,
    *,
    task: str,
    preflight: list[dict[str, Any]],
    generation: dict[str, Any],
    capability_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    stats = getattr(agent.model, "token_stats", None)
    return {
        "schema": "ai-core.mimo-harness-receipt/v1",
        "public_asset": {"name": "mimoagent", "revision": MIMOAGENT_COMMIT},
        "model": getattr(getattr(agent.model, "config", None), "model_name", DEFAULT_MODEL),
        "task": task,
        "status": status,
        "message": message,
        "steps": getattr(agent, "_steps_taken", None),
        "model_calls": getattr(agent.model, "n_calls", None),
        "compactions": getattr(agent, "_compact_count", None),
        "token_usage": {
            "input_tokens": getattr(stats, "input_tokens", None),
            "output_tokens": getattr(stats, "output_tokens", None),
            "cache_read_tokens": getattr(stats, "cache_read_tokens", None),
            "cache_creation_tokens": getattr(stats, "cache_creation_tokens", None),
        },
        "generation": generation,
        "preflight": preflight,
        # Additive public capability evidence; no hidden reasoning is stored.
        "capability_profile": capability_profile or {},
        "messages": _safe_messages(getattr(agent, "messages", [])),
    }


def run_task(
    *,
    task: str,
    repo: str,
    base_url: str,
    api_key: str,
    model_name: str = DEFAULT_MODEL,
    step_limit: int = 32,
    max_tokens: int = 512,
    temperature: float = 1.0,
    context_window: int | None = None,
    timeout: float = 3600.0,
    receipt_path: str | None = None,
) -> dict[str, Any]:
    """Run one MiMo task in the pinned public native loop and Docker sandbox."""
    try:
        from mimoagent.agents.mimocode import MimocodeAgent, MimocodeAgentConfig
        from mimoagent.tools.mimocode import MIMOCODE_CORE_TOOL_NAMES
        from mimoagent.environments.local import LocalEnvironment
        from mimoagent.models.openai_chat import OpenAIChatModel
    except ImportError as error:
        raise HarnessError("MIMOAGENT_DEPENDENCY_UNAVAILABLE") from error

    agent_ref: Any = None
    context_window = _context_window(
        context_window if context_window is not None else os.environ.get("MIMO_CONTEXT_WINDOW")
    )

    class BudgetedOpenAIChatModel(OpenAIChatModel):
        def query(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            call_kwargs = _request_kwargs(self.config.model_kwargs, kwargs)
            is_compaction = not kwargs
            if is_compaction:
                # The pinned public agent uses a plain model query for its
                # summary turn. Reserve a bounded summary budget so the
                # native preflight can admit compaction near the window edge.
                call_kwargs["max_tokens"] = min(int(call_kwargs["max_tokens"]), 512)
            try:
                result = preflight_budget(
                    base_url=self.config.model_kwargs.get("base_url") or self.config.base_url or base_url,
                    api_key=self.config.model_kwargs.get("api_key") or self.config.api_key or api_key,
                    model=self.config.model_name,
                    messages=messages,
                    request_kwargs=call_kwargs,
                    expected_context_window=context_window,
                    timeout=min(timeout, 60.0),
                )
            except HarnessError as error:
                if (
                    error.code != "MIMO_CONTEXT_BUDGET_EXCEEDED"
                    or is_compaction
                    or agent_ref is None
                ):
                    raise
                before = getattr(agent_ref, "_compact_count", 0)
                agent_ref._do_compact()
                if getattr(agent_ref, "_compact_count", 0) <= before:
                    raise
                messages = agent_ref.messages
                result = preflight_budget(
                    base_url=self.config.model_kwargs.get("base_url") or self.config.base_url or base_url,
                    api_key=self.config.model_kwargs.get("api_key") or self.config.api_key or api_key,
                    model=self.config.model_name,
                    messages=messages,
                    request_kwargs=call_kwargs,
                    expected_context_window=context_window,
                    timeout=min(timeout, 60.0),
                )
                result["phase"] = "tool_turn_after_compaction"
            result.setdefault("phase", "compaction" if is_compaction else "tool_turn")
            preflights.append(result)
            return super().query(messages, **kwargs)

    source = Path(os.environ.get("MIMO_SOURCE_DIR", "/source")).resolve()
    work = Path(repo).resolve()
    if work != Path("/workspace"):
        raise HarnessError("MIMO_REPOSITORY_MUST_BE_CONTAINER_WORKSPACE")
    revision = _prepare_workspace(source, work)
    candidate_dir = Path(os.environ.get("MIMO_CANDIDATE_DIR", "/candidate")).resolve()
    preflights: list[dict[str, Any]] = []
    tool_names = tuple(dict.fromkeys((*MIMOCODE_CORE_TOOL_NAMES, "compact")))
    compaction_buffer = min(1024, max(256, context_window // 16))
    capability_profile = {
        "schema": "ai-core.mimo-capability-profile/v1",
        "public_asset": {"name": "mimoagent", "revision": MIMOAGENT_COMMIT},
        "tool_catalogue": list(tool_names),
        "native_tool_loop": True,
        "model_decided_compaction": {
            "enabled": True,
            "context_window": context_window,
            "buffer_tokens": compaction_buffer,
            "threshold_tokens": context_window - compaction_buffer,
            "adapter_retry_limit": 1,
        },
        "trajectory_state": True,
        "native_token_preflight": True,
        "context_window_configured": context_window,
        "container_execution": {"workspace": "/workspace", "node_host_execution": False},
    }
    model = BudgetedOpenAIChatModel(
        model_name=model_name,
        model_kwargs={
            "base_url": base_url,
            "api_key": api_key,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "extra_headers": {"X-AI-Core-Client": "mimo-harness"},
        },
        timeout=timeout,
        max_retries=0,
    )
    # The harness process itself is the Docker component. The compose profile
    # mounts the source read-only and clones it into /workspace; LocalEnvironment therefore
    # cannot reach the host filesystem or create nested containers.
    env = LocalEnvironment(cwd="/workspace", timeout=300)
    env.start()
    agent = MimocodeAgent(
        model=model,
        env=env,
        config_class=MimocodeAgentConfig,
        step_limit=step_limit,
        compaction_context_window=context_window,
        compaction_buffer_tokens=compaction_buffer,
        compaction_threshold_tokens=context_window - compaction_buffer,
        context_usage_warn_fraction=0.82,
        show_context_usage=True,
        tools=[{"tool": name} for name in tool_names],
        msg_path=None,
    )
    agent_ref = agent
    started = time.monotonic()
    try:
        status, message = agent.run(task)
        receipt = build_receipt(
            agent,
            status,
            message,
            task=task,
            preflight=preflights,
            generation={"temperature": temperature, "max_tokens": max_tokens, "stream": False},
            capability_profile=capability_profile,
        )
        receipt["source_revision"] = revision
        receipt["candidate"] = _collect_candidate(work, candidate_dir, revision)
        receipt["wall_seconds"] = round(time.monotonic() - started, 3)
        if receipt_path:
            Path(receipt_path).write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        return receipt
    finally:
        cleanup = getattr(env, "cleanup", None)
        if callable(cleanup):
            cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the pinned local MiMo development harness")
    parser.add_argument("--task", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--base-url", default=os.environ.get("AI_CORE_BASE_URL", "http://127.0.0.1:18189/v1"))
    parser.add_argument("--api-key", default=os.environ.get("AI_CORE_API_KEY", ""))
    parser.add_argument("--model", default=os.environ.get("MIMO_MODEL", DEFAULT_MODEL))
    parser.add_argument("--step-limit", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--context-window", type=int, default=None)
    parser.add_argument("--receipt", default=None)
    args = parser.parse_args()
    try:
        receipt = run_task(
            task=args.task, repo=args.repo, base_url=args.base_url, api_key=args.api_key,
            model_name=args.model,
            step_limit=args.step_limit, max_tokens=args.max_tokens, temperature=args.temperature,
            context_window=args.context_window,
            receipt_path=args.receipt,
        )
    except HarnessError as error:
        print(json.dumps({"schema": "ai-core.mimo-harness-error/v1", "code": error.code, "details": error.details}, ensure_ascii=False))
        return 2
    print(json.dumps({key: value for key, value in receipt.items() if key != "messages"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
