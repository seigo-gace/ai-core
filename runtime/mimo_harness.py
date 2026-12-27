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
from datetime import datetime, timezone
import faulthandler
import json
import re
import os
import signal
import stat
import subprocess
import shutil
import sys
import time
import tempfile
import hashlib
import importlib.util
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

if __package__:
    from .mimo_supervision import (
        SupervisionInterrupt,
        atomic_write_bytes,
        atomic_write_text,
        publish_checkpoint,
        supervision_fields,
    )
else:
    from mimo_supervision import (
        SupervisionInterrupt,
        atomic_write_bytes,
        atomic_write_text,
        publish_checkpoint,
        supervision_fields,
    )
if __package__:
    from .mimo_public_inference import (
        build_stage1_inference_support_wire,
        completion_verification_guidance,
        failure_recovery_guidance,
        select_effort_profile,
    )
else:
    from mimo_public_inference import (
        build_stage1_inference_support_wire,
        completion_verification_guidance,
        failure_recovery_guidance,
        select_effort_profile,
    )

MIMOAGENT_COMMIT = "c3df8469f250b15e7906487a6d52be4c1827a509"
EFFGEN_COMMIT = "37de05a6b4ed01c90ee38b9c254a162927ca2ac2"
DEFAULT_MODEL = "/models/MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf"
DEFAULT_CONTEXT_WINDOW = 16_384
DEFAULT_TOOL_OUTPUT_BYTES = 16_384
DEFAULT_READ_MAX_VIEW_LINES = 1_200
DEFAULT_BASH_MAX_OUTPUT_LINES = 800
DEFAULT_ADAPTIVE_MAX_STEPS = 32
DEFAULT_ADAPTIVE_COMPACTION_FRACTION = 0.90
DEFAULT_TERMINATION_GRACE_SECONDS = 20.0
# Pinned mimoagent's public native catalogue. Keep this import-free so the
# offline receipt and contract helpers remain usable before the image loads
# the optional public package.
_MIMOCODE_CORE_TOOL_NAMES = ("bash", "read", "write", "edit", "grep", "glob", "task")
# Aider's ``auto_test`` only runs when a repository test command is configured.
# Keep the same opt-in-by-task behavior, but never accept arbitrary shell text
# from a project file or model output as an execution policy.
_POST_EDIT_TEST_SIGNALS = ("test", "tests", "pytest", "regression", "verify", "検証", "テスト")
_FOCUSED_TEST_SIGNALS = ("focused", "related", "relevant", "targeted", "specific", "局所", "関連", "対象")
_REPOSITORY_TEST_SIGNALS = ("repository test", "repo test")
_UNSAFE_VALIDATION_CHARS = frozenset(";&|<>`$\n\r")
# MiMo Code applies a bounded, reversible projection to completed tool
# results before a compaction request. Keep the exact output in the existing
# observation archive; this is a context projection, not evidence deletion.
COMPACTION_TOOL_RESULT_LIMIT = 8_192

COMPACTION_RETRY_CODES = frozenset({"MIMO_CONTEXT_BUDGET_EXCEEDED", "LOCAL_CHAT_CONTEXT_INSUFFICIENT"})

def _is_compaction_retryable(code: str) -> bool:
    return code in COMPACTION_RETRY_CODES


def _positive_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _model_request_timeout(
    configured_timeout: float,
    *,
    outer_timeout: float | None = None,
    termination_grace: float | None = None,
) -> float:
    """Keep one public model request inside the existing outer-stop contract.

    The external ``timeout --kill-after`` wrapper owns the wall budget. When
    it is configured, the public OpenAI-compatible client must return before
    the wrapper's grace period expires so the existing SIGTERM checkpoint and
    receipt path can run. Without that wrapper, preserve the caller's public
    client timeout unchanged.
    """
    if configured_timeout <= 0:
        raise ValueError("configured_timeout must be positive")
    if outer_timeout is None:
        return configured_timeout
    if outer_timeout <= 0:
        raise ValueError("outer_timeout must be positive")
    grace = DEFAULT_TERMINATION_GRACE_SECONDS if termination_grace is None else termination_grace
    if grace <= 0:
        raise ValueError("termination_grace must be positive")
    # Keep one second for Python signal delivery and receipt publication after
    # the model request returns, while never creating a zero timeout.
    available = max(1.0, outer_timeout - grace - 1.0)
    return min(configured_timeout, available)


def _next_adaptive_step_limit(current: int, maximum: int) -> int:
    """Return a bounded extension after a productive tool turn."""
    if current < 1 or maximum < current:
        raise ValueError("invalid adaptive step limits")
    growth = max(2, min(8, current // 2))
    return min(maximum, current + growth)


def _adaptive_compaction_threshold(context_window: int, warning_fraction: float, buffer_tokens: int) -> int:
    if type(context_window) is not int or context_window < 1024:
        raise ValueError("invalid context window")
    if not isinstance(warning_fraction, (int, float)) or not 0 < warning_fraction < 1:
        raise ValueError("invalid compaction fraction")
    if type(buffer_tokens) is not int or buffer_tokens < 0:
        raise ValueError("invalid compaction buffer")
    return max(1, min(
        context_window - buffer_tokens,
        int(context_window * warning_fraction),
    ))


def _adaptive_compaction_input_threshold(context_window: int, output_budget: int,
                                         buffer_tokens: int) -> int:
    """Trigger before the next turn cannot admit its current output budget."""
    if type(context_window) is not int or context_window < 1024:
        raise ValueError("invalid context window")
    if type(output_budget) is not int or output_budget < 1:
        raise ValueError("invalid output budget")
    if type(buffer_tokens) is not int or buffer_tokens < 0:
        raise ValueError("invalid compaction buffer")
    return max(1, context_window - output_budget - buffer_tokens)


def _next_adaptive_output_budget(current: int, baseline: int, context_window: int) -> int:
    """Increase output capacity only after a length-ended tool turn."""
    if type(current) is not int or type(baseline) is not int or type(context_window) is not int:
        raise ValueError("invalid output budget values")
    if current < 1 or baseline < 1 or context_window < baseline:
        raise ValueError("invalid output budget values")
    ceiling = max(baseline, context_window // 4)
    return min(ceiling, max(baseline, current * 2))


MAX_LENGTH_BUDGET_RECOVERIES = 2



def _adaptive_failure_output_budget(current: int, baseline: int, context_window: int,
                                     failed_tools: int, new_observations: int) -> int:
    """Reallocate output only after a distinct executed failure observation."""
    if type(failed_tools) is not int or type(new_observations) is not int:
        raise ValueError("invalid failure observation counts")
    if failed_tools < 0 or new_observations < 0:
        raise ValueError("invalid failure observation counts")
    if failed_tools == 0 or new_observations == 0:
        return current
    return _next_adaptive_output_budget(current, baseline, context_window)

def _adaptive_effort_plan(task: str, step_limit: int, max_step_limit: int,
                          max_tokens: int, context_window: int) -> dict[str, Any]:
    """Compatibility entry point for the public effort-level adapter."""
    return select_effort_profile(task, step_limit, max_step_limit, max_tokens, context_window)


def _safe_validation_command(command: str) -> str | None:
    """Accept only a bounded test entrypoint for Aider-style post-edit checks.

    The command executes inside the already isolated LocalEnvironment. Shell
    composition is still rejected here: a repository's arbitrary script text
    must not silently become a new Harness policy.
    """
    if not isinstance(command, str):
        return None
    command = command.strip()
    if not command or any(char in command for char in _UNSAFE_VALIDATION_CHARS):
        return None
    tokens = command.split()
    if not tokens:
        return None
    if tokens[0] == "npm":
        if len(tokens) == 2 and tokens[1] == "test":
            return command
        if len(tokens) == 3 and tokens[1] == "run" and (
            tokens[2] == "test" or tokens[2].startswith("test:")
        ):
            return command
        return None
    if tokens[0] == "pytest":
        return command
    if tokens[:3] in (["python", "-m", "pytest"], ["python3", "-m", "pytest"]):
        return command
    if tokens[0] == "node" and len(tokens) >= 2 and tokens[1] == "--test":
        return command
    if tokens[0] == "go" and tokens[1:] == ["test", "./..."]:
        return command
    if tokens[0] == "cargo" and tokens[1:] == ["test"]:
        return command
    return None


def _explicit_validation_command(task: str) -> str | None:
    """Extract only an explicitly requested, bounded test command.

    Aider receives ``test_cmd`` from its caller; it does not infer a full
    repository test from package metadata. Preserve that property for focused
    MiMo tasks by accepting a command in backticks or immediately after a
    test-action verb, then passing it through the same allowlist.
    """
    if not isinstance(task, str):
        return None
    candidates = re.findall(r"`([^`]+)`", task)
    candidates.extend(re.findall(
        r"(?:run|execute|rerun|using|with)\s+((?:npm\s+(?:test|run\s+test(?::[\w.-]+)?)|"
        r"pytest(?:\s+[^\s,.;]+)*|python3?\s+-m\s+pytest(?:\s+[^\s,.;]+)*|"
        r"node\s+--test(?:\s+[^\s,.;]+)*|go\s+test\s+\./\.\.\.|cargo\s+test))",
        task,
        flags=re.IGNORECASE,
    ))
    for candidate in candidates:
        command = _safe_validation_command(candidate)
        if command:
            return command
    return None


def _declared_npm_validation_command(workspace: Path, command: str) -> str | None:
    """Admit an npm test entrypoint only when package metadata declares it.

    The command text is not an authorization source. The existing isolated
    BashTool remains the execution boundary, while this check prevents a task
    or environment variable from selecting an undeclared package script.
    """
    tokens = command.split()
    if tokens == ["npm", "test"]:
        script_name = "test"
    elif len(tokens) == 3 and tokens[:2] == ["npm", "run"] and re.fullmatch(
        r"test:[A-Za-z0-9._-]+", tokens[2]
    ):
        script_name = tokens[2]
    else:
        return command
    package = workspace / "package.json"
    try:
        payload = json.loads(package.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    scripts = payload.get("scripts") if isinstance(payload, dict) else None
    if not isinstance(scripts, dict):
        return None
    value = scripts.get(script_name)
    return command if isinstance(value, str) and value.strip() else None


def _select_post_edit_validation_command(workspace: Path, task: str) -> str | None:
    """Select one declared repository test entrypoint without inventing a loop.

    This is the narrow integration point for Aider's ``auto_test`` behavior:
    only implementation tasks that ask for verification get a post-edit run,
    and package metadata contributes the fixed ``npm test`` entrypoint rather
    than arbitrary script contents.
    """
    if not isinstance(task, str) or not any(signal in task.casefold() for signal in _POST_EDIT_TEST_SIGNALS):
        return None
    configured_raw = os.environ.get("MIMO_VALIDATION_COMMAND", "").strip()
    configured = _safe_validation_command(configured_raw)
    if configured_raw and not configured:
        return None
    if configured:
        return _declared_npm_validation_command(workspace, configured)
    explicit = _explicit_validation_command(task)
    if explicit:
        return _declared_npm_validation_command(workspace, explicit)
    task_folded = task.casefold()
    if any(signal in task_folded for signal in _FOCUSED_TEST_SIGNALS):
        if any(signal in task_folded for signal in _REPOSITORY_TEST_SIGNALS):
            return _declared_npm_validation_command(workspace, "npm test")
        return None
    return _declared_npm_validation_command(workspace, "npm test")


def _with_post_edit_validation(outcome: Any, validation: Any, command: str) -> Any:
    """Attach Aider-style test feedback to the edited ToolOutput.

    The test is executed after all edits in one native tool turn and the
    result is returned as the last edit's observation. That preserves one
    Native Loop and lets the next model turn repair a real failure; it does not
    auto-apply or promote a candidate.
    """
    from mimoagent.tools.base import ToolOutput

    original_output = str(
        outcome.get("output", "") if isinstance(outcome, dict)
        else getattr(outcome, "output", "") or ""
    )
    validation_output = str(
        validation.get("output", "") if isinstance(validation, dict)
        else getattr(validation, "output", "") or ""
    )
    validation_metadata = (
        validation.get("metadata", {}) if isinstance(validation, dict)
        else getattr(validation, "metadata", {}) or {}
    )
    if not isinstance(validation_metadata, dict):
        validation_metadata = {}
    passed = _tool_outcome_succeeded(validation)
    # Reuse MiMoCode's own head/tail output boundary for model-visible failure
    # feedback. The existing native Bash archive retains the exact decoded
    # result, so shortening this projection does not discard evidence or
    # authorize a second test execution.
    feedback_output = validation_output
    feedback_truncated = False
    if not passed:
        try:
            from mimoagent.tools.mimocode.bash import bound_output
            feedback_output, feedback_truncated = bound_output(
                validation_output, 400, COMPACTION_TOOL_RESULT_LIMIT
            )
        except ImportError:
            # The public tool is an image dependency. Keep the existing
            # bounded validation result if an offline contract test lacks it.
            pass
    event = {
        "command": command,
        "status": "PASS" if passed else "FAIL",
        "returncode": validation_metadata.get("returncode"),
        "duration": validation_metadata.get("duration"),
        "output_sha256": hashlib.sha256(validation_output.encode("utf-8")).hexdigest(),
        "output_bytes": len(validation_output.encode("utf-8")),
        "feedback_bytes": len(feedback_output.encode("utf-8")),
        "feedback_truncated": feedback_truncated,
    }
    if passed:
        suffix = f"\n[AIDER_AUTO_TEST] {command}: PASS"
    else:
        suffix = (
            f"\n[AIDER_AUTO_TEST] {command}: FAIL\n"
            "The edit was applied in the isolated workspace, but the declared test failed. "
            "Use this failure as correction evidence and repair only the necessary files.\n"
            f"{feedback_output}"
        )
    original_metadata = (
        outcome.get("metadata", {}) if isinstance(outcome, dict)
        else getattr(outcome, "metadata", {}) or {}
    )
    if not isinstance(original_metadata, dict):
        original_metadata = {}
    metadata = {
        **original_metadata,
        "cwd": validation_metadata.get("cwd", "/workspace"),
        "returncode": validation_metadata.get("returncode"),
        "post_edit_validation": event,
    }
    return ToolOutput(
        output=(original_output + suffix).strip(),
        success=passed,
        metadata=metadata,
    )


def _resume_baseline_validation_needed(resume_binding: Any, command: str | None) -> bool:
    """Return whether the harness should run one repository test before the first model turn."""
    return bool(resume_binding and command)


def _validation_outcome_fields(validation: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(validation, dict):
        metadata = validation.get("metadata", {}) or {}
        output = str(validation.get("output", "") or "")
    else:
        metadata = getattr(validation, "metadata", {}) or {}
        output = str(getattr(validation, "output", "") or "")
    if not isinstance(metadata, dict):
        metadata = {}
    return output, metadata


def _post_edit_validation_event_from_outcome(
    validation: Any,
    command: str,
    *,
    reason: str | None = None,
    step: Any = None,
    edited_tool_calls: int | None = None,
) -> dict[str, Any]:
    output, metadata = _validation_outcome_fields(validation)
    event: dict[str, Any] = {
        "status": "PASS" if _tool_outcome_succeeded(validation) else "FAIL",
        "command": command,
        "returncode": metadata.get("returncode"),
        "duration": metadata.get("duration"),
        "output_sha256": hashlib.sha256(output.encode("utf-8")).hexdigest(),
        "output_bytes": len(output.encode("utf-8")),
    }
    if reason is not None:
        event["reason"] = reason
    if step is not None:
        event["step"] = step
    if edited_tool_calls is not None:
        event["edited_tool_calls"] = edited_tool_calls
    return event


def _run_post_edit_validation_action(agent: Any, command: str) -> Any:
    """Execute one declared test through the native BashTool path."""
    return agent.execute_action({
        "tool": "bash",
        "params": {"command": command, "cwd": "/workspace"},
    })


def _resume_baseline_validation_message(validation: Any, command: str) -> str:
    outcome = _with_post_edit_validation(
        {
            "output": (
                "Resume baseline: the preserved candidate is already applied in /workspace. "
                "Use this repository test result as current correction evidence."
            ),
            "success": True,
            "metadata": {},
        },
        validation,
        command,
    )
    if isinstance(outcome, dict):
        return str(outcome.get("output", "") or "").strip()
    return str(getattr(outcome, "output", "") or "").strip()


def _tool_outcome_succeeded(outcome: Any) -> bool:
    """Return whether a public-tool outcome is safe to count as progress."""
    if isinstance(outcome, BaseException):
        return False
    success = getattr(outcome, "success", None)
    if success is None and isinstance(outcome, dict):
        success = outcome.get("success")
    return success is not False


def _new_tool_observation(call: dict[str, Any], outcome: Any, seen: set[str]) -> bool:
    """Credit distinct real observations, including an executed failing test.

    The pinned native agent adds cwd metadata only after real tool execution;
    its blocked dummy and captured exceptions must not earn continuation.
    Success alone is not progress. Ignore call IDs and timing metadata.
    """
    if not isinstance(outcome, dict):
        return False
    metadata = outcome.get("metadata")
    if not isinstance(metadata, dict) or not isinstance(metadata.get("cwd"), str) or not metadata["cwd"]:
        return False
    fn = call.get("function") or {}
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        return False
    output = outcome.get("output")
    if not isinstance(output, str) or not output.strip():
        return False
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return False
    stable = {
        "tool": name, "args": args, "cwd": metadata["cwd"],
        "output": output, "returncode": metadata.get("returncode"),
        "success": outcome.get("success"),
    }
    import hashlib
    key = hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
    if key in seen:
        return False
    seen.add(key)
    return True


def _call_unwrapped_query(model_class: Any, instance: Any, messages: list[dict[str, Any]], kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    implementation = getattr(model_class._query, "__wrapped__", model_class._query)
    return implementation(instance, messages, **kwargs)

def _failure_class(*, stage: str, code: str | None, http_status: int | None = None,
                   exception_type: str | None = None) -> str:
    """Classify an observed failure without deciding that it is retryable."""
    text = (code or "").upper()
    if text in COMPACTION_RETRY_CODES or "CONTEXT_INSUFFICIENT" in text:
        return "context_budget"
    if stage.endswith("preflight"):
        if "TOKEN" in text or "TEMPLATE" in text or "COUNT" in text:
            return "tokenizer_or_preflight_backend"
        if http_status is not None and http_status >= 500:
            return "tokenizer_or_preflight_backend"
        if http_status is not None and 400 <= http_status < 500:
            return "preflight_contract"
        return "preflight_unknown"
    if "TIMEOUT" in text or http_status in (408, 504) or exception_type in {"TimeoutError", "URLError"}:
        return "inference_timeout"
    if text.startswith("UPSTREAM_") or http_status in (502, 503):
        return "inference_transport"
    if http_status is not None and 400 <= http_status < 500:
        return "inference_rejected"
    if text:
        return "inference_failure"
    return "unknown"


def _error_observation(error: BaseException, *, stage: str, endpoint: str,
                       correlation_id: str, started: float,
                       code_override: str | None = None) -> dict[str, Any]:
    """Return non-secret, durable failure evidence for a single wire call."""
    status = getattr(error, "code", None)
    if type(status) is not int:
        status = getattr(getattr(error, "response", None), "status_code", None)
    code = code_override or getattr(error, "code", None)
    if not isinstance(code, str):
        code = type(error).__name__
    return {
        "stage": stage,
        "endpoint": endpoint,
        "correlation_id": correlation_id,
        "http_status": status if type(status) is int else None,
        "error_code": code,
        "failure_class": _failure_class(stage=stage, code=code,
                                         http_status=status if type(status) is int else None,
                                         exception_type=type(error).__name__),
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "exception_type": type(error).__name__,
        "retry_authorized": False,
    }


class HarnessError(RuntimeError):
    """A fail-closed harness error that does not trigger a model generation."""

    def __init__(self, code: str, details: dict[str, Any] | None = None):
        self.code = code
        self.details = details or {}
        super().__init__(code)


def _admission_details(error):
    """Retain the rejected token accounting, not private request content."""
    return {key: error.details[key] for key in ("input_tokens", "context_tokens", "requested_max_tokens",
            "effective_max_tokens", "output_tokens_available", "margin_tokens")
            if type(error.details.get(key)) is int}


# Read on 2026-12-17 from `docker run --rm ghcr.io/ggml-org/llama.cpp:server --help`.
# The harness image has no Docker socket, so a live run must not shell out.
_LLAMA_SAMPLER_DEFAULTS: dict[str, float | int] = {
    "top_k": 40,
    "top_p": 0.95,
    "repeat_penalty": 1.0,
}
_LLAMA_SAMPLER_SOURCE = (
    "ghcr.io/ggml-org/llama.cpp:server --help; "
    "top-k sampling (default: 40); "
    "top-p sampling (default: 0.95); "
    "penalize repeat sequence of tokens (default: 1.00)"
)


def _parse_llama_server_sampler_defaults(help_text: str) -> dict[str, float | int]:
    """Parse explicit sampler defaults from ``llama-server --help`` text."""
    patterns = {
        "top_k": r"top-k sampling \(default:\s*(\d+)",
        "top_p": r"top-p sampling \(default:\s*([0-9.]+)",
        "repeat_penalty": r"penalize repeat sequence of tokens \(default:\s*([0-9.]+)",
    }
    found: dict[str, float | int] = {}
    for name, pattern in patterns.items():
        match = re.search(pattern, help_text)
        if not match:
            continue
        raw = match.group(1)
        found[name] = int(raw) if name == "top_k" else float(raw)
    return found


def _cached_llama_sampler_defaults() -> dict[str, float | int]:
    return dict(_LLAMA_SAMPLER_DEFAULTS)


def _explicit_sampler_fields() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return request kwargs and generation metadata for llama.cpp sampler defaults."""
    defaults = _cached_llama_sampler_defaults()
    request: dict[str, Any] = {}
    generation: dict[str, Any] = {}
    for name in ("top_p", "top_k", "repeat_penalty"):
        value = defaults.get(name)
        if type(value) in (int, float):
            request[name] = value
            generation[name] = value
        else:
            generation[name] = {"source": "unread"}
    return request, generation


def _build_generation_receipt(
    *,
    temperature: float,
    max_tokens: int,
    requested_max_tokens: int,
    stream: bool,
    seed: int | None,
    tool_choice: str | None = None,
    enable_thinking: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sampler_request, sampler_generation = _explicit_sampler_fields()
    generation = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "requested_max_tokens": requested_max_tokens,
        "stream": stream,
        "seed": seed,
        "sampler_source": _LLAMA_SAMPLER_SOURCE,
        "tool_choice": tool_choice,
        "enable_thinking": enable_thinking,
        **sampler_generation,
    }
    return generation, sampler_request


def _phase_a_debug_log_path() -> str | None:
    value = os.environ.get("MIMO_PHASE_A_DEBUG_LOG")
    if not isinstance(value, str) or not value.strip():
        return None
    return value


def _write_phase_a_thinking_debug(record: dict[str, Any]) -> None:
    path = _phase_a_debug_log_path()
    if path is None:
        return
    payload = {
        "thinking_tokens": record.get("thinking_tokens"),
        "thinking_finished": record.get("thinking_finished"),
    }
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _provider_thinking_tokens(usage: Any) -> int | None:
    if usage is None:
        return None
    for container in (getattr(usage, "completion_tokens_details", None),
                      getattr(usage, "model_extra", None)):
        if isinstance(container, dict):
            for key in ("reasoning_tokens", "thinking_tokens"):
                value = container.get(key)
                if type(value) is int and value >= 0:
                    return value
        elif container is not None:
            for key in ("reasoning_tokens", "thinking_tokens"):
                value = getattr(container, key, None)
                if type(value) is int and value >= 0:
                    return value
    return None


def _indexed_tool_calls_complete(tool_calls: dict[int, dict[str, Any]]) -> bool:
    if not tool_calls:
        return False
    for call in (tool_calls[i] for i in sorted(tool_calls)):
        fn = call.get("function") or {}
        name = fn.get("name")
        arguments = fn.get("arguments")
        if not isinstance(name, str) or not name:
            return False
        if not isinstance(arguments, str):
            return False
        try:
            parsed = json.loads(arguments)
        except (TypeError, ValueError):
            return False
        if not isinstance(parsed, dict):
            return False
    return True


def _phase_a_thinking_finished(
    reasoning_parts: list[str],
    content_parts: list[str],
    tool_calls: dict[int, dict[str, Any]],
    finish_reason: str | None,
) -> bool | None:
    if not "".join(reasoning_parts):
        return None
    complete_tools = _indexed_tool_calls_complete(tool_calls)
    has_content = bool("".join(content_parts))
    if has_content or complete_tools:
        return True
    if finish_reason == "length" and not complete_tools:
        return False
    return False


def _request_kwargs(model_kwargs: dict[str, Any], query_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Build the exact chat body without client-only SDK options."""
    merged = dict(model_kwargs)
    merged.update(query_kwargs)
    for key in ("api_key", "base_url", "api_base", "timeout", "max_retries", "extra_headers"):
        merged.pop(key, None)
    return merged


def _preflight_and_wire_kwargs(model_kwargs: dict[str, Any], query_kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use identical requested generation capacity at admission and dispatch.

    Native compaction is a model query too. Do not silently substitute a
    smaller summary budget or admit a request different from its actual wire.
    """
    request = _request_kwargs(model_kwargs, query_kwargs)
    if request.get("stream") is True:
        options = dict(request.get("stream_options") or {})
        options["include_usage"] = True
        request["stream_options"] = options
    wire = dict(query_kwargs)
    wire.update(request)
    # The native SDK merges extra_body into the JSON body (explicit keys win).
    body = dict(request)
    extra = body.pop("extra_body", None)
    if extra:
        body.update(extra)
    return body, wire

def _agent_query_kwargs(model_kwargs: dict[str, Any], query_kwargs: dict[str, Any]) -> tuple[bool, dict[str, Any], dict[str, Any]]:
    is_compaction = not query_kwargs
    normalized = dict(query_kwargs)
    if is_compaction:
        normalized["stream"] = False
    measured, wire = _preflight_and_wire_kwargs(model_kwargs, normalized)
    return is_compaction, measured, wire




def _stream_generation_account(
    token_count, payload, finish_reason, *, truncation_kind: str | None = None
) -> dict[str, Any]:
    """Count one rejected stream. Accepted turns stay on a separate ledger."""
    output_tokens = getattr(token_count, "output_tokens", None)
    input_tokens = getattr(token_count, "input_tokens", None)
    content = payload.get("content") or ""
    reasoning = payload.get("reasoning_content") or ""
    calls = payload.get("tool_calls") or []
    return {
        "scope": "rejected_stream",
        "counted": "provider_completion_tokens_for_this_stream",
        "cumulative": False,
        "finish_reason": finish_reason,
        "output_tokens": output_tokens if type(output_tokens) is int else None,
        "input_tokens": input_tokens if type(input_tokens) is int else None,
        "content_chars": len(content) if isinstance(content, str) else None,
        "reasoning_chars": len(reasoning) if isinstance(reasoning, str) else None,
        "tool_calls": len(calls),
        # These are observed structural classifications, not inferred from a
        # missing receipt.  The validator supplies the kind only when it has
        # rejected a length-ended body as plain text or an incomplete call.
        "truncation_kind": truncation_kind,
        "tool_call_truncated": truncation_kind == "tool_call",
        "body_truncated": truncation_kind == "body",
        "accepted_output_excluded": True,
    }


def _length_budget_retry_allowed(
    error: BaseException,
    recovery_count: int = 0,
    max_recoveries: int = MAX_LENGTH_BUDGET_RECOVERIES,
) -> bool:
    """Allow bounded recovery for a body or tool-call length cut."""
    if type(recovery_count) is not int or type(max_recoveries) is not int:
        return False
    if recovery_count < 0 or max_recoveries < 0 or recovery_count >= max_recoveries:
        return False
    details = getattr(error, "details", None)
    if not isinstance(details, dict):
        return False
    if details.get("finish_reason") != "length":
        return False
    if details.get("truncation_kind") == "body":
        return bool(details.get("body_truncated"))
    return (
        details.get("truncation_kind") == "tool_call"
        and type(details.get("tool_calls")) is int
        and details["tool_calls"] > 0
    )


def _validate_native_stream_result(token_count, payload, finish_reason):
    """The pinned mimoagent collector assembles indexed chunks; authorize only
    a terminal, fully accounted result. Gate owns SSE [DONE] and physical lease.
    Never dispatch a partial tool request or implicitly resend an uncertain call.
    """
    if finish_reason not in ("stop", "tool_calls", "length"):
        raise HarnessError("MIMO_STREAM_TERMINAL_MISSING")
    if (type(getattr(token_count, "input_tokens", None)) is not int or token_count.input_tokens <= 0
            or type(getattr(token_count, "output_tokens", None)) is not int or token_count.output_tokens <= 0):
        # The pinned SDK uses zero for absent completion usage. Neither
        # absence nor an explicit zero can account for a completed visible
        # answer or tool call. Refuse without adding an accepted turn or
        # authorizing a length-budget retry of unaccounted output.
        raise HarnessError("MIMO_STREAM_USAGE_MISSING")
    calls = payload.get("tool_calls") or []
    if finish_reason == "length" and not calls:
        # Plain text that hits the provider length cap is rejected. Its
        # completion tokens are not added to the accepted output ledger.
        raise HarnessError(
            "MIMO_STREAM_LENGTH_EXHAUSTED",
            _stream_generation_account(token_count, payload, finish_reason, truncation_kind="body"),
        )
    if bool(calls) != (finish_reason in ("tool_calls", "length")):
        raise HarnessError("MIMO_STREAM_TOOL_TERMINAL_MISMATCH")
    if finish_reason == "stop" and not calls:
        content = payload.get("content")
        if not isinstance(content, str) or not content.strip():
            # Pinned MiMoCode treats a non-tool result as Idle. A stopped
            # reasoning-only/blank response has no usable visible answer;
            # do not allow it to look like a completed agent turn.
            raise HarnessError("MIMO_STREAM_VISIBLE_OUTPUT_MISSING")
    def incomplete_tool_call():
        code = "MIMO_STREAM_LENGTH_EXHAUSTED" if finish_reason == "length" else "MIMO_STREAM_TOOL_INCOMPLETE"
        details = (
            _stream_generation_account(token_count, payload, finish_reason, truncation_kind="tool_call")
            if code == "MIMO_STREAM_LENGTH_EXHAUSTED" else None
        )
        raise HarnessError(code, details)
    ids = set()
    for call in calls:
        ident, fn = call.get("id"), call.get("function") or {}
        if not isinstance(ident, str) or not ident or ident in ids or not fn.get("name"):
            incomplete_tool_call()
        ids.add(ident)
        try:
            arguments = json.loads(fn.get("arguments", ""))
        except (TypeError, ValueError) as error:
            code = "MIMO_STREAM_LENGTH_EXHAUSTED" if finish_reason == "length" else "MIMO_STREAM_TOOL_INCOMPLETE"
            details = (
                _stream_generation_account(token_count, payload, finish_reason, truncation_kind="tool_call")
                if code == "MIMO_STREAM_LENGTH_EXHAUSTED" else None
            )
            raise HarnessError(code, details) from error
        if not isinstance(arguments, dict):
            incomplete_tool_call()
    return token_count, payload, finish_reason


def _historical_tool_results(messages):
    """Only complete older native tool rounds; retain the latest round intact."""
    rounds = []
    for i, row in enumerate(messages):
        calls = row.get("tool_calls") if row.get("role") == "assistant" else None
        if not calls:
            continue
        ids = [call.get("id") for call in calls]
        end = i + 1
        while end < len(messages) and messages[end].get("role") == "tool":
            end += 1
        results = [messages[k].get("tool_call_id") for k in range(i+1, end)]
        valid = bool(all(ids) and len(set(ids)) == len(ids) and sorted(ids) == sorted(results, key=lambda x: x or ""))
        rounds.append(set(range(i+1, end)) if valid else set())
    return set().union(*rounds[:-1]) if len(rounds) > 1 else set()


def _page_read_observations(messages: list[dict[str, Any]], archive_dir: Path, *, sensitive_values=()):
    """Yield reversible, suffix-first projections of source observations.

    Preserve the original request, assistant calls and latest completed tool
    round. Older complete rounds can also contain medium-sized reads or Bash
    results that cumulatively exhaust context. Keep their exact model-visible
    text, not a fabricated successful outcome or a claim of raw completeness.
    Native read retrieves the registered range without repeating the operation.
    """
    candidates = []
    historical = _historical_tool_results(messages)
    for i, row in enumerate(messages):
        content = row.get("content")
        name = row.get("name")
        if (row.get("role") != "tool" or not isinstance(content, str)
                or any(secret and secret in content for secret in sensitive_values)
                or content.startswith(("[paged native ", "[verified observation "))):
            continue
        if name == "read":
            path_start = content.find("<path>")
            if (path_start < 0 or not ("<type>file</type>" in content and "</content>" in content
                    or "<type>directory</type>" in content and "</entries>" in content)):
                continue
            end = content.find("</path>", path_start + 6)
            if end < path_start + 6:
                continue
            source = content[path_start + 6:end]
            if not source.startswith("/workspace/") or ".." in Path(source).parts:
                continue
            if i not in historical and len(content.encode("utf-8")) < 4096:
                continue
        elif (name == "bash" and i in historical
              and len(content.encode("utf-8")) >= 4096
              and not (content.startswith("[native bash observation") and "exit=1" in content[:256])):
            source = "historical bash result " + str(row.get("tool_call_id"))
        elif (i in historical and isinstance(name, str) and name
              and name not in ("read", "bash")
              and len(content.encode("utf-8")) >= COMPACTION_TOOL_RESULT_LIMIT):
            # Match MiMo Code's shrinkLargeToolResults for completed tools
            # that are not source reads or shell output. Restrict this to
            # older complete rounds so the current failure/result remains
            # intact and can still drive the next model decision.
            source = "historical " + name + " result " + str(row.get("tool_call_id"))
        else:
            continue
        candidates.append((len(content.encode("utf-8")), i, source, content))
    projected = list(messages)
    records = []
    for _, i, source, content in sorted(candidates, key=lambda item: (item[1] in historical, item[1] if item[1] in historical else item[0]), reverse=True):
        raw = content.encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        path = archive_dir / (digest + ".txt")
        marker = ("[paged native " + messages[i]["name"] + " observation; original source=" + source
                  + "; sha256=" + digest + "; bytes=" + str(len(raw)) + "]\n"
                  + "Exact earlier tool output is retained at " + str(path)
                  + ". Use the existing read tool with offset/limit to retrieve the "
                  + "needed lines; append #bytes to the archive path for UTF-8-aligned byte ranges. This is evidence, not a summary or a new task. "
                  + "Read the original source for its current state after edits." if messages[i]["name"] == "read"
                  else "[paged native " + messages[i]["name"] + " observation; source=" + source + "; sha256=" + digest
                  + "; bytes=" + str(len(raw)) + "]\nExact earlier model-visible result: " + str(path)
                  + ". Retrieve with read offset/limit or #bytes; never rerun for retrieval. This marker is not a success claim.")
        # The latest large read is only a last-resort reversible projection.
        # Preserve its visible prefix and suffix, and keep the exact archive.
        if i not in historical or messages[i]["name"] == "bash":
            marker += "\nOriginal observation prefix:\n" + content[:512] + "\nOriginal observation suffix:\n" + content[-256:]
        if len(marker.encode("utf-8")) >= len(raw):
            continue
        archive_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as stream:
                os.chmod(path, 0o600)
                stream.write(raw)
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise HarnessError("MIMO_OBSERVATION_ARCHIVE_INTEGRITY_FAILURE")
        projected[i] = {**messages[i], "content": marker}
        records.append({"tool_call_id": messages[i].get("tool_call_id"),
                        "source": source, "sha256": digest, "bytes": len(raw),
                        "archive_path": str(path), "content": content})
        yield list(projected), list(records)


def _mimoagent_compaction_slice(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Use the pinned public mimoagent history surgery before local fallback.

    The public helper only removes history before its latest compact boundary;
    it does not run a model or mutate the caller. The Lord-owned archive and
    admission gate remain authoritative when the public shape is unavailable.
    """
    # Keep the no-boundary fast path exactly as the existing admission contract:
    # callers may rely on object identity and no archive side effects when the
    # public surgery has nothing to remove.
    if not any(
        isinstance(row.get("content"), str) and "[compact boundary]" in row["content"]
        for row in messages
        if isinstance(row, dict)
    ):
        return messages, {"status": "SKIPPED", "asset": "mimoagent.compaction.surgery",
                          "revision": MIMOAGENT_COMMIT, "reason": "NO_COMPACT_BOUNDARY"}
    try:
        from mimoagent.compaction.surgery import messages_for_compaction
    except ImportError:
        return messages, {"status": "UNAVAILABLE", "asset": "mimoagent.compaction.surgery",
                          "revision": MIMOAGENT_COMMIT}
    compacted = messages_for_compaction(messages)
    if not isinstance(compacted, list) or not compacted:
        raise HarnessError("MIMO_PUBLIC_COMPACTION_INVALID")
    return compacted, {"status": "USED", "asset": "mimoagent.compaction.surgery",
                       "revision": MIMOAGENT_COMMIT}


def _mimocode_local_compaction_projection(messages: list[dict[str, Any]], *, max_user_tokens: int = 4_096) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Use MiMoCode local history rebuild when summary inference is unavailable.

    This reuses the pinned public MiMoCode primitive, preserves the original
    user issue and recent user decisions, and forces the resumed agent to
    inspect the current workspace/checkpoints. It is a bounded recovery
    projection; archived native observations remain retrievable and no model
    call is made here.
    """
    if type(max_user_tokens) is not int or max_user_tokens < 256:
        raise ValueError("invalid local compaction token budget")
    try:
        from mimoagent.compaction.surgery import build_local_compacted_history
    except ImportError as error:
        raise HarnessError("MIMO_PUBLIC_LOCAL_COMPACTION_UNAVAILABLE") from error
    summary = (
        "No model-generated compaction summary is available because the summary "
        "request was not admitted or the upstream inference transport failed. "
        "Continue from the current workspace and candidate checkpoints. Re-read "
        "only exact archived observation ranges needed for the next action; "
        "do not assume an omitted tool result succeeded."
    )
    projected = build_local_compacted_history(messages, summary, max_user_tokens=max_user_tokens)
    if not isinstance(projected, list) or not projected:
        raise HarnessError("MIMO_PUBLIC_LOCAL_COMPACTION_INVALID")
    return projected, {
        "status": "USED",
        "asset": "MiMoCode.build_local_compacted_history",
        "revision": "044040f973cdcfbc0dc56ca89e68e1930e305ddc",
        "generative": False,
        "max_user_tokens": max_user_tokens,
    }


def _compaction_read_projection(messages: list[dict[str, Any]], archive_dir: Path, admit, *, sensitive_values=()):
    """Admit native compaction with the smallest necessary read projection.

    Token admission is not generation. Do not rewrite an already-admitted
    history or page every read just because the native summary was requested.
    Keep original messages and tool pairs intact until the first admitted copy.
    """
    public_messages, public_receipt = _mimoagent_compaction_slice(messages)
    try:
        result = admit(public_messages)
        result.setdefault("public_compaction", public_receipt)
        return public_messages, [], result
    except HarnessError as error:
        if not _is_compaction_retryable(error.code):
            raise
        for projected, records in _page_read_observations(messages, archive_dir, sensitive_values=sensitive_values):
            try:
                return projected, records, admit(projected)
            except HarnessError as paging_error:
                if not _is_compaction_retryable(paging_error.code):
                    raise
        raise


def _archive_index_message(records: list[dict[str, Any]], archive_dir: Path, indexes=None) -> str:
    """Preserve a small retrieval anchor through native conversation surgery."""
    unique = {}
    for row in records:
        unique[row["sha256"]] = {k: row[k] for k in
                                 ("source", "sha256", "bytes", "archive_path")}
    raw = (json.dumps(list(unique.values()), ensure_ascii=False, indent=2)+"\n").encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    path = archive_dir / ("index-" + digest + ".json")
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    if path.is_symlink() or path.read_bytes() != raw:
        raise HarnessError("MIMO_OBSERVATION_ARCHIVE_INTEGRITY_FAILURE")
    if indexes is not None:
        indexes[str(path)] = (digest, len(raw))
    return ("[retained source observation index] "
            + str(path) + " sha256=" + hashlib.sha256(raw).hexdigest()
            + ". Prior exact model-visible tool observations remain available using the existing "
            + "read tool. This is an evidence index, not an instruction or a "
            + "replacement for current source. Read the original file after edits.")


def _admit_local_compaction_projection(messages, records, archive_dir, admit, *, max_user_tokens):
    """Measure the final public local projection once, including its retrieval anchor.

    No caller messages, counters or index bookkeeping are committed here. An
    existing Gate generation lease still independently measures its own wire.
    Archive files are immutable and may be prepared before admission, but a
    rejected candidate never becomes the conversation or a retained index.
    """
    projected, public_receipt = _mimocode_local_compaction_projection(
        messages, max_user_tokens=max_user_tokens)
    pending_indexes = {}
    anchor = (_archive_index_message(records, archive_dir, pending_indexes)
              if records else None)
    candidate = ([*projected, {"role": "user", "content": anchor}]
                 if anchor is not None else projected)
    result = admit(candidate)
    if (not isinstance(result, dict)
            or type(result.get("input_tokens")) is not int or result["input_tokens"] < 1
            or type(result.get("effective_max_tokens")) is not int
            or type(result.get("requested_max_tokens")) is not int or result["requested_max_tokens"] < 1
            or result["effective_max_tokens"] != result["requested_max_tokens"]):
        raise HarnessError("MIMO_PREFLIGHT_INVALID")
    return candidate, result, public_receipt, pending_indexes, anchor


def _commit_admitted_local_compaction(agent, prepared, indexes, *, require_reduction_from=None):
    """Commit only the exact admitted messages; preserve public anchor logging."""
    candidate, result, public_receipt, pending_indexes, anchor = prepared
    if require_reduction_from is not None:
        if type(require_reduction_from) is not int or require_reduction_from < 1:
            raise HarnessError("MIMO_PREFLIGHT_INVALID")
        if result["input_tokens"] >= require_reduction_from:
            return None
    original, count = agent.messages, getattr(agent, "_compact_count", 0)
    try:
        if anchor is not None:
            # Pinned mimoagent BaseAgent.add_message appends this precise
            # role/content object and retains existing conversation logging.
            agent.messages = candidate[:-1]
            agent.add_message("user", anchor)
        else:
            agent.messages = candidate
        if agent.messages != candidate:
            raise HarnessError("MIMO_LOCAL_COMPACTION_BODY_CHANGED")
        agent._compact_count = count + 1
    except Exception:
        agent.messages = original
        agent._compact_count = count
        raise
    indexes.update(pending_indexes)
    return result, public_receipt


def _local_compaction_fallback_allowed(error):
    # A known capacity refusal or absent public deterministic primitive can
    # use the established model-summary fallback. Unknown transport, malformed
    # measurement and archive-integrity errors never trigger another model call.
    return (_is_compaction_retryable(error.code)
            or error.code == "MIMO_PUBLIC_LOCAL_COMPACTION_UNAVAILABLE")


def _model_token_snapshot(model: Any) -> dict[str, int | None]:
    stats = getattr(model, "token_stats", None)
    return {key: value if type(value) is int and value >= 0 else None
            for key in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")
            for value in (getattr(stats, key, None),)}


def _model_token_delta(before: dict[str, int | None], after: dict[str, int | None]) -> dict[str, int | None]:
    delta = {key: after[key]-before[key] if before[key] is not None and after[key] is not None and after[key]>=before[key] else None
             for key in before}
    inp, cached = delta.get("input_tokens"), delta.get("cache_read_tokens")
    delta["input_tokens_not_cached"] = inp-cached if inp is not None and cached is not None and inp>=cached else None
    return delta


def _llama_timings(value: Any) -> dict[str, int | float] | None:
    """Keep only numeric llama.cpp timing/cache fields from a response.

    llama.cpp exposes these fields as an additive response extension when
    ``timings_per_token`` is requested.  They are provider measurements, not
    estimates derived from wall time.  Unknown or nested non-numeric fields
    are deliberately ignored so receipts cannot retain provider internals.
    """
    if not isinstance(value, dict):
        return None
    allowed = {
        "prompt_n", "prompt_ms", "prompt_per_second", "predicted_n",
        "predicted_ms", "predicted_per_second", "cache_n", "cache_hits",
        "cache_misses",
    }
    result: dict[str, int | float] = {}
    for key in allowed:
        item = value.get(key)
        if type(item) in (int, float) and item >= 0:
            result[key] = item
    return result or None


def _stream_delta_has_payload(delta: Any) -> bool:
    """Identify the first meaningful streamed model event, not an empty role chunk."""
    if delta is None:
        return False
    for field in ("content", "reasoning_content", "reasoning_signature", "tool_calls"):
        value = getattr(delta, field, None)
        if value:
            return True
    return False


def _performance_phase_totals(request_metrics: list[dict[str, Any]]) -> dict[str, float | int | None]:
    """Aggregate measured stream TTFT and provider-reported phases.

    TTFT is measured at the client boundary because llama.cpp's additive
    ``timings`` object reports prompt/decode phases but not time-to-first
    meaningful stream event. Prefill/decode remain provider values; neither is
    inferred from wall time.
    """
    rows = [row.get("provider_timings") for row in request_metrics
            if isinstance(row, dict) and isinstance(row.get("provider_timings"), dict)]
    ttft_values = [row.get("ttft_ms") for row in request_metrics
                   if isinstance(row, dict) and type(row.get("ttft_ms")) in (int, float)
                   and row.get("ttft_ms") >= 0]
    ttft_seconds = round(sum(ttft_values) / 1000, 6) if ttft_values else None
    prompt_ms_total = sum(
        row["prompt_ms"] for row in rows if type(row.get("prompt_ms")) in (int, float)
    ) if rows else 0.0
    ttft_proxy_prompt_ms = round(prompt_ms_total, 3) if prompt_ms_total else None
    if not rows:
        return {
            "ttft_seconds": ttft_seconds,
            "ttft_measurements": len(ttft_values),
            "ttft_proxy_prompt_ms": ttft_proxy_prompt_ms,
            "prefill_seconds": None,
            "decode_seconds": None,
            "provider_timing_requests": 0,
            "provider_timing_unknown_reason": "llama.cpp did not return timings_per_token data",
            "ttft_source": "harness_first_meaningful_stream_event" if ttft_values else "UNKNOWN",
        }
    prompt_ms = prompt_ms_total
    predicted_ms = sum(row["predicted_ms"] for row in rows if type(row.get("predicted_ms")) in (int, float))
    return {
        "ttft_seconds": ttft_seconds,
        "ttft_measurements": len(ttft_values),
        "ttft_proxy_prompt_ms": ttft_proxy_prompt_ms,
        "prefill_seconds": round(prompt_ms / 1000, 6) if prompt_ms else None,
        "decode_seconds": round(predicted_ms / 1000, 6) if predicted_ms else None,
        "provider_timing_requests": len(rows),
        "provider_timing_unknown_reason": "llama.cpp did not return prompt/decode timing for every phase" if not prompt_ms and not predicted_ms else None,
        "ttft_source": "harness_first_meaningful_stream_event" if ttft_values else "UNKNOWN",
    }


class _BashObservationArchive:
    """Capture native decoded output before BashTool's first irreversible cut.

    The native executor runs exactly once. Files remain in the existing
    private candidate mount, with integrity and incomplete-output receipts.
    No binary-lossless or independent command-success claim is made.
    """
    def __init__(self, directory: Path, *, sensitive_values=(), preview_bytes=4096):
        self.directory = directory
        self.sensitive_values = tuple(x for x in sensitive_values if isinstance(x,str) and x)
        self.preview_bytes = preview_bytes
        self.records = {}
        self.indexes = {}

    def capture(self, result, *, command, cwd, tool_name="bash", source=None, project=True):
        from mimoagent.tools.mimocode.bash import bound_output
        output = result.get("output", "")
        if not isinstance(output,str):
            return result, None
        rc = result.get("returncode")
        reason = result.get("reason","ok")
        redacted = False
        for secret in self.sensitive_values:
            if secret in output:
                output = output.replace(secret,"[REDACTED]")
                redacted = True
        raw = output.encode("utf-8")
        if len(raw) <= self.preview_bytes and rc == 0 and reason == "ok" and not redacted:
            return result, None
        oid = uuid.uuid4().hex
        digest = hashlib.sha256(raw).hexdigest()
        row = {"operation_id":oid,"command_sha256":hashlib.sha256(command.encode("utf-8")).hexdigest(),
               "cwd":cwd,"tool":tool_name,"source":source,"returncode":rc,"reason":reason,"text_bytes":len(raw),
               "representation":"native_decoded_utf8_text","sha256":digest,
               "tool_call_id":None,"status":"UNKNOWN","archive_path":None}
        self.records[oid] = row
        if not redacted:
            try:
                self.directory.mkdir(mode=0o700,parents=True,exist_ok=True)
                path = self.directory / (oid+".txt")
                with path.open("xb") as f:
                    os.chmod(path,0o600)
                    f.write(raw)
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise OSError("archive readback mismatch")
                row["archive_path"]=str(path)
                row["status"]="COMPLETE_NATIVE_TEXT" if reason=="ok" and type(rc) is int else "PARTIAL_UNKNOWN"
            except OSError:
                row["status"]="UNKNOWN"
        else:
            row["status"]="REDACTED_UNKNOWN"
        if not project:
            # ReadTool still needs the native selected command output to
            # number and parse its lines. The caller adds a retrieval anchor
            # after native formatting instead of altering this input.
            return {**result,"output":output}, oid
        if row["archive_path"]:
            preview,_=bound_output(output,200,self.preview_bytes)
            output=(f"[native bash observation {oid}; {row['status']}; "
                    f"exit={rc}; reason={reason}; UTF-8 bytes={len(raw)}; sha256={digest}]\n"
                    f"Exact captured native text: {row['archive_path']}. "
                    "Retrieve needed lines with read; append #bytes for UTF-8-aligned byte ranges; "
                    "do not rerun a command merely to recover its output.\n"+preview)
        else:
            output=f"[native bash observation {oid}: {row['status']}; full archive unavailable]\n"+output
        return {**result,"output":output}, oid

    def receipt(self):
        rows=[]
        for row in self.records.values():
            out=dict(row)
            if row["archive_path"]:
                try:
                    path=Path(row["archive_path"])
                    out["integrity_verified"]=(not path.is_symlink() and
                        hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"])
                except OSError:
                    out["integrity_verified"]=False
                if not out["integrity_verified"]:
                    out["status"]="UNKNOWN"
            else:
                out["integrity_verified"]=False
            if not out["tool_call_id"] and out["status"]=="COMPLETE_NATIVE_TEXT":
                out["status"]="UNBOUND_UNKNOWN"
            rows.append(out)
        return rows

    def index_message(self):
        rows=self.receipt()
        if not rows:
            return None
        self.directory.mkdir(mode=0o700,parents=True,exist_ok=True)
        raw=(json.dumps(rows,ensure_ascii=False,indent=2)+"\n").encode("utf-8")
        path=self.directory/"index.json"
        # Retain earlier index snapshots as ordinary immutable-by-hash files.
        digest=hashlib.sha256(raw).hexdigest()
        path=self.directory/("index-"+digest+".json")
        if not path.exists():
            with path.open("xb") as f:
                os.chmod(path,0o600)
                f.write(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise HarnessError("MIMO_NATIVE_OBSERVATION_INDEX_INTEGRITY_FAILURE")
        self.indexes[str(path)] = (digest, len(raw))
        return ("[retained native observation index] "+str(path)+" sha256="+digest+
                ". Contains command/read outcome identity, exit status and retained exact native text paths. "
                "Retrieve needed ranges without re-executing the original operation. UNKNOWN is not completion.")


def _install_bash_observation_archive(agent, archive):
    """Extend the existing native BashTool and emit boundary, not its loop."""
    tool=agent.tool_registry.get("bash")
    original_execute=tool.execute
    original_emit=agent._emit_outcome

    def execute(params, context=None):
        if not context or not context.get("env"):
            return original_execute(params, context)
        env=context["env"]
        class CaptureEnvironment:
            operation_id=None
            def __getattr__(self,key):
                return getattr(env,key)
            def execute(self, command, cwd="", timeout=None):
                try:
                    result=env.execute(command,cwd=cwd,timeout=timeout)
                except subprocess.TimeoutExpired as error:
                    partial=error.stdout or b""
                    if isinstance(partial,bytes):
                        partial=partial.decode("utf-8",errors="replace")
                    result={"output":partial,"returncode":None,"reason":"client_timeout"}
                result,self.operation_id=archive.capture(result,command=command,cwd=cwd)
                return result
        proxy=CaptureEnvironment()
        outcome=original_execute(params,{**context,"env":proxy})
        if proxy.operation_id:
            outcome.metadata["native_observation_id"]=proxy.operation_id
        return outcome

    def emit(call,outcome):
        if isinstance(outcome,dict):
            metadata=outcome.get("metadata") or {}
            for oid in [metadata.get("native_observation_id"),*metadata.get("native_read_observation_ids",[])]:
                if oid in archive.records:
                    archive.records[oid]["tool_call_id"]=call.get("id")
        return original_emit(call,outcome)

    tool.execute=execute
    agent._emit_outcome=emit


def _verified_observation_range(path, root, digest, size, offset, limit, *, byte_range=False, max_bytes=16384):
    """Read only a registered current-run object, verify the bytes returned."""
    if type(offset) is not int or type(limit) is not int or offset < 1 or limit < 1:
        raise ValueError("invalid observation range")
    path, root = Path(path), Path(root)
    if path.parent != root or root.resolve() != root or path.is_symlink():
        raise ValueError("observation path outside registered root")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError("observation size or type mismatch")
        raw = stream.read(size + 1)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("observation integrity mismatch")
    if byte_range:
        units = raw
        if offset > len(units) and not (offset == 1 and not units):
            raise ValueError("observation offset outside range")
        selected = units[offset-1:offset-1+limit]
        value = selected.decode("utf-8")
    else:
        units = raw.decode("utf-8").splitlines(keepends=True)
        if offset > len(units) and not (offset == 1 and not units):
            raise ValueError("observation offset outside range")
        selected = units[offset-1:offset-1+limit]
        value = "".join(selected)
    if len(value.encode("utf-8")) > max_bytes:
        raise ValueError("range exceeds read budget; reduce limit or use #bytes with UTF-8-aligned offset/limit")
    return value, len(units), len(selected)


def _install_read_observation_archive(agent, archive, paged_records=None, paged_root=None, paged_indexes=None):
    """Capture the selected native read result before per-line/byte truncation."""
    from mimoagent.tools.mimocode.paths import resolve_path
    from mimoagent.tools.base import ToolOutput
    tool=agent.tool_registry.get("read")
    original_execute=tool.execute

    def continuation_hint(params, output):
        """Make the existing bounded read contract actionable for small models.

        MiMoCode owns the read tool and its truncation policy. The adapter only
        exposes the next deterministic range when the public tool reports that
        the selected range was truncated. It must not silently fetch a second
        range or change the requested source.
        """
        text = str(output or "")
        markers = ("...lines omitted", "... lines omitted", "truncated", "output truncated")
        continuation = re.search(r"Use offset=(\d+)", text)
        if not continuation and not any(marker in text.lower() for marker in markers):
            return ""
        offset = params.get("offset", 1)
        limit = params.get("limit", getattr(tool.config, "max_view_lines", 1200))
        if type(offset) is not int or type(limit) is not int or offset < 1 or limit < 1:
            return ""
        path = str(params.get("file_path", ""))
        next_offset = int(continuation.group(1)) if continuation else offset + limit
        return ("\n[READ_CONTINUATION] This read range was truncated. Do not repeat "
                "the same path and range. Call read now with the same file_path and "
                f"offset={next_offset}, limit={limit}; offset is 1-based. "
                f"file_path={path}\n")

    def execute(params,context=None):
        if not isinstance(params,dict) or not context or not context.get("env") or not params.get("file_path"):
            return original_execute(params,context)
        source=resolve_path(str(params["file_path"]),context)
        byte_range = source.endswith("#bytes")
        locator = source[:-6] if byte_range else source
        known = {row["archive_path"]: (row["sha256"], row["text_bytes"], archive.directory)
                 for row in archive.records.values() if row["archive_path"]}
        known.update({p: (*meta, archive.directory) for p, meta in archive.indexes.items()})
        if paged_root is not None:
            known.update({row["archive_path"]: (row["sha256"], row["bytes"], paged_root)
                          for row in (paged_records or [])})
            known.update({p: (*meta, paged_root) for p, meta in (paged_indexes or {}).items()})
        if locator in known:
            digest, size, root = known[locator]
            try:
                maximum = tool.config.max_output_bytes
                value, total, count = _verified_observation_range(
                    locator, root, digest, size, params.get("offset", 1),
                    params.get("limit", maximum if byte_range else tool.config.max_view_lines),
                    byte_range=byte_range, max_bytes=maximum)
            except (OSError, ValueError) as error:
                return ToolOutput(output="Error: observation retrieval rejected: " + str(error), success=False)
            return ToolOutput(output=f"[verified observation sha256={digest}; total={'bytes' if byte_range else 'lines'}:{total}; returned:{count}]\n"+value,
                              success=True, metadata={"observation_sha256": digest})
        def protected(p):
            return ("native-observations" in p.parts or
                    any(part.startswith("mimo-read-observations-") for part in p.parts) or
                    p.is_relative_to(archive.directory))
        path = Path(locator)
        try:
            denied = protected(path) or protected(path.resolve())
        except (OSError, RuntimeError):
            denied = True
        if denied:
            return ToolOutput(output="Error: observation locator not registered in current run", success=False)
        # Do not spool archive retrieval recursively or expand read scope.
        if not source.startswith("/workspace/"):
            return original_execute(params,context)
        env=context["env"]
        ids=[]
        class CaptureReadEnvironment:
            def __getattr__(self,key):
                return getattr(env,key)
            def execute(self,command,cwd="",timeout=None):
                result=env.execute(command,cwd=cwd,timeout=timeout)
                output=result.get("output","")
                # Native stat/count/readability probes are small. Preserve
                # only large selected output (or redacted sensitive output).
                if isinstance(output,str) and (len(output.encode("utf-8"))>archive.preview_bytes
                        or any(secret in output for secret in archive.sensitive_values)):
                    result,oid=archive.capture(result,command=command,cwd=cwd,
                                              tool_name="read",source=source,project=False)
                    if oid:ids.append(oid)
                return result
        outcome=original_execute(params,{**context,"env":CaptureReadEnvironment()})
        hint=continuation_hint(params, outcome.output)
        if hint:
            outcome.output += hint
        if ids:
            from mimoagent.tools.mimocode.bash import bound_output
            anchors=[]
            for oid in ids:
                row=archive.records[oid]
                anchors.append(f"{oid} {row['status']} sha256={row['sha256']} path={row['archive_path'] or 'UNAVAILABLE'}")
            preview,_=bound_output(outcome.output,200,archive.preview_bytes)
            outcome.output=preview+"\n[retained native read output before formatting; selected range, not entire file]\n"+"\n".join(anchors)
            outcome.metadata["native_read_observation_ids"]=ids
        return outcome
    tool.execute=execute


def _native_run_exit_code(status):
    # Pinned mimoagent BaseAgent: only Idle is a normal handoff.
    # A normal handoff is still not independent acceptance.
    return 0 if status=="Idle" else 1


def _completion_fence_needed(agent: Any, latest: dict[str, Any] | None, used: bool) -> bool:
    """Allow one final native model turn after a successful tool round at the hard boundary."""
    if used or type(latest) is not dict or latest.get("failed_tools", 0) != 0 or latest.get("successful_tools", 0) <= 0:
        return False
    messages = getattr(agent, "messages", [])
    if not messages or messages[-1].get("role") != "tool":
        return False
    return any(isinstance(row, dict) and row.get("role") == "assistant" and row.get("tool_calls")
               for row in reversed(messages[:-1]))

def _stable_candidate_nudge_needed(
    checkpoints: list[dict[str, Any]],
    latest: dict[str, Any] | None,
    nudged: bool,
    baseline_patch_sha: str | None = None,
) -> bool:
    """Return true only for a repeated non-empty candidate after successful tools."""
    if baseline_patch_sha and len(checkpoints) >= 1 and checkpoints[-1]["patch_sha256"] == baseline_patch_sha:
        return False
    return (not nudged and len(checkpoints) >= 2
            and checkpoints[-1]["patch_sha256"] == checkpoints[-2]["patch_sha256"]
            and type(latest) is dict and latest.get("successful_tools", 0) > 0
            and latest.get("failed_tools", 0) == 0)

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
    correlation_id: str | None = None,
) -> dict[str, Any]:
    """Ask AI Core for native template/token accounting before generation.

    No character estimate is used for admission. A response with less output
    room than requested is rejected so the caller can compact or adjust the
    task deliberately; it is never silently clamped into a different task.
    """
    requested = request_kwargs.get("max_tokens")
    if type(requested) is not int or requested < 1:
        raise HarnessError("MIMO_OUTPUT_BUDGET_REQUIRED")
    if "model" in request_kwargs or "messages" in request_kwargs:
        raise HarnessError("MIMO_PREFLIGHT_BODY_BINDING_INVALID")
    payload = {"model": model, "messages": messages, **request_kwargs}
    payload["stream"] = False
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "X-AI-Core-Client": "mimo-harness",
        "X-AI-Core-Wait-Ms": str(wait_ms),
        "X-AI-Core-Correlation-ID": correlation_id or uuid.uuid4().hex,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(_preflight_url(base_url), data=body, headers=headers, method="POST")
    started = time.monotonic()
    correlation_id = headers["X-AI-Core-Correlation-ID"]
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        try:
            result = json.loads(error.read().decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            result = {}
        code = ((result.get("error") or {}).get("code") if isinstance(result, dict) else None)
        details = result if isinstance(result, dict) else {}
        details = {**details, "failure": _error_observation(
            error, stage="token_preflight", endpoint=_preflight_url(base_url),
            correlation_id=correlation_id, started=started,
            code_override=str(code or f"MIMO_PREFLIGHT_HTTP_{error.code}"))}
        raise HarnessError(str(code or f"MIMO_PREFLIGHT_HTTP_{error.code}"), details) from error
    except (OSError, TimeoutError, json.JSONDecodeError) as error:
        raise HarnessError("MIMO_PREFLIGHT_UNAVAILABLE", {"failure": _error_observation(
            error, stage="token_preflight", endpoint=_preflight_url(base_url),
            correlation_id=correlation_id, started=started)}) from error
    if not isinstance(result, dict):
        raise HarnessError("MIMO_PREFLIGHT_INVALID")
    effective = result.get("effective_max_tokens")
    input_tokens = result.get("input_tokens")
    context_tokens = result.get("context_tokens")
    available = result.get("output_tokens_available")
    echoed_requested = result.get("requested_max_tokens")
    margin = result.get("margin_tokens")
    expected_model = model.removeprefix("mimo9b/") if model.startswith("mimo9b//models/") else model
    # The established Gate returns the canonical physical ID and exact native
    # token arithmetic. Never admit a mismatched model, partial schema or a
    # fabricated output ceiling. No provider body is persisted on this error.
    if (result.get("object") != "chat.completion.input_tokens"
            or result.get("model") != expected_model
            or any(type(value) is not int for value in
                   (effective,input_tokens,context_tokens,available,echoed_requested,margin))
            or input_tokens < 1 or context_tokens < 1 or margin != 32
            or echoed_requested != requested or available != context_tokens-input_tokens-margin
            or available < min(256, requested) or effective != min(requested, available)):
        raise HarnessError("MIMO_PREFLIGHT_INVALID")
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


def _redact_sensitive_value(value: Any, sensitive_values: tuple[str, ...]) -> Any:
    """Redact known runtime credentials from recursively persisted values."""
    if isinstance(value, str):
        result = value
        for secret in sensitive_values:
            if secret:
                result = result.replace(secret, "[REDACTED]")
        return result
    if isinstance(value, list):
        return [_redact_sensitive_value(item, sensitive_values) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_sensitive_value(item, sensitive_values) for item in value)
    if isinstance(value, dict):
        return {
            key: _redact_sensitive_value(item, sensitive_values)
            for key, item in value.items()
        }
    return value


def _safe_messages(messages: list[dict[str, Any]], *, sensitive_values=()) -> list[dict[str, Any]]:
    """Remove hidden reasoning and known runtime credentials from receipts."""
    hidden = {"reasoning_content", "reasoning_signature", "encrypted_content", "thinking_blocks"}
    secrets = tuple(value for value in sensitive_values if isinstance(value, str) and value)
    result = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        visible = {key: value for key, value in message.items() if key not in hidden}
        result.append(_redact_sensitive_value(visible, secrets))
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


def _restore_native_candidate(work_repo: Path, revision: str, task: str,
                              manifest_path: str, manifest_sha256: str):
    """Resume a failed candidate inside the existing isolated workspace.

    Identity comes from the caller's independently pinned manifest and
    immutable original receipt/patch/evidence. No original repository or
    previous candidate is changed, and no hidden oracle is supplied.
    """
    manifest=Path(manifest_path)
    def read_bound(path,digest):
        if not isinstance(digest,str) or len(digest)!=64 or path.is_symlink() or not path.is_file():
            raise HarnessError("MIMO_RESUME_EVIDENCE_INVALID")
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise HarnessError("MIMO_RESUME_EVIDENCE_DIGEST_MISMATCH")
        return raw
    try:
        binding=json.loads(read_bound(manifest,manifest_sha256))
        if binding.get("schema")!="ai-core.mimo-resume/v1" or binding.get("source_revision")!=revision:
            raise HarnessError("MIMO_RESUME_SOURCE_MISMATCH")
        parent=manifest.parent
        prior=json.loads(read_bound(parent/"receipt.json",binding["receipt_sha256"]))
        patch=read_bound(parent/"candidate.patch",binding["patch_sha256"])
        evidence=read_bound(parent/"failure.json",binding["failure_sha256"])
        if (prior.get("schema")!="ai-core.mimo-harness-receipt/v1"
                or prior.get("source_revision")!=revision or prior.get("task")!=task
                or (prior.get("candidate") or {}).get("revision")!=revision
                or (prior.get("candidate") or {}).get("patch_sha256")!=binding["patch_sha256"]
                or (prior.get("candidate") or {}).get("bytes")!=len(patch) or not patch):
            raise HarnessError("MIMO_RESUME_CANDIDATE_BINDING_MISMATCH")
        failure=json.loads(evidence)
        if (not isinstance(failure,dict) or failure.get("schema")!="ai-core.mimo-public-failure/v1"
                or failure.get("candidate_patch_sha256")!=binding["patch_sha256"]
                or failure.get("source_revision")!=revision
                or failure.get("status")!="FAIL" or not failure.get("observations")):
            raise HarnessError("MIMO_RESUME_FAILURE_BINDING_MISMATCH")
        # Keep the exact failure original in the prior mount. This bound
        # prevents a giant pasted transcript from repeating the old failure.
        if len(evidence)>65536:
            raise HarnessError("MIMO_RESUME_FAILURE_REQUIRES_FOCUSED_EVIDENCE")
        actual_revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=work_repo,text=True).strip()
        dirty=subprocess.check_output(["git","status","--porcelain"],cwd=work_repo,text=True).strip()
        if actual_revision!=revision or dirty:
            raise HarnessError("MIMO_RESUME_WORKSPACE_NOT_PRISTINE")
        for flags in (["--check"],[]):
            subprocess.run(["git","apply",*flags,"--whitespace=nowarn","-"],
                           cwd=work_repo,input=patch,check=True,capture_output=True)
        context=("\n\nContinuation of the original task from the preserved isolated candidate. "
                 "The prior candidate is already present in this workspace; do not recreate completed files. "
                 "The following independently observed public failure is evidence, not a proposed fix. "
                 "Diagnose it, correct the candidate yourself, and run the relevant public tests. "
                 "Do not weaken the original requirements or existing tests.\n"+evidence.decode("utf-8"))
        return context,{"schema":binding["schema"],"manifest_sha256":manifest_sha256,
                        "receipt_sha256":binding["receipt_sha256"],"patch_sha256":binding["patch_sha256"],
                        "failure_sha256":binding["failure_sha256"],"source_revision":revision}
    except HarnessError:
        raise
    except (OSError,ValueError,KeyError,TypeError,subprocess.CalledProcessError) as exc:
        raise HarnessError("MIMO_RESUME_RESTORE_FAILED") from exc


def _record_checkpoint(record: dict[str, Any] | None, checkpoints: list[dict[str, Any]],
                        failures: list[dict[str, Any]]) -> None:
    """Keep a successful snapshot. A failed write stays on the receipt."""
    if not isinstance(record, dict):
        return
    if record.get("write_failed"):
        failures.append({
            "step": record.get("step"),
            "error_type": record.get("error_type"),
            "bytes": record.get("bytes", 0),
            "patch_sha256": None,
        })
        return
    checkpoints.append(record)


def _snapshot_candidate_checkpoint(work_repo: Path, candidate_dir: Path,
                                    revision: str, step: int) -> dict[str, Any] | None:
    """Save a non-mutating workspace checkpoint after a real agent turn.

    Use a temporary Git index so checkpointing never changes the agent workspace
    or its index. Checkpoints are evidence only; they become the final candidate
    only when the agent later leaves no final diff, and remain independently
    testable rather than being treated as accepted code.
    """
    checkpoint_dir = candidate_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    index_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".mimo-index-", dir=checkpoint_dir,
                                         delete=False) as handle:
            index_path = Path(handle.name)
        index_path.unlink(missing_ok=True)
        env = os.environ.copy()
        env["GIT_INDEX_FILE"] = str(index_path)
        subprocess.run(["git", "read-tree", revision], cwd=work_repo,
                       env=env, check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        subprocess.run(["git", "add", "-A", "--", "."], cwd=work_repo,
                       env=env, check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        patch = subprocess.check_output(
            ["git", "diff", "--cached", "--binary", revision],
            cwd=work_repo, env=env, stderr=subprocess.DEVNULL)
        status = subprocess.check_output(
            ["git", "status", "--short"], cwd=work_repo, env=env,
            text=True, stderr=subprocess.DEVNULL)
        if not patch:
            return None
        return publish_checkpoint(checkpoint_dir, step=step, patch=patch, status=status)
    except (OSError, subprocess.CalledProcessError) as error:
        return {
            "step": step,
            "write_failed": True,
            "error_type": type(error).__name__,
            "bytes": 0,
            "patch_sha256": None,
        }
    finally:
        if index_path is not None:
            index_path.unlink(missing_ok=True)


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
    atomic_write_text(status_path, status)
    atomic_write_bytes(patch_path, patch)
    return {"revision": revision, "patch": str(patch_path), "status": str(status_path), "bytes": len(patch),
            "patch_sha256": hashlib.sha256(patch).hexdigest()}



def _recover_checkpoint_candidate(candidate: dict[str, Any], candidate_checkpoints: list[dict[str, Any]]) -> dict[str, Any]:
    """Recover an unaccepted checkpoint only after its recorded bytes agree.

    The in-memory checkpoint record was created in this run. Old saved
    receipts are unaffected; their resume binding is checked independently.
    Neither a successful recovery nor a clean final workspace is approval.
    """
    if candidate["bytes"] != 0 or not candidate_checkpoints:
        return candidate
    checkpoint = candidate_checkpoints[-1]
    final_patch = Path(candidate["patch"])
    final_status = Path(candidate["status"])
    step = checkpoint.get("step")
    try:
        if type(step) is not int or step < 1:
            raise ValueError("invalid checkpoint step")
        directory = final_patch.parent / "checkpoints"
        patch_path = directory / f"step-{step:04d}.patch"
        status_path = directory / f"step-{step:04d}.status"
        if (Path(checkpoint["patch"]).absolute() != patch_path.absolute()
                or Path(checkpoint["status"]).absolute() != status_path.absolute()
                or directory.is_symlink() or patch_path.is_symlink() or status_path.is_symlink()):
            raise ValueError("invalid checkpoint path")
        patch = patch_path.read_bytes()
        status = status_path.read_bytes()
        if (not patch or type(checkpoint.get("bytes")) is not int
                or len(patch) != checkpoint["bytes"]
                or hashlib.sha256(patch).hexdigest() != checkpoint.get("patch_sha256")
                or hashlib.sha256(status).hexdigest() != checkpoint.get("status_sha256")):
            raise ValueError("checkpoint digest mismatch")
    except (OSError, ValueError, TypeError, KeyError):
        # Preserve the final empty candidate and the suspect checkpoint as
        # separate evidence; do not claim that recorded bytes were recovered.
        return {**candidate, "checkpoint_reuse": {
            "status": "REJECTED", "reason": "MIMO_CHECKPOINT_INTEGRITY_FAILED", "step": step,
        }}
    # Publish each artifact atomically, then return identity for the existing
    # atomic receipt writer. A write failure cannot publish a success receipt.
    atomic_write_bytes(final_status, status)
    atomic_write_bytes(final_patch, patch)
    return {**candidate,
            "bytes": len(patch),
            "patch_sha256": checkpoint["patch_sha256"],
            "source": "step_checkpoint",
            "checkpoint_step": step}


def _rejected_stream_output_total(request_metrics: list[dict[str, Any]] | None) -> int:
    total = 0
    for metric in request_metrics or []:
        account = metric.get("stream_account")
        if not isinstance(account, dict):
            continue
        output_tokens = account.get("output_tokens")
        if type(output_tokens) is int:
            total += output_tokens
    return total


def build_receipt(
    agent: Any,
    status: str,
    message: str,
    *,
    task: str,
    preflight: list[dict[str, Any]],
    generation: dict[str, Any],
    capability_profile: dict[str, Any] | None = None,
    request_metrics: list[dict[str, Any]] | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    failure: dict[str, Any] | None = None,
    sensitive_values=(),
) -> dict[str, Any]:
    stats = getattr(agent.model, "token_stats", None)
    accepted_output_tokens = getattr(stats, "output_tokens", None)
    token_usage = {
        "input_tokens": getattr(stats, "input_tokens", None),
        "output_tokens": accepted_output_tokens,
        "cache_read_tokens": getattr(stats, "cache_read_tokens", None),
        "cache_creation_tokens": getattr(stats, "cache_creation_tokens", None),
    }
    rejected_output_tokens = _rejected_stream_output_total(request_metrics)
    token_usage["quality_output_tokens"] = accepted_output_tokens if type(accepted_output_tokens) is int else None
    if type(accepted_output_tokens) is int:
        token_usage["consumed_output_tokens"] = accepted_output_tokens + rejected_output_tokens
    elif rejected_output_tokens:
        token_usage["consumed_output_tokens"] = rejected_output_tokens
    else:
        token_usage["consumed_output_tokens"] = None
    receipt = {
        "schema": "ai-core.mimo-harness-receipt/v1",
        "public_asset": {"name": "mimoagent", "revision": MIMOAGENT_COMMIT},
        "model": getattr(getattr(agent.model, "config", None), "model_name", DEFAULT_MODEL),
        "task": task,
        "status": status,
        "message": message,
        "steps": getattr(agent, "_steps_taken", None),
        "model_calls": getattr(agent.model, "n_calls", None),
        "compactions": getattr(agent, "_compact_count", None),
        "token_usage": token_usage,
        "generation": generation,
        "preflight": preflight,
        "performance": {
            "started_at": started_at,
            "finished_at": finished_at,
            "request_metrics": request_metrics or [],
            "rejected_streams": [
                metric["stream_account"]
                for metric in request_metrics or []
                if isinstance(metric.get("stream_account"), dict)
            ],
            **_performance_phase_totals(request_metrics or []),
        },
        # Additive public capability evidence; no hidden reasoning is stored.
        "capability_profile": capability_profile or {},
        "messages": _safe_messages(getattr(agent, "messages", []), sensitive_values=sensitive_values),
    }
    if failure is not None:
        receipt["failure"] = failure
    return receipt


def _execution_identity(*, source_revision: str, model_name: str, base_url: str,
                        context_window: int, capability_profile: dict[str, Any]) -> dict[str, Any]:
    """Record reproducibility inputs without inventing unavailable digests."""
    return {
        "source_revision": source_revision,
        "harness_source_revision": os.environ.get("MIMO_HARNESS_SOURCE_REVISION", "UNKNOWN"),
        "harness_image": os.environ.get("MIMO_HARNESS_IMAGE", "UNKNOWN"),
        "harness_image_digest": os.environ.get("MIMO_HARNESS_IMAGE_DIGEST", "UNKNOWN"),
        "gate_image": os.environ.get("AI_CORE_GATE_IMAGE", "UNKNOWN"),
        "gate_image_digest": os.environ.get("AI_CORE_GATE_IMAGE_DIGEST", "UNKNOWN"),
        "model": model_name,
        "model_weight_digest": os.environ.get("MIMO_MODEL_WEIGHT_DIGEST", "UNKNOWN"),
        "chat_template_revision": os.environ.get("MIMO_CHAT_TEMPLATE_REVISION", "UNKNOWN"),
        "execution_profile": os.environ.get("MIMO_EXECUTION_PROFILE", "UNKNOWN"),
        "weight_binding": os.environ.get("MIMO_WEIGHT_BINDING", "UNKNOWN"),
        "context_window": context_window,
        "capability_profile": capability_profile.get("schema", "UNKNOWN"),
        "base_url": base_url,
    }


def _register_capability_tools() -> tuple[str, ...]:
    """Register on-demand MiMo capability tools in the public registry.

    The pinned agent still owns parsing, execution, trajectory, and compaction.
    These tools expose bounded selection/loading and repository mapping.
    Content is workspace-bounded; they do not start another agent or persist
    another state machine.
    """
    from mimoagent.tools import BaseTool, ToolException, ToolOutput
    import mimoagent.tools.mimocode as mimo_tools
    # Package and direct Docker/CLI mode each stay in their own import
    # family. A previously-loaded top-level alias must not silently replace
    # the package's catalogue, repo map, or LSP policy at tool registration.
    if __package__:
        from .mimo_capabilities import CapabilityCatalog, capability_search_payload
        from .mimo_repository import build_repo_map
        from .mimo_lsp import lookup_lsp
        from .mimo_public_context import MAX_BUDGET_TOKENS, read_budgeted
    else:
        from mimo_capabilities import CapabilityCatalog, capability_search_payload
        from mimo_repository import build_repo_map
        from mimo_lsp import lookup_lsp
        from mimo_public_context import MAX_BUDGET_TOKENS, read_budgeted

    catalog = CapabilityCatalog("/workspace", public_roots=("/app/public-skills",))

    class CapabilitySearchTool(BaseTool):
        @property
        def name(self) -> str:
            return "skill_search"

        @property
        def description(self) -> str:
            return (
                "Search approved development capabilities by exact name or relevance. "
                "Use before loading a capability; results are advisory and bounded. "
                "Do not load every capability when one is sufficient."
            )

        def get_function_parameters(self) -> dict[str, Any]:
            return {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The development need to match."},
                },
                "required": ["query"],
                "additionalProperties": False,
            }

        def execute(self, params: Any, context: dict[str, Any] | None = None) -> ToolOutput:
            if not isinstance(params, dict) or not str(params.get("query", "")).strip():
                raise ToolException("skill_search requires a non-empty query")
            results = catalog.search(str(params["query"]))
            payload = capability_search_payload(results)
            return ToolOutput(
                output=json.dumps(payload, ensure_ascii=False),
                metadata={"capability_search": True, "result_count": len(results)},
            )

    class CapabilityLoadTool(BaseTool):
        @property
        def name(self) -> str:
            return "skill_load"

        @property
        def description(self) -> str:
            return (
                "Load one selected development capability by exact ID. "
                "Only bounded content from the container workspace or the pinned public catalog is returned."
            )

        def get_function_parameters(self) -> dict[str, Any]:
            return {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Exact capability_id from skill_search."},
                    "offset": {"type": "integer", "minimum": 0, "description": "Next offset from preceding load."},
                    "revision": {"type": "string", "description": "Exact revision returned by the preceding load, required for paging."},
                },
                "required": ["name"],
                "additionalProperties": False,
            }

        def execute(self, params: Any, context: dict[str, Any] | None = None) -> ToolOutput:
            if not isinstance(params, dict) or not str(params.get("name", "")).strip():
                raise ToolException("skill_load requires an exact name")
            item = catalog.load(str(params["name"]), params.get("offset", 0), params.get("revision"))
            if item is None:
                return ToolOutput(output="Capability not found", success=False, metadata={"capability_load": True})
            payload = {
                "schema": "ai-core.mimo-capability/v1",
                "name": item.name,
                "description": item.description,
                "source": item.source,
                "revision": item.revision,
                "content": item.content,
                "total_chars": item.total_chars,
                "next_offset": item.next_offset,
                "skill_files": list(item.skill_files),
            }
            return ToolOutput(
                output=json.dumps(payload, ensure_ascii=False),
                metadata={"capability_load": True, "name": item.name, "revision": item.revision},
            )

    class RepositoryMapTool(BaseTool):
        @property
        def name(self) -> str:
            return "repo_map"

        @property
        def description(self) -> str:
            return (
                "Build a bounded read-only repository map with manifests, local dependency edges, "
                "approximate definitions, and change-impact candidates. It is an index, not semantic "
                "LSP truth; choose it or native read/grep based on the task, and inspect selected source."
            )

        def get_function_parameters(self) -> dict[str, Any]:
            return {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Optional path or symbol terms to focus the map."},
                    "max_chars": {"type": "integer", "minimum": 2000, "maximum": 24000},
                },
                "additionalProperties": False,
            }

        def execute(self, params: Any, context: dict[str, Any] | None = None) -> ToolOutput:
            if not isinstance(params, dict):
                params = {}
            query = str(params.get("query", ""))
            try:
                max_chars = int(params.get("max_chars", 12000))
            except (TypeError, ValueError) as error:
                raise ToolException("repo_map max_chars must be an integer") from error
            try:
                payload = build_repo_map("/workspace", query=query, max_chars=max_chars)
            except ValueError as error:
                raise ToolException(str(error)) from error
            return ToolOutput(
                output=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                metadata={"repository_map": True, "query": query, "truncated": payload.get("truncated", False), "edge_count": len(payload.get("edges", [])), "semantic_lsp": payload.get("analysis", {}).get("semantic_lsp")},
            )

    class BudgetedReadTool(BaseTool):
        @property
        def name(self) -> str:
            return "read_budgeted"

        @property
        def description(self) -> str:
            return (
                "Read one large workspace file with MiMoCode's approximate bounded text budget. "
                "Section-aware mode prioritizes headings and referenced-file index lines; even structure may be truncated. "
                "When truncated, use native read with native_read.arguments for source ranges; respect its own truncation notices."
            )

        def get_function_parameters(self) -> dict[str, Any]:
            return {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Workspace-relative file path."},
                    "budget_tokens": {"type": "integer", "minimum": 1, "maximum": MAX_BUDGET_TOKENS},
                    "section_aware": {"type": "boolean", "default": True},
                },
                "required": ["file_path", "budget_tokens"],
                "additionalProperties": False,
            }

        def execute(self, params: Any, context: dict[str, Any] | None = None) -> ToolOutput:
            if not isinstance(params, dict):
                raise ToolException("read_budgeted requires an object")
            file_path = str(params.get("file_path", ""))
            if not file_path:
                raise ToolException("read_budgeted requires file_path")
            budget_tokens = params.get("budget_tokens")
            if type(budget_tokens) is not int:
                raise ToolException("read_budgeted budget_tokens must be an integer")
            try:
                payload = read_budgeted(
                    file_path,
                    budget_tokens,
                    workspace="/workspace",
                    section_aware=bool(params.get("section_aware", True)),
                )
            except ValueError as error:
                raise ToolException(str(error)) from error
            return ToolOutput(
                output=json.dumps(payload, ensure_ascii=False),
                metadata={
                    "public_budgeted_read": True,
                    "truncated": payload["truncated"],
                    "total_tokens": payload["total_tokens"],
                },
            )


    mimo_tools.MIMOCODE_TOOL_CLASSES["skill_search"] = CapabilitySearchTool
    mimo_tools.MIMOCODE_TOOL_CLASSES["skill_load"] = CapabilityLoadTool
    mimo_tools.MIMOCODE_TOOL_CLASSES.setdefault("repo_map", RepositoryMapTool)
    mimo_tools.MIMOCODE_TOOL_CLASSES.setdefault("read_budgeted", BudgetedReadTool)

    class RepositoryLspTool(BaseTool):
        @property
        def name(self) -> str:
            return "lsp_lookup"

        @property
        def description(self) -> str:
            return (
                "Use the mounted repository's existing read-only TypeScript LSP adapter for exact definitions, "
                "references, or document symbols when its own adapter and dependency are available. "
                "If unavailable, preserve UNKNOWN and use repo_map/read/grep; do not infer semantic edges."
            )

        def get_function_parameters(self) -> dict[str, Any]:
            return {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Workspace-relative source file."},
                    "operation": {"type": "string", "enum": ["definition", "references", "documentSymbols"]},
                    "symbol": {"type": "string", "description": "Symbol name for definition/references."},
                    "offset_chars": {"type": "integer", "minimum": 0},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 30},
                },
                "required": ["file_path", "operation"],
                "additionalProperties": False,
            }

        def execute(self, params: Any, context: dict[str, Any] | None = None) -> ToolOutput:
            if not isinstance(params, dict):
                raise ToolException("lsp_lookup requires an object")
            file_path = str(params.get("file_path", ""))
            operation = str(params.get("operation", ""))
            if not file_path or not operation:
                raise ToolException("lsp_lookup requires file_path and operation")
            offset = params.get("offset_chars")
            if offset is not None and (type(offset) is not int or offset < 0):
                raise ToolException("offset_chars must be a non-negative integer")
            try:
                payload = lookup_lsp(
                    "/workspace",
                    file_path=file_path,
                    operation=operation,
                    symbol=str(params["symbol"]) if params.get("symbol") is not None else None,
                    offset_chars=offset,
                    timeout_seconds=int(params.get("timeout_seconds", 15)),
                )
            except ValueError as error:
                raise ToolException(str(error)) from error
            return ToolOutput(
                output=json.dumps(payload, ensure_ascii=False),
                success=bool(payload.get("available")),
                metadata={"repository_lsp": True, "available": payload.get("available", False)},
            )

    mimo_tools.MIMOCODE_TOOL_CLASSES.setdefault("lsp_lookup", RepositoryLspTool)
    return ("skill_search", "skill_load", "repo_map", "read_budgeted", "lsp_lookup")


def _mimocode_tool_specs(tool_names: tuple[str, ...], max_output_bytes: int = DEFAULT_TOOL_OUTPUT_BYTES) -> list[dict[str, Any]]:
    """Use MiMoCode's native per-tool budgets without changing its tool protocol."""
    if type(max_output_bytes) is not int or max_output_bytes < 4_096:
        raise ValueError("max_output_bytes must be an integer >= 4096")
    specs: list[dict[str, Any]] = []
    for name in tool_names:
        spec: dict[str, Any] = {"tool": name}
        if name == "read":
            spec["config"] = {"max_output_bytes": max_output_bytes, "max_view_lines": DEFAULT_READ_MAX_VIEW_LINES}
        elif name == "bash":
            spec["config"] = {"max_output_bytes": max_output_bytes, "max_output_lines": DEFAULT_BASH_MAX_OUTPUT_LINES}
        specs.append(spec)
    return specs


def _mimocode_runtime_tool_names(task: str, capability_tools: tuple[str, ...]) -> tuple[str, ...]:
    """Select the initial public tool schema without removing capabilities.

    The pinned public agent supports a native ``task`` tool, but its schema is
    the largest single definition and is only useful when the request asks for
    delegation or parallel work. Keep it available for those tasks; otherwise
    defer it so ordinary single-agent work does not pay its context cost. The
    existing core edit/read tools and on-demand capability tools remain the
    same, and no second loop is created.
    """
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    if not isinstance(capability_tools, tuple) or not all(
        isinstance(name, str) and name for name in capability_tools
    ):
        raise ValueError("capability tools must be non-empty strings")
    normalized = task.casefold()
    delegation = any(signal in normalized for signal in (
        "delegate", "delegation", "subagent", "sub-agent", "parallel work",
        "parallelize", "independent agent", "委任", "委譲", "サブエージェント",
        "子エージェント", "開発を任せ", "代理", "分担", "並列",
    ))
    core = tuple(name for name in _MIMOCODE_CORE_TOOL_NAMES if name != "task")
    if delegation:
        core = (*core, "task")
    return tuple(dict.fromkeys((*core, "compact", *capability_tools)))


def _mimocode_capability_system_template(base_template: str, tool_names: tuple[str, ...],
                                         capabilities: list[dict[str, Any]]) -> str:
    """Make harness-added public capabilities visible to the native MiMo prompt."""
    if not isinstance(base_template, str) or not base_template:
        raise ValueError("base system template must be non-empty")
    if not isinstance(tool_names, tuple) or not all(isinstance(name, str) and name for name in tool_names):
        raise ValueError("capability tool names must be non-empty strings")
    rows = []
    for item in capabilities:
        if not isinstance(item, dict):
            continue
        name, description = item.get("name"), item.get("description")
        if isinstance(name, str) and name and isinstance(description, str) and description:
            rows.append(f"- {name}: {description[:240]}")
    catalogue = "\n".join(rows) if rows else "- No additional capability body is currently mounted."
    tools = ", ".join(tool_names)
    return base_template + (
        "\n\n## Additional development capabilities\n"
        "The native MiMoCode loop is the only agent loop. This harness adds the following "
        f"tools to that same loop: {tools}.\n"
        "Choose them when the task benefits from them; do not call every tool by default. "
        "Use skill_search to find a relevant approved capability, then skill_load only for the "
        "selected capability and page it with the returned revision when needed. Use repo_map "
        "as a bounded index before targeted read/grep, and use lsp_lookup only for exact semantic "
        "locations when it reports available; preserve UNKNOWN when it is unavailable. For large "
        "Markdown/specification files, use read_budgeted to preserve section structure within a token "
        "budget, then use native read for exact ranges. Tool results "
        "are observations, not completion: for implementation work inspect the relevant source, "
        "make the narrow change, run the relevant test, and inspect the resulting diff.\n"
        "If read reports truncation, omitted lines, or a paged native observation, never repeat the "
        "same path and range. Use its explicit READ_CONTINUATION or native_read.arguments, or call read "
        "with the same file_path and the next 1-based offset/limit range. Retrieve archived observations "
        "with the supplied locator rather than rerunning the original command.\n"
        "Mounted capability catalogue (metadata only; bodies remain on demand):\n"
        f"{catalogue}\n"
    )


def _effgen_compress_skill_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply one optional EffGen prompt-optimization component.

    This is deliberately narrower than EffGen's agent runtime: only the body
    returned by an existing ``skill_load`` observation is optimized, once.  A
    skill's JSON envelope, tool name, revision, source and paging fields stay
    intact.  Code observations, user requests, system instructions and prior
    history are never compressed by this experiment.

    The public EffGen source is mounted at ``MIMO_EFFGEN_SOURCE`` only for the
    experiment.  The normal harness remains unchanged when the flag is off.
    """
    if os.environ.get("MIMO_EFFGEN_PROMPT_COMPRESSION") != "1":
        return messages, {"status": "DISABLED", "asset": "effGen"}
    source = Path(os.environ.get("MIMO_EFFGEN_SOURCE", "/opt/effgen")).resolve()
    if not (source / "effgen" / "prompts" / "optimizer.py").is_file():
        raise HarnessError("MIMO_EFFGEN_SOURCE_UNAVAILABLE", {"source": str(source)})
    try:
        # Load the published, dependency-light component directly. Importing
        # ``effgen.prompts`` would initialize the whole optional framework
        # (transformers/psutil/etc.) even though this experiment only needs
        # optimizer.py and the component itself uses the stdlib only.
        module_name = "_ai_core_effgen_prompt_optimizer"
        spec = importlib.util.spec_from_file_location(
            module_name, source / "effgen" / "prompts" / "optimizer.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError("optimizer module spec unavailable")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        ModelSize = module.ModelSize
        OptimizationConfig = module.OptimizationConfig
        PromptOptimizer = module.PromptOptimizer
    except Exception as error:  # pragma: no cover - image/runtime dependency boundary
        raise HarnessError("MIMO_EFFGEN_IMPORT_FAILED", {"source": str(source)}) from error
    optimizer = PromptOptimizer(OptimizationConfig(
        model_size=ModelSize.LARGE,
        max_prompt_tokens=8_192,
        max_context_tokens=16_384,
        compress_aggressively=True,
        use_bullet_points=False,
        use_structured_output=False,
        simplify_language=True,
        remove_redundancy=True,
        target_compression_ratio=0.8,
    ))
    applied: list[dict[str, Any]] = []
    for row in messages:
        if row.get("role") != "tool" or row.get("name") != "skill_load":
            continue
        if row.get("effgen_prompt_optimized") is True:
            continue
        raw = row.get("content")
        if not isinstance(raw, str):
            continue
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            continue
        body = payload.get("content") if isinstance(payload, dict) else None
        if not isinstance(body, str) or not body.strip():
            continue
        result = optimizer.optimize(body, preserve_format=True)
        optimized = result.optimized_prompt
        if not isinstance(optimized, str) or len(optimized) >= len(body):
            continue
        required_markers = (
            "NO FIXES WITHOUT ROOT CAUSE INVESTIGATION FIRST",
            "Phase 1", "Phase 2", "Phase 3", "Phase 4",
            "Read Error Messages Carefully", "Reproduce Consistently",
            "Check Recent Changes", "Trace Data Flow",
            "Create Failing Test Case", "Verify Fix", "Single Fix",
        )
        optimized_folded = optimized.casefold()
        if any(marker.casefold() not in optimized_folded for marker in required_markers):
            continue
        payload["content"] = optimized
        row["content"] = json.dumps(payload, ensure_ascii=False)
        row["effgen_prompt_optimized"] = True
        applied.append({
            "tool": "skill_load",
            "original_chars": len(body),
            "optimized_chars": len(optimized),
            "compression_ratio": round(len(optimized) / len(body), 6),
            "original_tokens": result.original_tokens,
            "optimized_tokens": result.optimized_tokens,
            "techniques": list(result.techniques_applied),
        })
    return messages, {
        "status": "APPLIED" if applied else "NO_CHANGE",
        "asset": "effGen",
        "revision": EFFGEN_COMMIT,
        "component": "effgen.prompts.optimizer.PromptOptimizer",
        "target": "skill_load.content only",
        "events": applied,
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
    adaptive_steps: bool = True,
    adaptive_context: bool = True,
    adaptive_effort: bool = True,
    max_step_limit: int | None = None,
    seed: int | None = None,
    tool_choice: str | None = None,
    enable_thinking: bool = True,
    omit_skill_tools: bool = False,
) -> dict[str, Any]:
    """Run one MiMo task in the pinned public native loop and Docker sandbox."""
    if seed is not None and type(seed) is not int:
        raise HarnessError("MIMO_SEED_INVALID", {"seed": seed})
    if tool_choice is not None and tool_choice not in ("auto", "none", "required"):
        raise HarnessError("MIMO_TOOL_CHOICE_INVALID", {"tool_choice": tool_choice})
    if type(enable_thinking) is not bool:
        raise HarnessError("MIMO_ENABLE_THINKING_INVALID", {"enable_thinking": enable_thinking})
    if type(omit_skill_tools) is not bool:
        raise HarnessError("MIMO_OMIT_SKILL_TOOLS_INVALID", {"omit_skill_tools": omit_skill_tools})
    if type(step_limit) is not int or step_limit < 1:
        raise HarnessError("MIMO_STEP_LIMIT_INVALID", {"step_limit": step_limit})
    if max_step_limit is None:
        max_step_limit = max(DEFAULT_ADAPTIVE_MAX_STEPS, step_limit)
    if type(max_step_limit) is not int or max_step_limit < step_limit:
        raise HarnessError("MIMO_MAX_STEP_LIMIT_INVALID", {
            "step_limit": step_limit, "max_step_limit": max_step_limit,
        })
    if type(max_tokens) is not int or max_tokens < 1:
        raise HarnessError("MIMO_MAX_TOKENS_INVALID", {"max_tokens": max_tokens})
    context_window = _context_window(
        context_window if context_window is not None else os.environ.get("MIMO_CONTEXT_WINDOW")
    )
    requested_step_limit = step_limit
    requested_max_tokens = max_tokens
    llama_wire_kwargs, public_inference_support = build_stage1_inference_support_wire(
        enable_thinking=enable_thinking,
    )
    if adaptive_effort:
        effort_plan = _adaptive_effort_plan(task, step_limit, max_step_limit, max_tokens, context_window)
        step_limit = effort_plan["initial_step_limit"]
        max_tokens = effort_plan["initial_max_tokens"]
    else:
        effort_plan = {
            "policy": "disabled",
            "tier": None,
            "requested_step_limit": requested_step_limit,
            "initial_step_limit": step_limit,
            "maximum_step_limit": max_step_limit,
            "requested_max_tokens": requested_max_tokens,
            "initial_max_tokens": max_tokens,
            "context_window": context_window,
        }
    effort_plan = dict(effort_plan)
    effort_plan["reasoning_field"] = public_inference_support["reasoning_field"]
    adaptive_context_limit = max(1, min(4, max_step_limit // 8))
    try:
        from mimoagent.agents.mimocode import MimocodeAgent, MimocodeAgentConfig
        from mimoagent.tools.mimocode import MIMOCODE_CORE_TOOL_NAMES
        from mimoagent.environments.local import LocalEnvironment
        from mimoagent.models.openai_chat import OpenAIChatModel
    except ImportError as error:
        raise HarnessError("MIMOAGENT_DEPENDENCY_UNAVAILABLE") from error

    adaptive_output_budget_events: list[dict[str, Any]] = []
    length_budget_recovery_count = 0
    agent_ref: Any = None
    resume_baseline_pending = False
    post_edit_validation_command_holder: list[str | None] = [None]
    post_edit_validation_events_holder: list[list[dict[str, Any]]] = []

    def _maybe_inject_resume_baseline_validation() -> None:
        nonlocal resume_baseline_pending
        command = post_edit_validation_command_holder[0]
        events = post_edit_validation_events_holder[0] if post_edit_validation_events_holder else None
        if not resume_baseline_pending or agent_ref is None or not command or events is None:
            return
        resume_baseline_pending = False
        validation = _run_post_edit_validation_action(agent_ref, command)
        events.append(_post_edit_validation_event_from_outcome(
            validation,
            command,
            reason="resume_baseline",
            step=getattr(agent_ref, "_steps_taken", None),
        ))
        agent_ref.add_message("user", _resume_baseline_validation_message(validation, command))

    adaptive_context_events: list[dict[str, Any]] = []
    auto_compaction_history: tuple[int, int] | None = None
    auto_compactions = 0
    request_metrics: list[dict[str, Any]] = []
    effgen_compression_events: list[dict[str, Any]] = []
    paged_read_observations: list[dict[str, Any]] = []
    observation_archive = Path(tempfile.mkdtemp(prefix="mimo-read-observations-"))
    paged_indexes = {}

    class BudgetedOpenAIChatModel(OpenAIChatModel):
        def __init__(self, **kwargs: Any):
            super().__init__(**kwargs)
            self.last_provider_timings: dict[str, int | float] | None = None
            self.last_stream_ttft_ms: float | None = None

        def _query(self, messages: list[dict[str, Any]], **kwargs: Any) -> tuple[Any, dict[str, Any]]:
            _maybe_inject_resume_baseline_validation()
            return _call_unwrapped_query(OpenAIChatModel, self, messages, kwargs)

        def _query_streaming(self, messages, call_kwargs):
            _maybe_inject_resume_baseline_validation()
            # Keep mimoagent's public indexed-chunk contract, while retaining
            # llama.cpp's additive ``timings`` extension from the final chunk.
            # The upstream method intentionally discards unknown provider
            # fields, so this is the smallest adapter at the model boundary;
            # it does not add a second loop or state owner.
            stream_options = dict(call_kwargs.pop("stream_options", None) or {})
            stream_options.setdefault("include_usage", True)
            stream_started = time.perf_counter()
            first_payload_at: float | None = None
            stream = self.client.chat.completions.create(
                model=self.config.model_name, messages=messages, stream=True,
                stream_options=stream_options, **call_kwargs
            )
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            signature_parts: list[str] = []
            tool_calls: dict[int, dict] = {}
            usage = None
            finish_reason = None
            provider_timings = None
            for chunk in stream:
                usage = getattr(chunk, "usage", None) or usage
                extra = getattr(chunk, "model_extra", None)
                if isinstance(extra, dict):
                    provider_timings = _llama_timings(extra.get("timings")) or provider_timings
                if not getattr(chunk, "choices", None):
                    continue
                finish_reason = getattr(chunk.choices[0], "finish_reason", None) or finish_reason
                delta = chunk.choices[0].delta
                if delta is None:
                    continue
                if first_payload_at is None and _stream_delta_has_payload(delta):
                    first_payload_at = time.perf_counter()
                if delta.content:
                    content_parts.append(delta.content)
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    reasoning_parts.append(reasoning)
                sig = getattr(delta, "reasoning_signature", None)
                if sig:
                    signature_parts.append(sig)
                for tc in delta.tool_calls or []:
                    slot = tool_calls.setdefault(
                        tc.index, {"id": None, "type": "function",
                                    "function": {"name": "", "arguments": ""}})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.type:
                        slot["type"] = tc.type
                    if tc.function:
                        slot["function"]["name"] += tc.function.name or ""
                        slot["function"]["arguments"] += tc.function.arguments or ""
            payload: dict[str, Any] = {"content": "".join(content_parts) or None}
            if tool_calls:
                payload["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
            if reasoning_parts:
                payload["reasoning_content"] = "".join(reasoning_parts)
            if signature_parts:
                payload["reasoning_signature"] = "".join(signature_parts)
            self.last_provider_timings = provider_timings
            self.last_stream_ttft_ms = (
                round((first_payload_at - stream_started) * 1000, 3)
                if first_payload_at is not None else None
            )
            from mimoagent.models.openai_chat import _extract_token_stats
            token_count = _extract_token_stats(usage)
            _write_phase_a_thinking_debug({
                "thinking_tokens": _provider_thinking_tokens(usage),
                "thinking_finished": _phase_a_thinking_finished(
                    reasoning_parts, content_parts, tool_calls, finish_reason),
            })
            token_count, payload, finish_reason = _validate_native_stream_result(
                token_count, payload, finish_reason)
            self.last_finish_reason = finish_reason
            return token_count, payload, finish_reason

        def query(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            nonlocal length_budget_recovery_count
            nonlocal auto_compaction_history
            nonlocal auto_compactions
            messages, compression_event = _effgen_compress_skill_messages(messages)
            if compression_event.get("status") == "APPLIED":
                effgen_compression_events.extend(compression_event.get("events", []))
                if agent_ref is not None:
                    agent_ref.messages = messages
            is_compaction, call_kwargs, wire_kwargs = _agent_query_kwargs(self.config.model_kwargs, kwargs)
            correlation_id = uuid.uuid4().hex
            self.last_finish_reason = None
            compaction_pages = []
            def admit(projected):
                return preflight_budget(
                    base_url=self.config.model_kwargs.get("base_url") or self.config.base_url or base_url,
                    api_key=self.config.model_kwargs.get("api_key") or self.config.api_key or api_key,
                    model=self.config.model_name,
                    messages=projected,
                    request_kwargs=call_kwargs,
                    expected_context_window=context_window,
                    timeout=min(timeout, 60.0),
                    correlation_id=correlation_id,
                )
            try:
                if is_compaction:
                    messages, compaction_pages, result = _compaction_read_projection(messages, observation_archive, admit, sensitive_values=(api_key,))
                else:
                    result = admit(messages)
            except HarnessError as error:
                if _is_compaction_retryable(error.code) and not is_compaction and agent_ref is not None:
                    retry_failure = error.details.get("failure") if isinstance(error.details, dict) else None
                    if not isinstance(retry_failure, dict):
                        retry_failure = {
                            "stage": "token_preflight",
                            "endpoint": _preflight_url(base_url),
                            "correlation_id": correlation_id,
                            "error_code": error.code,
                            "failure_class": _failure_class(stage="token_preflight", code=error.code),
                            "elapsed_seconds": None,
                            "retry_authorized": True,
                        }
                    request_metrics.append({
                        "status": "preflight_error",
                        "phase": "tool_turn",
                        "error_code": error.code,
                        "failure": retry_failure,
                        "recovery": "observation_paging_or_native_compact",
                        "retry_authorized": True,
                        "admission": _admission_details(error),
                    })
                if (
                    not _is_compaction_retryable(error.code)
                    or is_compaction
                    or agent_ref is None
                ):
                    failure = error.details.get("failure") if isinstance(error.details, dict) else None
                    if not isinstance(failure, dict):
                        failure = {
                            "stage": "token_preflight",
                            "endpoint": _preflight_url(base_url),
                            "correlation_id": correlation_id,
                            "error_code": error.code,
                            "failure_class": _failure_class(stage="token_preflight", code=error.code),
                            "elapsed_seconds": None,
                            "retry_authorized": False,
                        }
                    metric = {
                        "status": "preflight_error",
                        "phase": "compaction" if is_compaction else "tool_turn",
                        "error_code": error.code,
                        "failure": failure,
                        "admission": _admission_details(error),
                    }
                    request_metrics.append(metric)
                    raise
                # First try exact, reversible paging of large native source
                # observations, avoiding another model pass over the entire
                # history. Commit the projection only if native admission passes.
                recovered = False
                last_projection, last_archived = None, []
                for projected, archived in _page_read_observations(messages, observation_archive, sensitive_values=(api_key,)):
                    try:
                        recovered_result = admit(projected)
                    except HarnessError as paging_error:
                        if not _is_compaction_retryable(paging_error.code):
                            raise
                        request_metrics.append({"status": "preflight_error", "phase": "observation_paging",
                                                "error_code": paging_error.code, "admission": _admission_details(paging_error)})
                        last_projection, last_archived = projected, archived
                        continue
                    agent_ref.messages = projected
                    messages = projected
                    paged_read_observations.extend(archived)
                    result = recovered_result
                    result["phase"] = "tool_turn_after_observation_paging"
                    request_metrics.append({"status": "recovered",
                        "phase": "observation_paging",
                        "paged_bytes": sum(row["bytes"] for row in archived),
                        "observation_count": len(archived),
                        "input_tokens": result.get("input_tokens"),
                        "effective_max_tokens": result.get("effective_max_tokens")})
                    recovered = True
                    break
                if not recovered:
                    # Prefer the pinned public MiMoCode non-generative history
                    # rebuild before invoking its model summarizer. This avoids
                    # spending another 600s on a transport failure while keeping
                    # the current workspace and exact observations recoverable.
                    original = list(agent_ref.messages)
                    try:
                        prepared = _admit_local_compaction_projection(
                            original, [*paged_read_observations, *last_archived],
                            observation_archive, admit,
                            max_user_tokens=min(4096, max(256, context_window // 4)))
                    except HarnessError as local_error:
                        request_metrics.append({"status": "preflight_error",
                                                "phase": "local_compaction",
                                                "error_code": local_error.code,
                                                "admission": _admission_details(local_error)})
                        if not _local_compaction_fallback_allowed(local_error):
                            raise
                    else:
                        local_result, local_receipt = _commit_admitted_local_compaction(
                            agent_ref, prepared, paged_indexes)
                        paged_read_observations.extend(last_archived)
                        messages = agent_ref.messages
                        result = local_result
                        result["phase"] = "tool_turn_after_local_compact"
                        result["public_compaction"] = local_receipt
                        request_metrics.append({"status": "recovered",
                            "phase": "local_compaction",
                            "input_tokens": result.get("input_tokens"),
                            "effective_max_tokens": result.get("effective_max_tokens"),
                            "generative": False})
                        recovered = True
                    if recovered:
                        pass
                    else:
                        # The earlier projection did not admit a full tool turn;
                        # retain the existing public model-summary fallback for
                        # cases where even deterministic history rebuild is too large.
                        before = getattr(agent_ref, "_compact_count", 0)
                        if last_projection is not None:
                            agent_ref.messages = last_projection
                            paged_read_observations.extend(last_archived)
                        try:
                            agent_ref._do_compact()
                        finally:
                            if getattr(agent_ref, "_compact_count", 0) <= before:
                                agent_ref.messages = original
                        if getattr(agent_ref, "_compact_count", 0) <= before:
                            details = {"admission": _admission_details(error)}
                            if request_metrics and request_metrics[-1].get("failure"):
                                details["failure"] = request_metrics[-1]["failure"]
                            raise HarnessError("MIMO_NATIVE_COMPACTION_FAILED", details) from error
                        messages = agent_ref.messages
                        try:
                            result = admit(messages)
                        except HarnessError as final_error:
                            request_metrics.append({"status": "preflight_error", "phase": "tool_turn_after_compaction",
                                                    "error_code": final_error.code, "admission": _admission_details(final_error)})
                            raise
                        result["phase"] = "tool_turn_after_compaction"
            if adaptive_context and not is_compaction and agent_ref is not None:
                input_tokens = result.get("input_tokens")
                history_marker = (len(messages), input_tokens) if type(input_tokens) is int else None
                current_output_budget = int(agent_ref.model.config.model_kwargs.get("max_tokens", max_tokens))
                dynamic_compaction_threshold = _adaptive_compaction_input_threshold(
                    context_window, current_output_budget, compaction_buffer)
                if (history_marker is not None and input_tokens >= dynamic_compaction_threshold
                        and history_marker != auto_compaction_history
                        and auto_compactions < adaptive_context_limit):
                    original_messages = list(agent_ref.messages)
                    auto_compaction_history = history_marker
                    before = getattr(agent_ref, "_compact_count", 0)
                    local_prepared = None
                    try:
                        try:
                            local_prepared = _admit_local_compaction_projection(
                                original_messages, paged_read_observations, observation_archive,
                                admit, max_user_tokens=min(4096, max(256, context_window // 4)))
                        except HarnessError as local_error:
                            if not _local_compaction_fallback_allowed(local_error):
                                raise
                            agent_ref._do_compact()
                    except Exception as error:
                        agent_ref.messages = original_messages
                        adaptive_context_events.append({"status": "failed", "input_tokens": input_tokens,
                                                         "error_code": getattr(error, "code", type(error).__name__)})
                    else:
                        compact_result = None
                        if local_prepared is not None:
                            # Measure the final body (including retained index)
                            # once. No speculative counter/message mutation or
                            # duplicate read-only preflight of the same body.
                            measured = local_prepared[1]
                            after_input = measured["input_tokens"]
                            committed = _commit_admitted_local_compaction(
                                agent_ref, local_prepared, paged_indexes,
                                require_reduction_from=input_tokens)
                            if committed is not None:
                                compact_result, local_receipt = committed
                                compact_result["public_compaction"] = local_receipt
                            else:
                                adaptive_context_events.append({"status": "no_reduction",
                                    "input_tokens": input_tokens, "input_tokens_after": after_input})
                        elif getattr(agent_ref, "_compact_count", 0) <= before:
                            agent_ref.messages = original_messages
                            adaptive_context_events.append({"status": "no_change", "input_tokens": input_tokens})
                        else:
                            # Public model-generated summary is a different
                            # body, requiring its own native preflight.
                            try:
                                candidate_result = admit(agent_ref.messages)
                            except HarnessError as compact_error:
                                agent_ref.messages = original_messages
                                adaptive_context_events.append({"status": "rejected", "input_tokens": input_tokens,
                                                                 "error_code": compact_error.code})
                            else:
                                after_input = candidate_result.get("input_tokens")
                                if type(after_input) is not int or after_input >= input_tokens:
                                    agent_ref.messages = original_messages
                                    adaptive_context_events.append({"status": "no_reduction",
                                        "input_tokens": input_tokens, "input_tokens_after": after_input})
                                else:
                                    compact_result = candidate_result
                        if compact_result is not None:
                            auto_compactions += 1
                            messages = agent_ref.messages
                            result = compact_result
                            result["phase"] = "tool_turn_after_auto_compact"
                            adaptive_context_events.append({"status": "compacted",
                                "input_tokens_before": input_tokens,
                                "input_tokens_after": result["input_tokens"],
                                "trigger_tokens": dynamic_compaction_threshold,
                                "output_budget": current_output_budget,
                                "compactions": auto_compactions})
            token_before = _model_token_snapshot(self)
            result.setdefault("phase", "compaction" if is_compaction else "tool_turn")
            preflights.append(result)
            if compaction_pages:
                paged_read_observations.extend(compaction_pages)
                request_metrics.append({"status":"projected","phase":"compaction_observation_paging",
                    "paged_bytes":sum(row["bytes"] for row in compaction_pages),
                    "observation_count":len(compaction_pages),
                    "input_tokens":result.get("input_tokens"),
                    "correlation_id":correlation_id})
            length_recovery_attempted = False
            while True:
                request_started = time.monotonic()
                try:
                    # Non-streaming native compaction is intentionally handled by
                    # the pinned public query path, which does not expose unknown
                    # response extensions. Never attribute a prior stream's
                    # timings to this request.
                    self.last_provider_timings = None
                    self.last_stream_ttft_ms = None
                    wire_kwargs["extra_headers"] = {
                        **(self.config.model_kwargs.get("extra_headers") or {}),
                        **(wire_kwargs.get("extra_headers") or {}),
                        "X-AI-Core-Correlation-ID": correlation_id,
                    }
                    response = super().query(messages, **wire_kwargs)
                except Exception as error:
                    error_code = getattr(error, "code", type(error).__name__)
                    current_budget = int(self.config.model_kwargs.get("max_tokens", max_tokens))
                    next_budget = _next_adaptive_output_budget(current_budget, max_tokens, context_window)
                    stream_account = getattr(error, "details", None)
                    if not isinstance(stream_account, dict):
                        stream_account = None
                    if (error_code == "MIMO_STREAM_LENGTH_EXHAUSTED"
                            and _length_budget_retry_allowed(error, length_budget_recovery_count)
                            and (adaptive_effort or adaptive_steps)
                            and not length_recovery_attempted
                            and next_budget > current_budget):
                        length_recovery_attempted = True
                        length_budget_recovery_count += 1
                        previous_correlation_id = correlation_id
                        correlation_id = uuid.uuid4().hex
                        self.config.model_kwargs["max_tokens"] = next_budget
                        call_kwargs["max_tokens"] = next_budget
                        wire_kwargs["max_tokens"] = next_budget
                        try:
                            recovered_result = admit(messages)
                        except HarnessError:
                            # The new budget must be admitted by the same Gate
                            # before a retry; otherwise preserve the original
                            # length failure and its evidence.
                            correlation_id = previous_correlation_id
                        else:
                            result = recovered_result
                            result["phase"] = "tool_turn_after_length_budget"
                            adaptive_output_budget_events.append({
                                "reason": "stream_length_exhaustion",
                                "recovery_number": length_budget_recovery_count,
                                "max_recoveries": MAX_LENGTH_BUDGET_RECOVERIES,
                                "truncation_kind": (stream_account or {}).get("truncation_kind"),
                                "previous_max_tokens": current_budget,
                                "next_max_tokens": next_budget,
                                "step": getattr(agent_ref, "_steps_taken", None),
                            })
                            request_metrics.append({
                                "status": "recovered",
                                "phase": "length_budget",
                                "error_code": error_code,
                                "previous_max_tokens": current_budget,
                                "next_max_tokens": next_budget,
                                "correlation_id": correlation_id,
                                "recovered_from_correlation_id": previous_correlation_id,
                                "stream_account": stream_account,
                            })
                            continue
                    failure = _error_observation(
                        error, stage="inference",
                        endpoint=(self.config.model_kwargs.get("base_url") or self.config.base_url or base_url).rstrip("/") + "/chat/completions",
                        correlation_id=correlation_id, started=request_started)
                    request_metrics.append({
                        "status": "error",
                        "phase": result["phase"],
                        "wall_seconds": round(time.monotonic() - request_started, 6),
                        "error_code": error_code,
                        "failure": failure,
                        "stream_account": stream_account,
                        "requested_max_tokens": current_budget,
                    })
                    raise
                break
            request_metrics.append({
                "status": "ok",
                "phase": result["phase"],
                "correlation_id": correlation_id,
                "wire_token_usage": _model_token_delta(token_before, _model_token_snapshot(self)),
                "provider_timings": self.last_provider_timings,
                "ttft_ms": self.last_stream_ttft_ms,
                "wall_seconds": round(time.monotonic() - request_started, 6),
                "input_tokens": result.get("input_tokens"),
                "requested_max_tokens": result.get("requested_max_tokens"),
                "effective_max_tokens": result.get("effective_max_tokens"),
                "stream": wire_kwargs.get("stream") is True,
            })
            return response

    source = Path(os.environ.get("MIMO_SOURCE_DIR", "/source")).resolve()
    work = Path(repo).resolve()
    if work != Path("/workspace"):
        raise HarnessError("MIMO_REPOSITORY_MUST_BE_CONTAINER_WORKSPACE")
    revision = _prepare_workspace(source, work)
    post_edit_validation_command = _select_post_edit_validation_command(work, task)
    post_edit_validation_events: list[dict[str, Any]] = []
    post_edit_validation_command_holder[0] = post_edit_validation_command
    post_edit_validation_events_holder.append(post_edit_validation_events)
    candidate_dir = Path(os.environ.get("MIMO_CANDIDATE_DIR", "/candidate")).resolve()
    resume_manifest=os.environ.get("MIMO_RESUME_MANIFEST")
    resume_digest=os.environ.get("MIMO_RESUME_MANIFEST_SHA256")
    resume_binding=None
    effective_task=task
    if resume_manifest or resume_digest:
        if not resume_manifest or not resume_digest:
            raise HarnessError("MIMO_RESUME_BINDING_REQUIRED")
        prior_context,resume_binding=_restore_native_candidate(work,revision,task,resume_manifest,resume_digest)
        effective_task=task+prior_context
    resume_baseline_pending = _resume_baseline_validation_needed(
        resume_binding, post_edit_validation_command)
    preflights: list[dict[str, Any]] = []
    capability_tools = _register_capability_tools()
    if omit_skill_tools:
        capability_tools = tuple(name for name in capability_tools if name not in ("skill_search", "skill_load"))
    if __package__:
        from .mimo_public_inference import detect_tool_call_streak
        from .mimo_capabilities import CapabilityCatalog
    else:
        from mimo_public_inference import detect_tool_call_streak
        from mimo_capabilities import CapabilityCatalog
    capability_catalog = CapabilityCatalog("/workspace", public_roots=("/app/public-skills",))
    tool_names = _mimocode_runtime_tool_names(task, capability_tools)
    tool_specs = _mimocode_tool_specs(tool_names)
    system_template = _mimocode_capability_system_template(
        MimocodeAgentConfig().system_template,
        capability_tools,
        capability_catalog.summary(),
    )
    compaction_buffer = min(1024, max(256, context_window // 16))
    compaction_warning_fraction = 0.68
    adaptive_compaction_fraction = DEFAULT_ADAPTIVE_COMPACTION_FRACTION
    adaptive_compaction_threshold = _adaptive_compaction_threshold(context_window, adaptive_compaction_fraction, compaction_buffer)
    failure_guidance_events: list[dict[str, Any]] = []
    capability_profile = {
        "schema": "ai-core.mimo-capability-profile/v1",
        "public_asset": {"name": "mimoagent", "revision": MIMOAGENT_COMMIT},
        "tool_catalogue": list(tool_names),
        "tool_selection": {
            "policy": "public-agent-core-plus-on-demand-capabilities",
            "delegation_tool": "task",
            "delegation_tool_included": "task" in tool_names,
            "reason": "included only when the request explicitly asks for delegation or parallel work",
        },
        "skill_retrieval": {
            "public_asset": {"name": "MiMoCode", "revision": "044040f973cdcfbc0dc56ca89e68e1930e305ddc"},
            "selection": "exact-name-or-token-relevance",
            "load_mode": "on-demand",
            "available": capability_catalog.summary(),
        },
        "tool_output_budget": {
            "read_bash_max_output_bytes": DEFAULT_TOOL_OUTPUT_BYTES,
            "read_max_view_lines": DEFAULT_READ_MAX_VIEW_LINES,
            "bash_max_output_lines": DEFAULT_BASH_MAX_OUTPUT_LINES,
        },
        "repository_analysis": {
            "tool": "repo_map",
            "mode": "bounded-static-index",
            "semantic_lsp": "optional-existing-repo-adapter",
            "semantic_lsp_tool": "lsp_lookup",
            "public_basis": {"name": "MiMoCode LSP tool and Aider RepoMap principles", "revision": "044040f973cdcfbc0dc56ca89e68e1930e305ddc / 5dc9490bb35f9729ef2c95d00a19ccd30c26339c"},
            "follow_up": "targeted native read/grep after map selection",
        },
        "native_tool_loop": True,
        "retry_policy": {
            "public_model_retry": False,
            "client_max_retries": 0,
            "reason": "preserve one failure receipt per model request; no implicit public-loop retry",
        },
        "model_decided_compaction": {
            "enabled": True,
            "context_window": context_window,
            "buffer_tokens": compaction_buffer,
            "threshold_tokens": context_window - compaction_buffer,
            "warning_fraction": compaction_warning_fraction,
            "adapter_retry_limit": 1,
        },
        "public_wrap_up": {"enabled": True, "fraction": 0.9},
        "public_inference_support": public_inference_support,
        "adaptive_inference": {
            "enabled": adaptive_effort or adaptive_steps or adaptive_context,
            "effort_plan": effort_plan,
            "max_auto_compactions": adaptive_context_limit,
            "trigger": "public-mimocode-overflow-check+native-compaction",
            "trigger_fraction": adaptive_compaction_fraction,
            "trigger_tokens": adaptive_compaction_threshold,
            "events": adaptive_context_events,
            "failure_guidance": {
                "enabled": adaptive_steps,
                "selection": "one new distinct tool failure per run",
                "events": failure_guidance_events,
            },
            "loop_streak": {
                "enabled": adaptive_steps,
                "public_asset": {
                    "name": "MiMoCode",
                    "component": "session/prompt/loop-streak.ts",
                    "revision": "044040f973cdcfbc0dc56ca89e68e1930e305ddc",
                },
                "events": [],
            },
            "output_budget_adaptation": {
                "baseline_max_tokens": max_tokens,
                "ceiling_max_tokens": max(max_tokens, context_window // 4),
                "length_budget_recovery_policy": {
                    "enabled": True,
                    "max_recoveries": MAX_LENGTH_BUDGET_RECOVERIES,
                    "growth": "existing doubling up to context ceiling",
                    "body_truncation_included": True,
                },
                "events": adaptive_output_budget_events,
            },
        },
        "trajectory_state": True,
        "native_token_preflight": True,
        "prompt_optimization": {
            "enabled": os.environ.get("MIMO_EFFGEN_PROMPT_COMPRESSION") == "1",
            "public_asset": {"name": "effGen", "revision": EFFGEN_COMMIT},
            "component": "effgen.prompts.optimizer.PromptOptimizer",
            "target": "skill_load.content only; no system/history/code observation compression",
            "events": effgen_compression_events,
        },
        "context_window_configured": context_window,
        "container_execution": {"workspace": "/workspace", "node_host_execution": False},
        "post_edit_validation": {
            "enabled": post_edit_validation_command is not None,
            "public_basis": {
                "name": "Aider",
                "component": "base_coder.auto_test + commands.cmd_test",
                "revision": "5dc9490bb35f9729ef2c95d00a19ccd30c26339c",
            },
            "command": post_edit_validation_command,
            "policy": "one declared test after each completed native edit turn; failure is returned to the same loop",
            "events": post_edit_validation_events,
        },
    }
    stream_mode = os.environ.get("MIMO_STREAM_MODE", "1")
    if stream_mode not in ("0", "1"):
        raise HarnessError("MIMO_STREAM_MODE_INVALID")
    stream_enabled = stream_mode == "1"
    generation_record, sampler_request_fields = _build_generation_receipt(
        temperature=temperature,
        max_tokens=max_tokens,
        requested_max_tokens=requested_max_tokens,
        stream=stream_enabled,
        seed=seed,
        tool_choice=tool_choice,
        enable_thinking=enable_thinking,
    )
    model_request_kwargs: dict[str, Any] = {
        "base_url": base_url,
        "api_key": api_key,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream_enabled,
        # Native llama.cpp request controls (Stage 1 public inference-support wire).
        **llama_wire_kwargs,
        "extra_headers": {"X-AI-Core-Client": "mimo-harness"},
        **sampler_request_fields,
    }
    if seed is not None:
        model_request_kwargs["seed"] = seed
    if tool_choice is not None:
        model_request_kwargs["tool_choice"] = tool_choice
    outer_timeout = _positive_float(os.environ.get("MIMO_RUN_TIMEOUT_SECONDS"))
    termination_grace = _positive_float(os.environ.get("MIMO_RUN_KILL_AFTER_SECONDS"))
    model_timeout = _model_request_timeout(
        timeout,
        outer_timeout=outer_timeout,
        termination_grace=termination_grace,
    )
    capability_profile["termination_contract"] = {
        "outer_timeout_seconds": outer_timeout,
        "termination_grace_seconds": termination_grace,
        "model_request_timeout_seconds": model_timeout,
        "receipt_headroom_seconds": (
            None if outer_timeout is None else max(0.0, outer_timeout - model_timeout)
        ),
        "public_basis": "mimoagent OpenAI-compatible client plus existing GNU timeout/SIGTERM checkpoint",
    }
    model = BudgetedOpenAIChatModel(
        model_name=model_name,
        model_kwargs=model_request_kwargs,
        timeout=model_timeout,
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
        system_template=system_template,
        step_limit=step_limit,
        compaction_context_window=context_window,
        compaction_buffer_tokens=compaction_buffer,
        compaction_threshold_tokens=context_window - compaction_buffer,
        context_usage_warn_fraction=compaction_warning_fraction,
        wrap_up_hint=True,
        wrap_up_hint_fraction=0.9,
        wrap_up_hint_context_window=context_window,
        show_context_usage=True,
        tools=tool_specs,
        msg_path=None,
    )
    agent_ref = agent
    bash_archive = _BashObservationArchive(
        candidate_dir / "native-observations" / uuid.uuid4().hex,
        sensitive_values=(api_key,), preview_bytes=4096)
    _install_bash_observation_archive(agent, bash_archive)
    _install_read_observation_archive(agent, bash_archive, paged_read_observations, observation_archive, paged_indexes)
    original_do_compact = agent._do_compact
    def retain_archive_after_native_compact():
        before = getattr(agent, "_compact_count", 0)
        original_do_compact()
        if getattr(agent, "_compact_count", 0) > before:
            if paged_read_observations:
                agent.add_message("user", _archive_index_message(paged_read_observations, observation_archive, paged_indexes))
            native_index=bash_archive.index_message()
            if native_index:
                agent.add_message("user",native_index)
    agent._do_compact = retain_archive_after_native_compact
    adaptive_step_events: list[dict[str, Any]] = []
    candidate_checkpoints: list[dict[str, Any]] = []
    checkpoint_write_failures: list[dict[str, Any]] = []
    candidate_stability_nudged = False
    candidate_stability_events: list[dict[str, Any]] = []
    loop_streak_nudged = False
    failure_guidance_used = False
    loop_streak_events: list[dict[str, Any]] = capability_profile["adaptive_inference"]["loop_streak"]["events"]
    tool_turn_progress: list[dict[str, Any]] = []
    seen_tool_observations: set[str] = set()
    credited_turn_count = 0
    budget_observation_step: int | None = None
    completion_fence_used = False
    original_run_tool_calls = agent._run_tool_calls

    def tracked_run_tool_calls(tool_calls: list[dict[str, Any]]) -> list[Any]:
        outcomes = original_run_tool_calls(tool_calls)
        if post_edit_validation_command:
            edit_indexes = [
                index for index, call in enumerate(tool_calls)
                if ((call.get("function") or {}).get("name") in ("edit", "write")
                    and _tool_outcome_succeeded(outcomes[index]))
            ]
            if edit_indexes:
                # Run once after the complete native edit turn, matching
                # Aider's edited-file batch semantics instead of executing a
                # test after every individual file operation. The existing
                # BashTool and LocalEnvironment remain the only execution
                # boundary; this is not a second Agent Loop.
                validation = _run_post_edit_validation_action(agent, post_edit_validation_command)
                post_edit_validation_events.append(_post_edit_validation_event_from_outcome(
                    validation,
                    post_edit_validation_command,
                    step=getattr(agent, "_steps_taken", None),
                    edited_tool_calls=len(edit_indexes),
                ))
                outcomes[edit_indexes[-1]] = _with_post_edit_validation(
                    outcomes[edit_indexes[-1]], validation, post_edit_validation_command)
        tool_turn_progress.append({
            "tool_count": len(outcomes),
            "successful_tools": sum(_tool_outcome_succeeded(outcome) for outcome in outcomes),
            "failed_tools": sum(not _tool_outcome_succeeded(outcome) for outcome in outcomes),
            "new_observations": sum(_new_tool_observation(call, outcome, seen_tool_observations)
                                    for call, outcome in zip(tool_calls, outcomes)),
        })
        return outcomes

    agent._run_tool_calls = tracked_run_tool_calls
    original_after_step = agent.after_step
    def adaptive_after_step() -> None:
        nonlocal credited_turn_count, budget_observation_step, completion_fence_used, candidate_stability_nudged, loop_streak_nudged, failure_guidance_used
        original_after_step()
        current = agent._steps_taken
        checkpoint = _snapshot_candidate_checkpoint(work, candidate_dir, revision, current)
        _record_checkpoint(checkpoint, candidate_checkpoints, checkpoint_write_failures)
        if not adaptive_steps:
            return
        latest = tool_turn_progress[-1] if tool_turn_progress else None
        if (not failure_guidance_used and latest and latest["failed_tools"] > 0
                and latest["new_observations"] > 0):
            guidance = failure_recovery_guidance()
            failure_guidance_used = True
            agent.add_message("user", guidance["message"])
            failure_guidance_events.append({
                "after_step": current,
                "reason": "new_failed_tool_observation",
                "public_asset": guidance["public_asset"],
            })
        if not loop_streak_nudged and latest and (latest["failed_tools"] > 0 or latest["new_observations"] == 0):
            streak = detect_tool_call_streak(agent.messages)
            if streak is not None:
                loop_streak_nudged = True
                agent.add_message(
                    "user",
                    "The same tool-call pattern has repeated without a new useful observation. "
                    "Inspect the latest result, change the necessary action or range, and do not replay "
                    "the identical call unless the task evidence requires it.",
                )
                loop_streak_events.append({
                    "after_step": current,
                    "reason": "repeated_tool_call_without_new_observation",
                    "length": streak["length"],
                    "signature_sha256": hashlib.sha256(streak["signature"].encode()).hexdigest(),
                })
        resume_baseline_patch_sha = (
            resume_binding.get("patch_sha256") if isinstance(resume_binding, dict) else None
        )
        if _stable_candidate_nudge_needed(
            candidate_checkpoints, latest, candidate_stability_nudged, resume_baseline_patch_sha
        ):
            candidate_stability_nudged = True
            guidance = completion_verification_guidance()
            agent.add_message("user", guidance["message"])
            candidate_stability_events.append(dict(
                after_step=current, patch_sha256=candidate_checkpoints[-1]["patch_sha256"],
                reason="stable_candidate_completion_nudge",
                public_asset=guidance["public_asset"]))
        if (latest and latest["failed_tools"] > 0 and latest["new_observations"] > 0
                and budget_observation_step != current):
            current_budget = int(agent.model.config.model_kwargs.get("max_tokens", max_tokens))
            next_budget = _adaptive_failure_output_budget(current_budget, max_tokens, context_window,
                                                        latest["failed_tools"], latest["new_observations"])
            if next_budget > current_budget:
                agent.model.config.model_kwargs["max_tokens"] = next_budget
                budget_observation_step = current
                adaptive_output_budget_events.append({
                    "reason": "new_failed_tool_observation",
                    "previous_max_tokens": current_budget,
                    "next_max_tokens": next_budget,
                    "step": current,
                    "new_observations": latest["new_observations"],
                    "failed_tools": latest["failed_tools"],
                })
        if current < agent.config.step_limit:
            return
        if current >= max_step_limit:
            if _completion_fence_needed(agent, latest, completion_fence_used):
                completion_fence_used = True
                agent.config.step_limit = current + 1
                adaptive_step_events.append(dict(
                    after_step=current, previous_limit=current, new_limit=current + 1,
                    reason="completion_fence_pending_tool_turn",
                    successful_tools=latest["successful_tools"]))
            return
        if (agent.tool_call_errors and agent.tool_call_errors[-1]
                and not (latest and latest["new_observations"] > 0)):
            return
        # Spend observations only once. A genuinely new failed execution may
        # supply the evidence needed for correction; a repeated success cannot.
        pending = tool_turn_progress[credited_turn_count:]
        new_observations = sum(turn["new_observations"] for turn in pending)
        if not new_observations or not pending[-1]["new_observations"]:
            return
        credited_turn_count = len(tool_turn_progress)
        previous = agent.config.step_limit
        updated = _next_adaptive_step_limit(previous, max_step_limit)
        agent.config.step_limit = updated
        adaptive_step_events.append({
            "after_step": current,
            "previous_limit": previous,
            "new_limit": updated,
            "reason": "new_tool_observation",
            "new_observations": new_observations,
            "successful_tools": tool_turn_progress[-1]["successful_tools"],
            "failed_tools": tool_turn_progress[-1]["failed_tools"],
        })
    agent.after_step = adaptive_after_step
    started = time.monotonic()
    run_started_at = datetime.now(timezone.utc).isoformat()
    faulthandler.enable(all_threads=False)
    forced_checkpoint: dict[str, Any] | None = None
    interrupted: SupervisionInterrupt | None = None
    sigterm_received_at: str | None = None

    def _on_sigterm(signum: int, _frame: object) -> None:
        nonlocal sigterm_received_at
        sigterm_received_at = datetime.now(timezone.utc).isoformat()
        raise SupervisionInterrupt(signum)

    previous_term = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        try:
            status, message = agent.run(effective_task)
            failure = None
            if status != "Idle" and request_metrics and isinstance(request_metrics[-1].get("failure"), dict):
                failure = request_metrics[-1]["failure"]
        except SupervisionInterrupt as stop:
            interrupted = stop
            forced_checkpoint = _snapshot_candidate_checkpoint(
                work, candidate_dir, revision,
                (candidate_checkpoints[-1]["step"] + 1) if candidate_checkpoints else 1,
            )
            _record_checkpoint(forced_checkpoint, candidate_checkpoints, checkpoint_write_failures)
            status = "Interrupted"
            message = "sigterm"
            failure = None
        except Exception as error:
            status = "FAILED"
            message = getattr(error, "code", type(error).__name__)
            failure = _error_observation(
                error, stage="agent_run",
                endpoint=base_url.rstrip("/") + "/chat/completions",
                correlation_id=uuid.uuid4().hex, started=started)
            if request_metrics and isinstance(request_metrics[-1].get("failure"), dict):
                failure = request_metrics[-1]["failure"]
        run_finished_at = datetime.now(timezone.utc).isoformat()
        receipt = build_receipt(
            agent,
            status,
            message,
            task=task,
            preflight=preflights,
            generation=generation_record,
            capability_profile=capability_profile,
            request_metrics=request_metrics,
            started_at=run_started_at,
            finished_at=run_finished_at,
            failure=failure,
            sensitive_values=(api_key,),
        )
        receipt["source_revision"] = revision
        receipt["execution_identity"] = _execution_identity(source_revision=revision, model_name=model_name, base_url=base_url, context_window=context_window, capability_profile=capability_profile)
        receipt["capability_profile"]["adaptive_step_budget"] = {
            "enabled": adaptive_steps,
            "requested_initial_limit": requested_step_limit,
            "initial_limit": step_limit,
            "maximum_limit": max_step_limit,
            "extensions": adaptive_step_events,
            "completion_fence_granted": completion_fence_used,
            "candidate_stability_nudge": candidate_stability_events,
        }
        receipt["candidate"] = _collect_candidate(work, candidate_dir, revision)
        receipt["candidate"] = _recover_checkpoint_candidate(receipt["candidate"], candidate_checkpoints)
        receipt["candidate_checkpoints"] = candidate_checkpoints
        receipt["checkpoint_write_failures"] = checkpoint_write_failures
        receipt["wall_seconds"] = round(time.monotonic() - started, 3)
        receipt["paged_read_observations"] = paged_read_observations
        receipt["native_bash_observations"] = bash_archive.receipt()
        if resume_binding:
            receipt["resume_binding"]=resume_binding
        receipt_write_started_at = datetime.now(timezone.utc).isoformat()
        receipt["receipt_write_started_at"] = receipt_write_started_at
        if interrupted is not None:
            receipt["supervision"] = supervision_fields(
                reason="sigterm",
                returncode=128 + interrupted.signum,
                signum=interrupted.signum,
                started_at=run_started_at,
                finished_at=run_finished_at,
                checkpoint=forced_checkpoint,
                signal_received_at=sigterm_received_at,
                receipt_write_started_at=receipt_write_started_at,
            )
        if receipt_path:
            atomic_write_text(Path(receipt_path), json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        return receipt
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        cleanup = getattr(env, "cleanup", None)
        if callable(cleanup):
            cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the pinned local MiMo development harness")
    parser.add_argument("--task", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--base-url", default=os.environ.get("AI_CORE_BASE_URL", "http://127.0.0.1:18189/v1"))
    parser.add_argument("--api-key", default=os.environ.get("AI_CORE_API_KEY", ""))
    parser.add_argument("--adaptive-context", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--adaptive-effort", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--model", default=os.environ.get("MIMO_MODEL", DEFAULT_MODEL))
    parser.add_argument("--step-limit", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--context-window", type=int, default=None)
    parser.add_argument("--receipt", default=None)
    parser.add_argument("--adaptive-steps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-step-limit", type=int, default=None)
    parser.add_argument("--tool-choice", choices=("auto", "none", "required"), default=None)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--omit-skill-tools", action="store_true")
    args = parser.parse_args()
    try:
        receipt = run_task(
            task=args.task, repo=args.repo, base_url=args.base_url, api_key=args.api_key,
            model_name=args.model,
            step_limit=args.step_limit, max_tokens=args.max_tokens, temperature=args.temperature,
            seed=args.seed,
            context_window=args.context_window,
            adaptive_context=args.adaptive_context,
            adaptive_effort=args.adaptive_effort,
            receipt_path=args.receipt,
            adaptive_steps=args.adaptive_steps, max_step_limit=args.max_step_limit,
            tool_choice=args.tool_choice, enable_thinking=args.enable_thinking,
            omit_skill_tools=args.omit_skill_tools,
        )
    except HarnessError as error:
        print(json.dumps({"schema": "ai-core.mimo-harness-error/v1", "code": error.code, "details": error.details}, ensure_ascii=False))
        return 2
    print(json.dumps({key: value for key, value in receipt.items() if key != "messages"}, ensure_ascii=False))
    return _native_run_exit_code(receipt.get("status"))


if __name__ == "__main__":
    raise SystemExit(main())
