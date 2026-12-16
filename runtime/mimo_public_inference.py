"""Pure adapters for bounded public MiMo Code inference heuristics."""
from __future__ import annotations

import json
from typing import Any


MIMOCODE_REVISION = "044040f973cdcfbc0dc56ca89e68e1930e305ddc"
SUPERPOWERS_REVISION = "522986dabe61efd8bee711a6ffe30df679cf6195"
LOOP_STREAK_TRIGGER_COUNT = 3
EFFORT_LEVELS = ("low", "medium", "high")


def _stable(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def select_effort_profile(
    task: str,
    step_limit: int,
    max_step_limit: int,
    max_tokens: int,
    context_window: int,
) -> dict[str, Any]:
    """Adapt MiMo Code's effort-level idea to the local llama.cpp contract.

    MiMo Code's provider adapter emits provider-specific reasoning fields. The
    local AI Core Gate does not advertise one for llama.cpp, so this adapter
    deliberately maps effort only to controls that are actually owned by the
    pinned native loop: its initial step budget and ``max_tokens``. It never
    sends an invented ``reasoning_effort`` field or silently changes the task.
    """
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    if type(step_limit) is not int or step_limit < 1:
        raise ValueError("invalid initial step limit")
    if type(max_step_limit) is not int or max_step_limit < step_limit:
        raise ValueError("invalid maximum step limit")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("invalid output budget")
    if type(context_window) is not int or context_window < max_tokens:
        raise ValueError("invalid context window")

    normalized = task.casefold()
    signals = {
        "long_request": len(task) >= 2400,
        "repository_scope": any(word in normalized for word in
                                 ("repository", "repo", "codebase", "source tree")),
        "implementation_scope": any(word in normalized for word in
                                     ("implement", "create", "add", "modify", "fix", "change")),
        "debug_scope": any(word in normalized for word in
                           ("debug", "failure", "bug", "root cause", "regression")),
        "verification_scope": any(word in normalized for word in
                                  ("test", "verify", "holdout", "regression", "reproduce")),
        "dependency_scope": any(word in normalized for word in
                                 ("dependency", "impact", "multi-file", "multiple files")),
    }
    score = sum(signals.values())
    tier = 0 if score <= 1 else 1 if score <= 3 else 2
    level = EFFORT_LEVELS[tier]
    step_increment = min(4, tier * 2)
    token_multiplier = (1.0, 1.25, 1.5)[tier]
    initial_steps = min(max_step_limit, step_limit + step_increment)
    initial_tokens = max_tokens
    if tier:
        initial_tokens = min(context_window // 4, max(max_tokens, int(max_tokens * token_multiplier)))
    return {
        "policy": "public-mimocode-effort-level-adapter",
        "public_asset": {
            "name": "MiMoCode",
            "component": "provider/transform.ts:effortOptions",
            "revision": MIMOCODE_REVISION,
        },
        "level": level,
        "tier": tier,
        "score": score,
        "signals": signals,
        "requested_step_limit": step_limit,
        "initial_step_limit": initial_steps,
        "maximum_step_limit": max_step_limit,
        "requested_max_tokens": max_tokens,
        "initial_max_tokens": initial_tokens,
        "context_window": context_window,
        "wire_controls": ["native_loop_step_limit", "max_tokens"],
        "reasoning_field": "not_sent; unsupported by the local llama.cpp/Gate contract",
        "basis": "task-shape-only; later changes require native tool progress or a complete length-ended tool call",
    }


def failure_recovery_guidance() -> dict[str, Any]:
    """Return one bounded, public-Skill-backed correction cue for a new failure."""
    return {
        "public_asset": {
            "name": "Superpowers",
            "skill": "systematic-debugging",
            "revision": SUPERPOWERS_REVISION,
        },
        "message": (
            "A new tool execution failure is evidence, not completion. Diagnose the failure from its "
            "actual output, then choose the smallest alternate inspection, edit, or test action and "
            "re-run only the relevant validation. Do not replay the same call without changed inputs. "
            "If the root cause is unclear, use skill_search for systematic-debugging and load only that "
            "approved Skill on demand. Preserve UNKNOWN when a prerequisite cannot be verified."
        ),
    }


def completion_verification_guidance() -> dict[str, Any]:
    """Return a bounded public-Skill cue before treating a stable candidate as done."""
    return {
        "public_asset": {
            "name": "Superpowers",
            "skill": "verification-before-completion",
            "revision": SUPERPOWERS_REVISION,
        },
        "message": (
            "A stable candidate is not proof of completion. Use the existing verification-before-completion "
            "Skill on demand if needed, then check the requested behavior with the relevant test or holdout. "
            "If verification is incomplete or unavailable, preserve UNKNOWN; otherwise summarize the verified "
            "result without regenerating the candidate."
        ),
    }


def tool_call_signature(messages: list[dict[str, Any]]) -> str:
    """Return the latest assistant tool-call signature, or an empty string."""
    for message in reversed(messages):
        if message.get("role") != "assistant" or not isinstance(message.get("tool_calls"), list):
            continue
        calls = []
        for call in message["tool_calls"]:
            if not isinstance(call, dict):
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            name = function.get("name", call.get("name", ""))
            arguments = function.get("arguments", call.get("arguments", {}))
            if not isinstance(name, str) or not name:
                continue
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (TypeError, ValueError):
                    pass
            calls.append({"name": name, "arguments": arguments})
        if calls:
            return _stable(calls)
    return ""


def detect_tool_call_streak(
    messages: list[dict[str, Any]],
    trigger_count: int = LOOP_STREAK_TRIGGER_COUNT,
) -> dict[str, Any] | None:
    """Detect a consecutive repeated tool-call pattern in the trajectory."""
    if type(trigger_count) is not int or trigger_count < 2:
        raise ValueError("trigger_count must be an integer >= 2")
    signatures: list[str] = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        signature = tool_call_signature([message])
        if signature:
            signatures.append(signature)
    if len(signatures) < trigger_count:
        return None
    tail = signatures[-trigger_count:]
    if len(set(tail)) != 1:
        return None
    return {
        "asset": {"name": "MiMoCode", "component": "session/prompt/loop-streak.ts", "revision": MIMOCODE_REVISION},
        "signature": tail[-1],
        "length": len(tail),
        "trigger_count": trigger_count,
    }
