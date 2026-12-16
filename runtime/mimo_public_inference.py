"""Pure adapters for bounded public MiMo Code inference heuristics."""
from __future__ import annotations

import json
from typing import Any


MIMOCODE_REVISION = "044040f973cdcfbc0dc56ca89e68e1930e305ddc"
LOOP_STREAK_TRIGGER_COUNT = 3


def _stable(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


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
