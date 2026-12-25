"""Pure adapters for bounded public MiMo Code inference heuristics."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

try:
    from runtime.mimo_given_input_difficulty import (
        build_disposable_llama_server_argv_from_plan,
        extract_given_input_difficulty_features,
        plan_given_input_thinking_budget,
    )
except ModuleNotFoundError:
    from mimo_given_input_difficulty import (  # type: ignore[no-redef]
        build_disposable_llama_server_argv_from_plan,
        extract_given_input_difficulty_features,
        plan_given_input_thinking_budget,
    )


MIMOCODE_REVISION = "044040f973cdcfbc0dc56ca89e68e1930e305ddc"
SUPERPOWERS_REVISION = "522986dabe61efd8bee711a6ffe30df679cf6195"
LOOP_STREAK_TRIGGER_COUNT = 3
EFFORT_LEVELS = ("low", "medium", "high")

# b13409 tools/server/README.md: documented per-request chat/completions options.
_REASONING_FORMAT_VALUES = ("none", "deepseek", "deepseek-legacy", "auto")
_REASONING_BUDGET_PER_REQUEST_UNVERIFIED = (
    "b13409 canonical field is reasoning_budget_tokens (alias thinking_budget_tokens); "
    "legacy reasoning_budget is wrong; application unverified until Lead 1-item live check"
)
# Canonical per-request wire uses reasoning_budget_tokens when enabled (not reasoning_budget).
_REASONING_BUDGET_PER_REQUEST_ENABLED = False
_REASONING_BUDGET_TOKENS_PER_REQUEST_ENABLED = False
_SHORT_PROBE_HTTP_NOT_REJECTED = True
_SHORT_PROBE_EVIDENCE = (
    "/tmp/ai-core-mimo-harness/evidence/stage1_per_request_probe_20261219T000000Z"
)
_REASONING_BUDGET_MECHANISM_EVIDENCE = (
    "/tmp/ai-core-mimo-harness/evidence/stage1_reasoning_budget_mechanism_T17e1_20261219T010200Z"
)
_REASONING_BUDGET_APPLICATION_STATUS = "request_field_reachability_verified_application_unverified"
_ENV_REASONING_FORMAT = "MIMO_REASONING_FORMAT"
_ENV_REASONING_EFFORT = "MIMO_REASONING_EFFORT"
_ENV_REASONING_BUDGET = "MIMO_REASONING_BUDGET"
_ENV_REASONING_BUDGET_TOKENS = "MIMO_REASONING_BUDGET_TOKENS"
_ENV_PER_REQUEST_BUDGET_TOKENS_WIRE = "MIMO_PER_REQUEST_REASONING_BUDGET_TOKENS_WIRE"
_ENV_SERVER_REASONING_BUDGET = "MIMO_SERVER_REASONING_BUDGET"
_ENV_SERVER_CACHE_REUSE = "MIMO_SERVER_CACHE_REUSE"
_ENV_SERVER_JINJA = "MIMO_SERVER_JINJA"
_ENV_SERVER_REASONING = "MIMO_SERVER_REASONING"
_ENV_PROMPT_CACHE = "MIMO_PROMPT_CACHE"

# Verified via `docker run ... ghcr.io/ggml-org/llama.cpp:server-b13409 --help` (inspect only; no model load).
_B13409_LLAMA_SERVER_HELP_FLAGS = {
    "cache_reuse": "--cache-reuse N",
    "jinja": "--jinja, --no-jinja",
    "reasoning": "--reasoning on|off|auto",
    "reasoning_format": "--reasoning-format FORMAT",
    "reasoning_effort": "--reasoning-effort LEVEL",
    "reasoning_budget": "--reasoning-budget N",
    "reasoning_budget_message": "--reasoning-budget-message MESSAGE",
    "reasoning_preserve": "--reasoning-preserve, --no-reasoning-preserve",
    "chat_template": "--chat-template JINJA_TEMPLATE",
    "chat_template_file": "--chat-template-file JINJA_TEMPLATE_FILE",
    "chat_template_kwargs": "--chat-template-kwargs STRING",
    "temperature": "--temp, --temperature N",
    "seed": "--seed SEED",
}

STAGE1_LOCKED_SAMPLING = {"temperature": 0.4, "seed": 1}


def _optional_reasoning_format(env: Mapping[str, str]) -> str | None:
    raw = env.get(_ENV_REASONING_FORMAT)
    if not isinstance(raw, str) or not raw.strip():
        return None
    normalized = raw.strip().lower()
    if normalized not in _REASONING_FORMAT_VALUES:
        raise ValueError("invalid per-request reasoning_format")
    return normalized


def _optional_reasoning_effort(env: Mapping[str, str]) -> str | None:
    raw = env.get(_ENV_REASONING_EFFORT)
    if not isinstance(raw, str) or not raw.strip():
        return None
    value = raw.strip()
    if len(value) > 64 or any(char in value for char in ("\n", "\r", "\0")):
        raise ValueError("invalid per-request reasoning_effort")
    return value


def _optional_reasoning_budget_request(env: Mapping[str, str]) -> int | None:
    """Legacy per-request field (never wire reasoning_budget; kept for receipt notes)."""
    return None


def _optional_reasoning_budget_tokens_request(env: Mapping[str, str]) -> int | None:
    """Canonical b13409 per-request budget field (claimed_applied false until 1-item live check)."""
    if not _REASONING_BUDGET_TOKENS_PER_REQUEST_ENABLED:
        wire_flag = env.get(_ENV_PER_REQUEST_BUDGET_TOKENS_WIRE, "")
        if not (isinstance(wire_flag, str) and wire_flag.strip().lower() in {"1", "true", "yes"}):
            return None
    raw = env.get(_ENV_REASONING_BUDGET_TOKENS)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return int(raw.strip(), 10)
    except ValueError as error:
        raise ValueError("invalid per-request reasoning_budget_tokens") from error


def _parse_server_cli_non_negative_int(env: Mapping[str, str], key: str) -> int | None:
    raw = env.get(key)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        value = int(raw.strip(), 10)
    except ValueError as error:
        raise ValueError(f"invalid {key}") from error
    if value < 0:
        raise ValueError(f"invalid {key}")
    return value


def _parse_server_jinja_intent(env: Mapping[str, str]) -> str | None:
    raw = env.get(_ENV_SERVER_JINJA)
    if not isinstance(raw, str) or not raw.strip():
        return None
    normalized = raw.strip().lower()
    if normalized not in {"on", "off", "jinja", "no-jinja"}:
        raise ValueError("invalid server jinja intent")
    if normalized in {"on", "jinja"}:
        return "jinja"
    return "no-jinja"


def _parse_server_reasoning_mode(env: Mapping[str, str]) -> str | None:
    raw = env.get(_ENV_SERVER_REASONING)
    if not isinstance(raw, str) or not raw.strip():
        return None
    normalized = raw.strip().lower()
    if normalized not in {"on", "off", "auto"}:
        raise ValueError("invalid server reasoning mode")
    return normalized


def _prompt_cache_enabled(env: Mapping[str, str]) -> bool:
    """Return the explicit prompt-cache choice, preserving the existing default."""
    raw = env.get(_ENV_PROMPT_CACHE)
    if not isinstance(raw, str) or not raw.strip():
        return True
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError("invalid MIMO_PROMPT_CACHE")


def _parse_server_cli_budget_intent(env: Mapping[str, str]) -> int | None:
    raw = env.get(_ENV_SERVER_REASONING_BUDGET)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return int(raw.strip(), 10)
    except ValueError as error:
        raise ValueError("invalid server reasoning-budget CLI intent") from error


def build_template_sampling_cache_receipt(
    *,
    enable_thinking: bool,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Receipt for template, sampling lock, cache, and documented b13409 server CLI intents."""
    if type(enable_thinking) is not bool:
        raise ValueError("enable_thinking must be a boolean")
    source = os.environ if env is None else env
    cache_reuse = _parse_server_cli_non_negative_int(source, _ENV_SERVER_CACHE_REUSE)
    jinja_intent = _parse_server_jinja_intent(source)
    reasoning_mode = _parse_server_reasoning_mode(source)

    per_request_template = {
        "cache_prompt": _prompt_cache_enabled(source),
        "chat_template_kwargs.enable_thinking": enable_thinking,
        "timings_per_token": True,
    }
    server_cli_intent: dict[str, Any] = {}
    if cache_reuse is not None:
        server_cli_intent["cache_reuse"] = {
            "flag": _B13409_LLAMA_SERVER_HELP_FLAGS["cache_reuse"],
            "argv": ["--cache-reuse", str(cache_reuse)],
            "value": cache_reuse,
        }
    if jinja_intent is not None:
        server_cli_intent["jinja"] = {
            "flag": _B13409_LLAMA_SERVER_HELP_FLAGS["jinja"],
            "argv": [f"--{jinja_intent}"],
            "value": jinja_intent,
        }
    if reasoning_mode is not None:
        server_cli_intent["reasoning"] = {
            "flag": _B13409_LLAMA_SERVER_HELP_FLAGS["reasoning"],
            "argv": ["--reasoning", reasoning_mode],
            "value": reasoning_mode,
        }

    return {
        "schema": "ai-core.mimo-template-sampling-cache-receipt/v1",
        "image_tag": "ghcr.io/ggml-org/llama.cpp:server-b13409",
        "help_verified_flags": dict(_B13409_LLAMA_SERVER_HELP_FLAGS),
        "per_request_template_sampling": per_request_template,
        "stage1_locked_sampling": dict(STAGE1_LOCKED_SAMPLING),
        "stage1_locked_sampling_note": (
            "Stage 1 candidate sampling remains temperature=0.4 and seed=1 unless "
            "Lead authorizes a measurement change."
        ),
        "server_cli_intent": server_cli_intent,
        "defaults_when_unset": {
            "cache_reuse": "server default (not overridden by harness env)",
            "jinja": "server default enabled per --help",
            "reasoning": "server default auto per --help",
        },
    }


def reasoning_field_receipt(
    *,
    enable_thinking: bool,
    sent_optional: Mapping[str, Any],
    not_sent: Mapping[str, str],
    cli_budget_intent: int | None = None,
) -> str:
    """Human-readable send/not-send record for harness receipts."""
    sent_parts = [
        f"chat_template_kwargs.enable_thinking={enable_thinking}",
        "cache_prompt",
        "timings_per_token",
    ]
    sent_parts.extend(f"{key}={sent_optional[key]!r}" for key in sorted(sent_optional))
    parts = [f"sent: {', '.join(sent_parts)}"]
    if not_sent:
        declined = ", ".join(f"{key} ({reason})" for key, reason in sorted(not_sent.items()))
        parts.append(f"not_sent: {declined}")
    if cli_budget_intent is not None:
        parts.append(f"server_cli_budget_intent_recorded_only: {cli_budget_intent!r}")
    return "; ".join(parts)


def build_stage1_inference_support_wire(
    *,
    enable_thinking: bool,
    env: Mapping[str, str] | None = None,
    given_input_question_text: str | None = None,
    completion_max_tokens: int | None = None,
    wire_planned_budget: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build llama.cpp request kwargs and a truthful public-inference support receipt."""
    if type(enable_thinking) is not bool:
        raise ValueError("enable_thinking must be a boolean")
    source = os.environ if env is None else env
    reasoning_format = _optional_reasoning_format(source)
    reasoning_effort = _optional_reasoning_effort(source)
    prompt_cache = _prompt_cache_enabled(source)
    _optional_reasoning_budget_request(source)  # legacy field never wired
    reasoning_budget_tokens = _optional_reasoning_budget_tokens_request(source)
    cli_budget_intent = _parse_server_cli_budget_intent(source)
    thinking_budget_plan: dict[str, Any] | None = None
    if given_input_question_text is not None:
        if completion_max_tokens is None:
            raise ValueError("completion_max_tokens required when given_input_question_text is set")
        thinking_budget_plan = plan_given_input_thinking_budget(
            question_text=given_input_question_text,
            completion_max_tokens=completion_max_tokens,
            server_cli_budget_override=cli_budget_intent,
            wire_enabled=wire_planned_budget,
        )
        if cli_budget_intent is None:
            cli_budget_intent = thinking_budget_plan["server_cli_reasoning_budget_intent"]
        if wire_planned_budget and reasoning_budget_tokens is None:
            planned = thinking_budget_plan["server_cli_reasoning_budget_intent"]
            if type(planned) is not int or planned <= 0:
                raise ValueError("planned reasoning budget must be a positive integer")
            reasoning_budget_tokens = planned

    request_fields: dict[str, Any] = {
        "cache_prompt": prompt_cache,
        "timings_per_token": True,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    sent_optional: dict[str, Any] = {}
    if reasoning_format is not None:
        request_fields["reasoning_format"] = reasoning_format
        sent_optional["reasoning_format"] = reasoning_format
    if reasoning_effort is not None:
        request_fields["reasoning_effort"] = reasoning_effort
        sent_optional["reasoning_effort"] = reasoning_effort
    if reasoning_budget_tokens is not None:
        request_fields["reasoning_budget_tokens"] = reasoning_budget_tokens
        sent_optional["reasoning_budget_tokens"] = reasoning_budget_tokens

    not_sent: dict[str, str] = {}
    documented_not_used: dict[str, str] = {}
    if reasoning_format is None:
        documented_not_used["reasoning_format"] = "omitted (default unchanged unless MIMO_REASONING_FORMAT set)"
    if reasoning_effort is None:
        documented_not_used["reasoning_effort"] = "omitted (default unchanged unless MIMO_REASONING_EFFORT set)"
    not_sent["reasoning_budget"] = (
        "legacy wrong JSON name; T17e1 mechanism used this field — not proof tokens are ignored"
    )
    if reasoning_budget_tokens is None:
        tokens_note = _REASONING_BUDGET_PER_REQUEST_UNVERIFIED
        if source.get(_ENV_REASONING_BUDGET_TOKENS) and not source.get(
            _ENV_PER_REQUEST_BUDGET_TOKENS_WIRE, ""
        ).strip().lower() in {"1", "true", "yes"}:
            tokens_note = (
                "MIMO_REASONING_BUDGET_TOKENS set but wire disabled; "
                "set MIMO_PER_REQUEST_REASONING_BUDGET_TOKENS_WIRE=1 for canonical field transmission"
            )
        not_sent["reasoning_budget_tokens"] = tokens_note

    request_fields_sent: dict[str, Any] = {
        "cache_prompt": prompt_cache,
        "timings_per_token": True,
        "chat_template_kwargs.enable_thinking": enable_thinking,
        **sent_optional,
    }

    receipt = {
        "schema": "ai-core.mimo-public-inference-support/v1",
        "public_basis": {
            "llama_server_readme": "ggml-org/llama.cpp b13409 tools/server/README.md",
            "documented_per_request": [
                "chat_template_kwargs.enable_thinking",
                "reasoning_effort",
                "reasoning_format",
            ],
            "reasoning_budget": {
                "per_request_wire_enabled": _REASONING_BUDGET_PER_REQUEST_ENABLED,
                "canonical_per_request_field": "reasoning_budget_tokens",
                "alias_field": "thinking_budget_tokens",
                "rejected_legacy_field": "reasoning_budget",
                "per_request_tokens_wire_enabled": _REASONING_BUDGET_TOKENS_PER_REQUEST_ENABLED,
                "per_request_tokens_wire_env": _ENV_PER_REQUEST_BUDGET_TOKENS_WIRE,
                "claimed_applied": False,
                "short_probe_http_not_rejected": _SHORT_PROBE_HTTP_NOT_REJECTED,
                # The saved HTTP probe sent the rejected legacy name, not
                # the canonical field. Source reachability is a separate fact.
                "short_probe_semantics": "http_not_rejected for legacy field; not proof of enforcement or extraction",
                "short_probe_request_field": "reasoning_budget",
                "short_probe_canonical_field_tested": False,
                "short_probe_evidence": _SHORT_PROBE_EVIDENCE,
                "source_reachability": {
                    "commit": "e2dd959de",
                    "path": "tools/server/server-common.cpp",
                    "lines": "1737-1751",
                    "conditional_on": "thinking_end_tags_nonempty",
                },
                "application_status": _REASONING_BUDGET_APPLICATION_STATUS,
                "mechanism_evidence": _REASONING_BUDGET_MECHANISM_EVIDENCE,
                "t17e1_mechanism_narrowing": "wrong field reasoning_budget; not proof tokens ignored",
            },
        },
        "request_fields_sent": request_fields_sent,
        "request_fields_not_sent": {**not_sent, **documented_not_used},
        "server_cli_controls": dict(_B13409_LLAMA_SERVER_HELP_FLAGS),
        "template_sampling_cache": build_template_sampling_cache_receipt(
            enable_thinking=enable_thinking,
            env=source,
        ),
        "server_cli_budget_intent": cli_budget_intent,
        "thinking_budget_plan": thinking_budget_plan,
        "dynamic_budget_wire": {
            "enabled": wire_planned_budget and reasoning_budget_tokens is not None,
            "requested_tokens": reasoning_budget_tokens if wire_planned_budget else None,
            "claimed_applied": False,
            "status": (
                "request_field_sent_unverified"
                if wire_planned_budget and reasoning_budget_tokens is not None
                else "not_sent"
            ),
        },
        "reasoning_field": reasoning_field_receipt(
            enable_thinking=enable_thinking,
            sent_optional=sent_optional,
            not_sent=not_sent,
            cli_budget_intent=cli_budget_intent,
        ),
        "wire_controls": list(request_fields.keys()),
    }
    return request_fields, receipt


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
        "reasoning_field": (
            "reasoning_effort not_sent; thinking enablement is owned by harness "
            "chat_template_kwargs.enable_thinking (see public_inference_support receipt)"
        ),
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
