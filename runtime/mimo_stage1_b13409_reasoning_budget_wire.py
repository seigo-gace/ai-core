"""b13409 (e2dd959de) reasoning budget source facts and per-request wire helpers."""
from __future__ import annotations

from typing import Any

try:
    from runtime.mimo_stage1_measurement_http import build_measurement_http_request_body
except ModuleNotFoundError:
    from mimo_stage1_measurement_http import build_measurement_http_request_body  # type: ignore[no-redef]

B13409_COMMIT = "e2dd959de"
B13409_BUILD = "13409"
B13409_FINGERPRINT_PREFIX = "b13409-e2dd959de"
B13409_IMAGE_DIGEST = "sha256:bb30a85b3f1963cb1b731c0dc989a6762a5e9cfbb19005796aa0ee9cd8e01ba1"

B13409_REASONING_BUDGET_SOURCE_CITATIONS: dict[str, Any] = {
    "commit": B13409_COMMIT,
    "paths": {
        "server_common": "tools/server/server-common.cpp",
        "server_schema": "tools/server/server-schema.cpp",
        "common_h": "common/common.h",
        "arg_cpp": "common/arg.cpp",
    },
    "request_fields": {
        "canonical": "reasoning_budget_tokens",
        "alias": "thinking_budget_tokens",
        "rejected_legacy_name": "reasoning_budget",
        "optional_related": [
            "reasoning_budget_message",
            "reasoning_control",
            "reasoning_budget_start_tag",
            "reasoning_budget_end_tags",
        ],
    },
    "precedence": (
        "reasoning_budget_tokens from body, else thinking_budget_tokens alias; "
        "if still -1, fallback to server CLI --reasoning-budget (opt.reasoning_budget); "
        "forward to sampling only when thinking_end_tags are nonempty "
        "(server-common.cpp e2dd959de L1737-L1751)"
    ),
    "source_line_refs": {
        "server_common_budget_parse": "e2dd959de tools/server/server-common.cpp:1739-1751",
        "server_schema_fields": "e2dd959de tools/server/server-schema.cpp:355+",
        "common_h_sampling": "e2dd959de common/common.h:302-306",
        "arg_cpp_cli": "e2dd959de common/arg.cpp:3847",
    },
    "cli_flag": "--reasoning-budget N maps to params.sampling.reasoning_budget_tokens",
    "t17e1_mechanism_narrowing": (
        "Prior T17e1 probe used wrong JSON field reasoning_budget; "
        "not proof that reasoning_budget_tokens is ignored"
    ),
    "pr_23116": "merged 2026-07-12; per-request path present in b13409 source",
}

CLI_OMISSION_POLICY_PER_REQUEST_CHECK = (
    "For Lead-authorized 1-item per-request budget observation, disposable llama-server "
    "must NOT pass CLI --reasoning-budget so request-level reasoning_budget_tokens can be "
    "isolated. claimed_applied remains false until that live check completes."
)

# Saved T17e1 mechanism verbatim Q (reuse text only; wrong-field dir is remeasure-banned).
T17E1_SAVED_VERBATIM_Q = (
    "The average wages of a worker during a fortnight comprising of 15 consecutive working days "
    "was $90 per day. During the first 7 days, his average wage was $87 per day and the average wage "
    "during the last 7 days was $92 per day. What was his wage on the 8th day? "
    "Answer Choices: (A) $83 (B) $92 (C) $90 (D) $97 (E) $104"
)

PER_REQUEST_BUDGET_TOKEN_PROBE_VALUES: tuple[int, ...] = (1024, 128)

UNKNOWN_PROBLEM_128_320_VALIDITY_PLAN: dict[str, Any] = {
    "schema": "ai-core.mimo-unknown-problem-128-320-validity-plan/v1",
    "status": "not_run",
    "label": "CONNECTED_NOT_MEASURED",
    "note": "128/320/512 is pre-fixed allocation, not in-inference dynamic adjustment",
    "accuracy_risk": "128_and_320_until_unknown_problem_corpus_proof",
    "later_lead_authorized_steps": [
        "1-item live per-request reasoning_budget_tokens check (no CLI --reasoning-budget)",
        "compare reasoning_content length / completion shape vs saved S1-2 for same verbatim Q",
        "do not use usage.reasoning_tokens (absent on b13409 responses); do not invent counts",
        "unknown-problem holdout subset only after canonical field wire is verified",
    ],
    "remeasure_banned": [
        "stage1_reasoning_budget_mechanism_T17e1 (wrong field name)",
        "172628Z",
        "172726Z",
        "S1-2",
        "fixed_budget_32",
    ],
}


def build_per_request_reasoning_budget_check_http_body(
    *,
    verbatim_question: str,
    reasoning_budget_tokens: int,
    enable_thinking: bool = True,
) -> dict[str, Any]:
    """HTTP body for future 1-item check; canonical reasoning_budget_tokens only."""
    if type(reasoning_budget_tokens) is not int:
        raise ValueError("reasoning_budget_tokens must be int")
    body = build_measurement_http_request_body(
        verbatim_question=verbatim_question,
        enable_thinking=enable_thinking,
    )
    if "reasoning_budget" in body:
        raise RuntimeError("legacy reasoning_budget must not be present")
    body["reasoning_budget_tokens"] = reasoning_budget_tokens
    return body


def strip_cli_reasoning_budget_from_server_argv(argv: list[str]) -> list[str]:
    """Remove --reasoning-budget and its value from llama-server argv."""
    out: list[str] = []
    skip = False
    for token in argv:
        if skip:
            skip = False
            continue
        if token == "--reasoning-budget":
            skip = True
            continue
        out.append(token)
    return out


def assemble_disposable_server_argv_per_request_budget_check(
    *,
    llama_server_argv: list[str],
) -> dict[str, Any]:
    """Disposable server argv with CLI --reasoning-budget omitted for per-request observation."""
    stripped = strip_cli_reasoning_budget_from_server_argv(llama_server_argv)
    if "--reasoning-budget" in stripped:
        raise ValueError("failed to strip --reasoning-budget")
    return {
        "schema": "ai-core.mimo-disposable-argv-per-request-budget-check/v1",
        "argv": stripped,
        "cli_reasoning_budget_omitted": True,
        "policy": CLI_OMISSION_POLICY_PER_REQUEST_CHECK,
        "claimed_applied": False,
        "recorded_only": True,
    }


def per_request_budget_wire_receipt(*, reasoning_budget_tokens: int) -> dict[str, Any]:
    return {
        "schema": "ai-core.mimo-per-request-reasoning-budget-wire/v1",
        "field_sent": "reasoning_budget_tokens",
        "field_value": reasoning_budget_tokens,
        "legacy_field_reasoning_budget": "not_sent",
        "claimed_applied": False,
        "application_status": "awaiting_lead_authorized_1_item_live_check",
        "source_basis": B13409_REASONING_BUDGET_SOURCE_CITATIONS,
    }