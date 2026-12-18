"""Stage 1 given-input disposable inference wire (not production harness / Gate)."""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal

try:
    from runtime.mimo_given_input_difficulty import plan_given_input_thinking_budget
    from runtime.mimo_public_inference import (
        build_stage1_inference_support_wire,
        build_template_sampling_cache_receipt,
    )
except ModuleNotFoundError:
    from mimo_given_input_difficulty import plan_given_input_thinking_budget  # type: ignore[no-redef]
    from mimo_public_inference import (  # type: ignore[no-redef]
        build_stage1_inference_support_wire,
        build_template_sampling_cache_receipt,
    )

_SCHEMA = "ai-core.mimo-stage1-given-input-disposable-wire/v1"
MixedSetServerMode = Literal["single_server_max_budget", "per_item_server_restart"]
DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS = 1024

# Verified b13409 argv from stage1 evidence (docker_inspect + run_conditions); not launched here.
STAGE1_LOCKED_DISPOSABLE_BASELINE: dict[str, Any] = {
    "image": "ghcr.io/ggml-org/llama.cpp:server-b13409",
    "image_digest": "sha256:bb30a85b3f1963cb1b731c0dc989a6762a5e9cfbb19005796aa0ee9cd8e01ba1",
    "model_basename": "MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf",
    "default_model_path": "/models/MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf",
    "docker_cpuset_note": "0-7",
    "docker_cpuset_is_not_llama_server_argv": True,
    "threads": 6,
    "threads_batch": 6,
    "ctx_size": 16384,
    "cache_ram_mib": 2048,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
    "parallel_slots": 1,
    "flash_attn": "on",
    "ubatch_size": 512,
    "continuation_max_tokens": DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
    "planning_max_tokens_default": DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
    "temperature": 0.4,
    "seed": 1,
    "http_sampling_source_of_truth": True,
    "server_temp_seed_vs_165737Z_docker_args": (
        "additive_help_verified_defaults; 165737Z docker Args omitted --temp/--seed; "
        "locked sampling applied on HTTP requests"
    ),
    "help_verified_server_flags": [
        "-c / --ctx-size",
        "-t / --threads",
        "-tb / --threads-batch",
        "--cache-ram",
        "-ctk / --cache-type-k",
        "-ctv / --cache-type-v",
        "-np / --parallel",
        "-fa / --flash-attn",
        "-ub / --ubatch-size",
        "--temp / --temperature",
        "--seed",
        "--reasoning-budget",
    ],
    "per_request_completion_fields": [
        "max_tokens",
        "temperature",
        "seed",
        "cache_prompt",
        "chat_template_kwargs.enable_thinking",
        "timings_per_token",
    ],
}


def assemble_stage1_disposable_llama_server_argv(
    *,
    reasoning_budget_intent: int,
    model_path: str | None = None,
    port: int | None = None,
    enable_thinking: bool = True,
    completion_max_tokens: int | None = None,
    template_sampling_cache_receipt: dict[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    omit_cli_reasoning_budget: bool = False,
) -> dict[str, Any]:
    """Stage 1 locked disposable llama-server argv + per-request completion record (no launch)."""
    if type(reasoning_budget_intent) is not int:
        raise ValueError("reasoning_budget_intent must be int")
    model = model_path or STAGE1_LOCKED_DISPOSABLE_BASELINE["default_model_path"]
    max_tokens = (
        STAGE1_LOCKED_DISPOSABLE_BASELINE["continuation_max_tokens"]
        if completion_max_tokens is None
        else completion_max_tokens
    )
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("invalid completion_max_tokens")

    argv: list[str] = [
        "/app/llama-server",
        "-m",
        model,
        "-c",
        str(STAGE1_LOCKED_DISPOSABLE_BASELINE["ctx_size"]),
        "-t",
        str(STAGE1_LOCKED_DISPOSABLE_BASELINE["threads"]),
        "-tb",
        str(STAGE1_LOCKED_DISPOSABLE_BASELINE["threads_batch"]),
        "--cache-ram",
        str(STAGE1_LOCKED_DISPOSABLE_BASELINE["cache_ram_mib"]),
        "-ctk",
        STAGE1_LOCKED_DISPOSABLE_BASELINE["cache_type_k"],
        "-ctv",
        STAGE1_LOCKED_DISPOSABLE_BASELINE["cache_type_v"],
        "-np",
        str(STAGE1_LOCKED_DISPOSABLE_BASELINE["parallel_slots"]),
        "-fa",
        STAGE1_LOCKED_DISPOSABLE_BASELINE["flash_attn"],
        "-ub",
        str(STAGE1_LOCKED_DISPOSABLE_BASELINE["ubatch_size"]),
        "--temp",
        str(STAGE1_LOCKED_DISPOSABLE_BASELINE["temperature"]),
        "--seed",
        str(STAGE1_LOCKED_DISPOSABLE_BASELINE["seed"]),
    ]
    if not omit_cli_reasoning_budget:
        argv.extend(["--reasoning-budget", str(reasoning_budget_intent)])
    if port is not None:
        if type(port) is not int or port < 1:
            raise ValueError("invalid port")
        argv.extend(["--host", "0.0.0.0", "--port", str(port)])

    source = os.environ if env is None else env
    if template_sampling_cache_receipt is None:
        template_sampling_cache_receipt = build_template_sampling_cache_receipt(
            enable_thinking=enable_thinking,
            env=source,
        )
    for key in ("cache_reuse", "jinja", "reasoning"):
        block = template_sampling_cache_receipt.get("server_cli_intent", {}).get(key)
        if isinstance(block, dict) and isinstance(block.get("argv"), list):
            argv.extend(block["argv"])

    request_fields, _support = build_stage1_inference_support_wire(
        enable_thinking=enable_thinking,
        env=source,
    )
    per_request = {
        "max_tokens": max_tokens,
        "temperature": STAGE1_LOCKED_DISPOSABLE_BASELINE["temperature"],
        "seed": STAGE1_LOCKED_DISPOSABLE_BASELINE["seed"],
        **request_fields,
    }

    return {
        "schema": "ai-core.mimo-stage1-disposable-llama-server-argv/v1",
        "argv": argv,
        "stage1_locked_baseline": dict(STAGE1_LOCKED_DISPOSABLE_BASELINE),
        "template_sampling_cache": template_sampling_cache_receipt,
        "per_request_locked_completion": per_request,
        "locked_sampling": {
            "source_of_truth": "http_per_request",
            "temperature": STAGE1_LOCKED_DISPOSABLE_BASELINE["temperature"],
            "seed": STAGE1_LOCKED_DISPOSABLE_BASELINE["seed"],
            "max_tokens": max_tokens,
        },
        "server_cli_sampling_additive": {
            "argv_includes_temp_and_seed": True,
            "relationship_to_165737Z_docker_args": STAGE1_LOCKED_DISPOSABLE_BASELINE[
                "server_temp_seed_vs_165737Z_docker_args"
            ],
        },
        "docker_runtime_note": {
            "cpuset": STAGE1_LOCKED_DISPOSABLE_BASELINE["docker_cpuset_note"],
            "not_llama_server_argv": True,
        },
        "cli_reasoning_budget_omitted": omit_cli_reasoning_budget,
        "recorded_only": True,
        "application_claimed": False,
        "note": "argv assembly only; starting llama-server or loading models is out of scope",
    }


def _parse_server_budget_override(env: Mapping[str, str] | None) -> int | None:
    raw = (env or os.environ).get("MIMO_SERVER_REASONING_BUDGET")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return int(raw.strip(), 10)
    except ValueError as error:
        raise ValueError("invalid MIMO_SERVER_REASONING_BUDGET") from error


def select_mixed_set_single_server_cli_budget(
    per_item_plans: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Pick one llama-server --reasoning-budget for a multi-item run on one server process."""
    if not per_item_plans:
        raise ValueError("per_item_plans must be non-empty")
    intents: list[int] = []
    for plan in per_item_plans:
        if plan.get("schema") != "ai-core.mimo-given-input-thinking-budget-plan/v1":
            raise ValueError("each entry must be a thinking-budget plan")
        intent = plan.get("server_cli_reasoning_budget_intent")
        if type(intent) is not int:
            raise ValueError("missing server_cli_reasoning_budget_intent")
        intents.append(intent)
    if -1 in intents:
        selected = -1
        rule = "max_across_set; -1 (unrestricted) dominates when any item plans unrestricted thinking"
    else:
        selected = max(intents)
        rule = "max_across_set of per-item server_cli_reasoning_budget_intent values"
    return {
        "schema": "ai-core.mimo-mixed-set-single-server-cli-budget/v1",
        "rule": rule,
        "mode": "single_server_max_budget",
        "per_item_intents": list(intents),
        "selected_server_cli_reasoning_budget_intent": selected,
        "server_cli_argv": ["--reasoning-budget", str(selected)],
        "per_request_budget_not_per_item": (
            "Default 16-item path uses per-item CLI --reasoning-budget restarts; "
            "per-request reasoning_budget_tokens check requires omit_cli_reasoning_budget "
            "(T17e1 used wrong field reasoning_budget)."
        ),
        "default_mode_on_disposable_path": "per_item_server_restart",
        "alternate_mode": "single_server_max_budget",
        "single_server_collapse_note": (
            "When explicit alternate single_server_max_budget is selected, all per-item "
            "128/320/512 intents collapse to one CLI --reasoning-budget (max, typically 512 on the locked 16)."
        ),
        "per_item_restart_note": (
            "Default disposable path: restart llama-server before each item with that item's "
            "distinct --reasoning-budget while keeping Stage 1 locked server argv baseline."
        ),
        "recorded_only": True,
        "application_claimed": False,
    }


def plan_per_item_server_restart_schedule(
    per_item_plans: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Explicit per-item disposable server restart plan (argv budget changes per item)."""
    if not per_item_plans:
        raise ValueError("per_item_plans must be non-empty")
    restarts: list[dict[str, Any]] = []
    for index, plan in enumerate(per_item_plans):
        if plan.get("schema") != "ai-core.mimo-given-input-thinking-budget-plan/v1":
            raise ValueError("each entry must be a thinking-budget plan")
        restarts.append(
            {
                "item_index": index,
                "server_cli_reasoning_budget_intent": plan["server_cli_reasoning_budget_intent"],
                "server_cli_argv": list(plan["server_cli_argv"]),
            }
        )
    return {
        "schema": "ai-core.mimo-per-item-server-restart-schedule/v1",
        "mode": "per_item_server_restart",
        "restart_before_each_item": True,
        "items": restarts,
        "recorded_only": True,
        "application_claimed": False,
    }


def build_given_input_item_disposable_receipt(
    *,
    verbatim_question: str,
    enable_thinking: bool,
    completion_max_tokens: int = DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Per-item given-input wire + thinking plan (verbatim Q only; no gold)."""
    source = os.environ if env is None else env
    override = _parse_server_budget_override(source)
    plan = plan_given_input_thinking_budget(
        question_text=verbatim_question,
        completion_max_tokens=completion_max_tokens,
        server_cli_budget_override=override,
    )
    request_fields, support_receipt = build_stage1_inference_support_wire(
        enable_thinking=enable_thinking,
        env=source,
        given_input_question_text=verbatim_question,
        completion_max_tokens=completion_max_tokens,
    )
    return {
        "schema": "ai-core.mimo-given-input-item-disposable-receipt/v1",
        "verbatim_question_chars": len(verbatim_question.strip()),
        "request_fields": request_fields,
        "public_inference_support": support_receipt,
        "thinking_budget_plan": plan,
        "production_harness_wire": False,
        "recorded_only": True,
        "application_claimed": False,
    }


def build_stage1_given_input_disposable_path_receipt(
    *,
    verbatim_questions: Sequence[str],
    enable_thinking: bool,
    completion_max_tokens: int = DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
    mixed_set_server_mode: MixedSetServerMode = "per_item_server_restart",
    env: Mapping[str, str] | None = None,
    model_path: str = STAGE1_LOCKED_DISPOSABLE_BASELINE["default_model_path"],
    port: int | None = None,
) -> dict[str, Any]:
    """Disposable Stage 1 given-input path: per-item plans + mixed-set server budget policy."""
    if not verbatim_questions:
        raise ValueError("verbatim_questions must be non-empty")
    if mixed_set_server_mode not in ("single_server_max_budget", "per_item_server_restart"):
        raise ValueError("invalid mixed_set_server_mode")

    source = os.environ if env is None else env
    item_receipts = [
        build_given_input_item_disposable_receipt(
            verbatim_question=q,
            enable_thinking=enable_thinking,
            completion_max_tokens=completion_max_tokens,
            env=source,
        )
        for q in verbatim_questions
    ]
    per_item_plans = [row["thinking_budget_plan"] for row in item_receipts]

    mixed_budget = select_mixed_set_single_server_cli_budget(per_item_plans)
    restart_schedule = plan_per_item_server_restart_schedule(per_item_plans)
    template_receipt = build_template_sampling_cache_receipt(enable_thinking=enable_thinking, env=source)

    if mixed_set_server_mode == "single_server_max_budget":
        mixed_budget = dict(mixed_budget)
        mixed_budget["difficulty_dependent_per_item_collapsed"] = True
        disposable_argv = assemble_stage1_disposable_llama_server_argv(
            reasoning_budget_intent=mixed_budget["selected_server_cli_reasoning_budget_intent"],
            model_path=model_path,
            port=port,
            enable_thinking=enable_thinking,
            completion_max_tokens=None,
            template_sampling_cache_receipt=template_receipt,
            env=source,
        )
    else:
        disposable_argv = [
            assemble_stage1_disposable_llama_server_argv(
                reasoning_budget_intent=plan["server_cli_reasoning_budget_intent"],
                model_path=model_path,
                port=port,
                enable_thinking=enable_thinking,
                completion_max_tokens=None,
                template_sampling_cache_receipt=template_receipt,
                env=source,
            )
            for plan in per_item_plans
        ]

    return {
        "schema": _SCHEMA,
        "item_count": len(verbatim_questions),
        "mixed_set_server_mode": mixed_set_server_mode,
        "items": item_receipts,
        "mixed_set_single_server_cli_budget": mixed_budget,
        "per_item_server_restart_schedule": restart_schedule,
        "disposable_llama_server_argv": disposable_argv,
        "stage1_locked_disposable_baseline": dict(STAGE1_LOCKED_DISPOSABLE_BASELINE),
        "template_sampling_cache": template_receipt,
        "default_mixed_set_server_mode": "per_item_server_restart",
        "explicit_alternate_mixed_set_server_mode": "single_server_max_budget",
        "production_harness_wire": False,
        "production_gate_wire": False,
        "stage1_given_input_disposable_wire": True,
        "planning_completion_max_tokens": completion_max_tokens,
        "dynamic_thinking_budget_policy": (
            "CONNECTED_NOT_MEASURED (disposable given-input wire builds per-item plans and "
            "mixed-set CLI policy; production harness/Gate unchanged; no live measurement)"
        ),
        "recorded_only": True,
        "application_claimed": False,
    }