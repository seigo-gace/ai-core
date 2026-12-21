"""Lead-gated given-input accuracy-support runner (inject ``generate`` only; no live model here)."""
from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from runtime.mimo_stage1_given_input_accuracy_support import (
    GivenInputAccuracySupportAdapter,
    _GIVEN_INPUT_ACCURACY_ADAPTER,
    _MAX_REVISION_PASSES,
    build_first_pass_messages,
    build_given_input_accuracy_support_receipt_from_result,
    model_self_correction_evidenced,
    prompts_contain_no_gold_leak,
    run_bounded_two_pass,
)
from runtime.mimo_stage1_gold_lock_given_input import (
    DEFAULT_GOLD_LOCK_PATH,
    DEFAULT_S12_RESULTS_DIR,
    grade_continuation_against_gold,
    load_gold_lock,
    load_s12_completion,
)

_SCHEMA = "ai-core.mimo-stage1-given-input-accuracy-support-runner/v1"
_LEAD_AUTH_ENV = "MIMO_STAGE1_GIVEN_INPUT_ACCURACY_SUPPORT_LEAD_AUTHORIZED"


class AccuracySupportRunRefusedError(RuntimeError):
    """Raised when a live accuracy-support run is requested without Lead authorization."""


def lead_accuracy_support_run_authorized(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    raw = source.get(_LEAD_AUTH_ENV, "")
    return isinstance(raw, str) and raw.strip().lower() in {"1", "true", "yes", "authorized"}


def _compound_context_inputs(env: Mapping[str, str]) -> tuple[int | None, bool]:
    raw_context = str(env.get("MIMO_CONTEXT_WINDOW", "")).strip()
    context_limit: int | None = None
    if raw_context:
        try:
            parsed = int(raw_context)
        except ValueError:
            parsed = 0
        if parsed >= 1024:
            context_limit = parsed
    cache_value = str(env.get("MIMO_PROMPT_CACHE", "on")).strip().casefold()
    cache_prompt = cache_value != "off"
    return context_limit, cache_prompt


def _gold_item(item_id: str, gold_lock_path: Path | None) -> dict[str, Any]:
    gold_lock = load_gold_lock(gold_lock_path)
    by_id = {item["id"]: item for item in gold_lock["included_items"]}
    if item_id not in by_id:
        raise ValueError(f"unknown gold-lock item id: {item_id}")
    return by_id[item_id]


def prepare_given_input_accuracy_support_dry_run(
    *,
    item_id: str,
    gold_lock_path: Path | None = None,
    s12_results_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Plan a bounded two-pass item run without calling ``generate`` or putting gold into prompts."""
    source = os.environ if env is None else env
    item = _gold_item(item_id, gold_lock_path)
    verbatim_q = str(item["verbatim_q"])
    prompt_messages = build_first_pass_messages(verbatim_q)
    prompt_texts = [str(m.get("content", "")) for m in prompt_messages]
    results = s12_results_dir or DEFAULT_S12_RESULTS_DIR
    s12_message = load_s12_completion(item_id, results_dir=results)
    s12_text = str(s12_message.get("content") or "")

    return {
        "schema": _SCHEMA,
        "mode": "dry_run",
        "item_id": item_id,
        "launch_performed": False,
        "generate_called": False,
        "lead_authorization_required_env": _LEAD_AUTH_ENV,
        "lead_authorization_present": lead_accuracy_support_run_authorized(source),
        "runner_wired_into_stage1_given_input": False,
        "stage1_complete": False,
        "falsification_evidenced": False,
        "self_correction_evidenced": False,
        "two_pass_bounds": {"max_revision_passes": _MAX_REVISION_PASSES},
        "grading_policy": "independent_gold_after_generation_only",
        "prompt_policy": "accuracy_support_system_plus_wrapped_verbatim_user",
        "prompt_shape": {
            "s12_baseline_prompt": "verbatim_user_only",
            "accuracy_support_prompt": "system_plus_wrapped_verbatim_user",
            "same_prompt_as_s12_remeasure": False,
        },
        "no_gold_in_prompts": prompts_contain_no_gold_leak(prompt_texts),
        "prompt_message_count": len(prompt_messages),
        "comparison_baseline": {
            "reuse_saved_s12_completion": True,
            "s12_results_dir": str(results),
            "s12_saved_completion_chars": len(s12_text),
            "remeasure_s12_forbidden": True,
        },
        "gold_lock_path": str(gold_lock_path or DEFAULT_GOLD_LOCK_PATH),
        "forbidden": {
            "live_inference_without_lead_authorization": True,
            "s12_baseline_remeasure": True,
            "gold_values_in_prompts": True,
        },
    }


def unauthorized_run_refusal_receipt(
    *,
    item_id: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Structured refusal when Lead authorization env is absent (no ``generate`` call)."""
    source = os.environ if env is None else env
    return {
        "schema": _SCHEMA,
        "mode": "refused",
        "item_id": item_id,
        "launch_performed": False,
        "generate_called": False,
        "lead_authorization_required_env": _LEAD_AUTH_ENV,
        "lead_authorization_present": lead_accuracy_support_run_authorized(source),
        "reason": (
            f"refused: set {_LEAD_AUTH_ENV} to authorize given-input accuracy-support generation"
        ),
        "falsification_evidenced": False,
        "self_correction_evidenced": False,
    }


def execute_given_input_accuracy_support_run(
    item_id: str,
    *,
    generate: Callable[[list[dict[str, str]]], str],
    gold_lock_path: Path | None = None,
    s12_results_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    completion_max_tokens: int = 1024,
    context_tokens: int | None = None,
    context_measurement_source: str | None = None,
    independent_cove: bool = False,
    wire_planned_budget: bool = False,
) -> dict[str, Any]:
    """Run bounded two-pass support with injected ``generate``; refuse unless Lead authorization env is set."""
    source = os.environ if env is None else env
    if not lead_accuracy_support_run_authorized(source):
        raise AccuracySupportRunRefusedError(
            f"refused: set {_LEAD_AUTH_ENV} to authorize given-input accuracy-support generation"
        )

    item = _gold_item(item_id, gold_lock_path)
    verbatim_q = str(item["verbatim_q"])
    results = s12_results_dir or DEFAULT_S12_RESULTS_DIR
    s12_text = str(load_s12_completion(item_id, results_dir=results).get("content") or "")

    adapter = GivenInputAccuracySupportAdapter(generate=generate)
    started = time.monotonic()
    context_limit, cache_prompt = _compound_context_inputs(source)
    result = run_bounded_two_pass(
        verbatim_q,
        generate=adapter.generate,
        completion_max_tokens=completion_max_tokens,
        context_tokens=context_tokens,
        context_limit=context_limit,
        cache_prompt=cache_prompt,
        independent_cove=independent_cove,
        wire_planned_budget=wire_planned_budget,
    )
    wall_time_seconds = round(time.monotonic() - started, 6)
    support_receipt = build_given_input_accuracy_support_receipt_from_result(
        verbatim_q,
        result,
        runner_label=_SCHEMA,
        extra={
            "item_id": item_id,
            "context_measurement_source": context_measurement_source,
        },
    )

    first_pass_grade = grade_continuation_against_gold(item, result.first_answer)
    final_grade = grade_continuation_against_gold(item, result.final_answer)
    s12_grade = grade_continuation_against_gold(item, s12_text)
    strict_self_correction = model_self_correction_evidenced(
        result,
        first_pass_grade,
        final_grade,
    )
    support_receipt["self_correction_evidenced"] = strict_self_correction
    support_receipt["self_correction_evidence_basis"] = {
        "independent_first_pass_fail": not bool(first_pass_grade.get("pass")),
        "independent_final_pass": bool(final_grade.get("pass")),
        "single_revision": bool(result.revised),
        "structured_critique": bool(result.critique_found),
        "failed_verification_or_local_repair": bool(
            result.verification_failure_count > 0 or result.local_repair_requested
        ),
        "gold_in_prompt": not bool(support_receipt.get("no_gold_in_prompts")),
    }

    return {
        "schema": _SCHEMA,
        "mode": "authorized_generate_injected",
        "item_id": item_id,
        "launch_performed": False,
        "live_llama_started": False,
        "generate_called": True,
        "lead_authorization_required_env": _LEAD_AUTH_ENV,
        "lead_authorization_present": True,
        "runner_wired_into_stage1_given_input": False,
        "stage1_complete": False,
        "falsification_evidenced": False,
        "self_correction_evidenced": strict_self_correction,
        "two_pass_bounds": {"max_revision_passes": _MAX_REVISION_PASSES},
        "grading_policy": "independent_gold_after_generation_only",
        "wall_time_seconds": wall_time_seconds,
        "prompt_shape": {
            "s12_baseline_prompt": "verbatim_user_only",
            "accuracy_support_prompt": "system_plus_wrapped_verbatim_user",
            "same_prompt_as_s12_remeasure": False,
        },
        "no_gold_in_prompts": support_receipt.get("no_gold_in_prompts"),
        "answers": {
            "first_pass": result.first_answer,
            "final": result.final_answer,
            "revised": result.revised,
        },
        "grading_after_generation": {
            "first_pass": first_pass_grade,
            "final": final_grade,
        },
        "comparison_baseline": {
            "reuse_saved_s12_completion": True,
            "s12_results_dir": str(results),
            "s12_gold_pass": s12_grade["pass"],
            "remeasure_s12_forbidden": True,
        },
        "accuracy_support": support_receipt,
        "given_input_accuracy_adapter": _GIVEN_INPUT_ACCURACY_ADAPTER,
        "generate_injected": True,
        "context_tokens": context_tokens,
        "context_measurement_source": context_measurement_source,
        "independent_cove_requested": independent_cove,
        "wire_planned_budget": wire_planned_budget,
    }
