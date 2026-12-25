"""Stage 1 Track B+C combined paths: T17e1, T17e2, T19e1 live (separate Lead auth envs)."""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from runtime.mimo_stage1_b13409_reasoning_budget_wire import (
        CLI_OMISSION_POLICY_PER_REQUEST_CHECK,
        T17E1_SAVED_VERBATIM_Q,
        assemble_disposable_server_argv_per_request_budget_check,
        per_request_budget_wire_receipt,
    )
    from runtime.mimo_stage1_dynamic_budget_measurement_runner import (
        _B13409_IMAGE_DIGEST,
        _DISPOSABLE_IMAGE_PINNED,
        _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS,
        _HOST_CPUS_ALLOWED,
        _MODELS_BIND,
        _build_per_request_budget_check_llama_argv,
        _docker_rm,
        _docker_logs,
        _docker_run_disposable,
        _docker_server_args,
        _per_request_budget_runtime_metadata,
        _preview_docker_run_argv,
        _wait_server_healthy,
    )
    from runtime.mimo_stage1_given_input_accuracy_support import (
        BoundedTwoPassResult,
        build_first_pass_messages,
        build_given_input_accuracy_support_receipt_from_result,
        model_self_correction_evidenced,
        run_bounded_two_pass,
    )
    from runtime.mimo_given_input_difficulty import plan_given_input_thinking_budget
    from runtime.mimo_stage1_given_input_accuracy_support_http import (
        build_accuracy_support_http_request_body,
        completed_first_pass_thinking_observation,
        parse_chat_completion_content,
        validate_disposable_completions_url,
    )
    from runtime.mimo_stage1_reasoning_observer import build_reasoning_observation
    from runtime.mimo_stage1_gold_lock_given_input import (
        DEFAULT_GOLD_LOCK_PATH,
        grade_continuation_against_gold,
        load_gold_lock,
    )
except ModuleNotFoundError:
    from mimo_stage1_b13409_reasoning_budget_wire import (  # type: ignore[no-redef]
        CLI_OMISSION_POLICY_PER_REQUEST_CHECK,
        T17E1_SAVED_VERBATIM_Q,
        assemble_disposable_server_argv_per_request_budget_check,
        per_request_budget_wire_receipt,
    )
    from mimo_stage1_dynamic_budget_measurement_runner import (  # type: ignore[no-redef]
        _B13409_IMAGE_DIGEST,
        _DISPOSABLE_IMAGE_PINNED,
        _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS,
        _HOST_CPUS_ALLOWED,
        _MODELS_BIND,
        _build_per_request_budget_check_llama_argv,
        _docker_rm,
        _docker_logs,
        _docker_run_disposable,
        _docker_server_args,
        _per_request_budget_runtime_metadata,
        _preview_docker_run_argv,
        _wait_server_healthy,
    )
    from mimo_stage1_given_input_accuracy_support import (  # type: ignore[no-redef]
        BoundedTwoPassResult,
        build_first_pass_messages,
        build_given_input_accuracy_support_receipt_from_result,
        model_self_correction_evidenced,
        run_bounded_two_pass,
    )
    from mimo_given_input_difficulty import plan_given_input_thinking_budget  # type: ignore[no-redef]
    from mimo_stage1_given_input_accuracy_support_http import (  # type: ignore[no-redef]
        build_accuracy_support_http_request_body,
        completed_first_pass_thinking_observation,
        parse_chat_completion_content,
        validate_disposable_completions_url,
    )
    from mimo_stage1_reasoning_observer import build_reasoning_observation  # type: ignore[no-redef]
    from mimo_stage1_gold_lock_given_input import (  # type: ignore[no-redef]
        DEFAULT_GOLD_LOCK_PATH,
        grade_continuation_against_gold,
        load_gold_lock,
    )

_SCHEMA = "ai-core.mimo-stage1-bc-combined-t17e1/v1"
_SCHEMA_T19E1 = "ai-core.mimo-stage1-bc-combined-t19e1/v1"
_SCHEMA_T17E2 = "ai-core.mimo-stage1-bc-combined-t17e2/v1"
_LEAD_AUTH_ENV = "MIMO_STAGE1_BC_COMBINED_T17E1_LEAD_AUTHORIZED"
_LEAD_AUTH_ENV_T19E1 = "MIMO_STAGE1_BC_COMBINED_T19E1_LEAD_AUTHORIZED"
_LEAD_AUTH_ENV_T17E2 = "MIMO_STAGE1_BC_COMBINED_T17E2_LEAD_AUTHORIZED"
_T17E1_ITEM_ID = "arxiv2305.04091v3:A1.T17:e1"
_T17E2_ITEM_ID = "arxiv2305.04091v3:A1.T17:e2"
_T19E1_ITEM_ID = "arxiv2305.04091v3:A1.T19:e1"
_COMBINED_REASONING_BUDGET_TOKENS = 1024
# B-only 18710 and C-only 18420 unchanged; combined disposable publish ports.
_COMBINED_DISPOSABLE_HOST_PORT = 18421
_COMBINED_T19E1_DISPOSABLE_HOST_PORT = 18422
_COMBINED_T17E2_DISPOSABLE_HOST_PORT = 18423
_COMBINED_CONTAINER = "mimo-bench-stage1-bc-combined-t17e1"
_COMBINED_T19E1_CONTAINER = "mimo-bench-stage1-bc-combined-t19e1"
_COMBINED_T17E2_CONTAINER = "mimo-bench-stage1-bc-combined-t17e2"
_HARNESS_ROOT = Path(__file__).resolve().parents[1]
HttpPostFn = Callable[[str, dict[str, Any], float], tuple[int, dict[str, Any], float]]
DockerCmdRunner = Callable[..., subprocess.CompletedProcess[str]]


class BcCombinedRefusedError(RuntimeError):
    """Raised when combined B+C live path is attempted without Lead authorization."""


def lead_bc_combined_authorized(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    raw = source.get(_LEAD_AUTH_ENV, "")
    return isinstance(raw, str) and raw.strip().lower() in {"1", "true", "yes", "authorized"}


def lead_bc_combined_t19e1_authorized(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    raw = source.get(_LEAD_AUTH_ENV_T19E1, "")
    return isinstance(raw, str) and raw.strip().lower() in {"1", "true", "yes", "authorized"}


def lead_bc_combined_t17e2_authorized(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    raw = source.get(_LEAD_AUTH_ENV_T17E2, "")
    return isinstance(raw, str) and raw.strip().lower() in {"1", "true", "yes", "authorized"}


def _t17e1_gold_verbatim(gold_lock_path: Path | None = None) -> str:
    gold_lock = load_gold_lock(gold_lock_path)
    by_id = {item["id"]: item for item in gold_lock["included_items"]}
    if _T17E1_ITEM_ID not in by_id:
        raise ValueError(f"missing gold-lock item {_T17E1_ITEM_ID}")
    verbatim = str(by_id[_T17E1_ITEM_ID]["verbatim_q"])
    if verbatim != T17E1_SAVED_VERBATIM_Q:
        raise ValueError("T17e1 gold-lock verbatim_q must match saved mechanism verbatim text")
    return verbatim


def _t19e1_gold_verbatim(gold_lock_path: Path | None = None) -> str:
    gold_lock = load_gold_lock(gold_lock_path)
    by_id = {item["id"]: item for item in gold_lock["included_items"]}
    if _T19E1_ITEM_ID not in by_id:
        raise ValueError(f"missing gold-lock item {_T19E1_ITEM_ID}")
    return str(by_id[_T19E1_ITEM_ID]["verbatim_q"])


def _t17e2_gold_verbatim(gold_lock_path: Path | None = None) -> str:
    gold_lock = load_gold_lock(gold_lock_path)
    by_id = {item["id"]: item for item in gold_lock["included_items"]}
    if _T17E2_ITEM_ID not in by_id:
        raise ValueError(f"missing gold-lock item {_T17E2_ITEM_ID}")
    return str(by_id[_T17E2_ITEM_ID]["verbatim_q"])


def build_bc_combined_accuracy_http_request_body(
    messages: list[dict[str, str]],
    *,
    reasoning_budget_tokens: int = _COMBINED_REASONING_BUDGET_TOKENS,
    cache_prompt: bool = True,
) -> dict[str, Any]:
    """C-track generate body with canonical per-request reasoning_budget_tokens (B wire)."""
    if type(reasoning_budget_tokens) is not int:
        raise ValueError("reasoning_budget_tokens must be int")
    if type(cache_prompt) is not bool:
        raise ValueError("cache_prompt must be bool")
    body = build_accuracy_support_http_request_body(messages)
    if "reasoning_budget" in body:
        raise RuntimeError("legacy reasoning_budget must not be present")
    body["reasoning_budget_tokens"] = reasoning_budget_tokens
    body["cache_prompt"] = cache_prompt
    return body


def _combined_wire_receipt(
    *,
    live_post_performed: bool = False,
    reasoning_budget_tokens: int = _COMBINED_REASONING_BUDGET_TOKENS,
) -> dict[str, Any]:
    base = per_request_budget_wire_receipt(reasoning_budget_tokens=reasoning_budget_tokens)
    base.update(
        {
            "cli_reasoning_budget_omitted": True,
            "live_post_performed": live_post_performed,
            "combined_b_c_path": True,
            # Top-level receipt live_post_performed and wire_receipt.live_post_performed must match.
            "live_post_performed_authority": "top_level_and_wire_receipt_must_match",
        }
    )
    return base


def _thinking_tokens_from_usage(usage: Mapping[str, Any]) -> tuple[int | None, str | None]:
    if not isinstance(usage, Mapping):
        return None, "ABSENT_NOT_INVENTED"
    for key in ("reasoning_tokens", "thinking_tokens"):
        if key in usage:
            raw = usage[key]
            if type(raw) is int:
                return raw, None
            if raw is not None:
                try:
                    return int(raw), None
                except (TypeError, ValueError):
                    pass
    return None, "ABSENT_NOT_INVENTED"


def _reasoning_content_observables(message: Mapping[str, Any]) -> tuple[bool, int]:
    reasoning_raw = message.get("reasoning_content")
    if reasoning_raw is None:
        reasoning_raw = message.get("reasoning")
    if reasoning_raw is None:
        return False, 0
    reasoning_text = reasoning_raw if isinstance(reasoning_raw, str) else str(reasoning_raw or "")
    return True, len(reasoning_text)


def _bc_combined_per_post_observables(
    body: Mapping[str, Any],
    completion: Mapping[str, Any],
) -> dict[str, Any]:
    choice = (completion.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = completion.get("usage") or {}
    reasoning_present, reasoning_chars = _reasoning_content_observables(message)
    thinking_tokens, thinking_status = _thinking_tokens_from_usage(usage)
    sent_budget = body.get("reasoning_budget_tokens")
    observables: dict[str, Any] = {
        "cache_prompt_requested": body.get("cache_prompt"),
        "finish_reason": choice.get("finish_reason"),
        "reasoning_content_present": reasoning_present,
        "reasoning_content_chars": reasoning_chars,
        "completion_tokens": usage.get("completion_tokens") if isinstance(usage, Mapping) else None,
        "reasoning_budget_tokens_sent": sent_budget,
        "thinking_tokens": thinking_tokens,
        "usage_keys_present": sorted(usage.keys()) if isinstance(usage, dict) else [],
    }
    if thinking_status is not None:
        observables["thinking_tokens_status"] = thinking_status
    return observables


def prepare_bc_combined_t17e1_dry_run(
    *,
    gold_lock_path: Path | None = None,
    enable_thinking: bool = True,
    env: Mapping[str, str] | None = None,
    host_port: int = _COMBINED_DISPOSABLE_HOST_PORT,
    cache_prompt: bool = True,
) -> dict[str, Any]:
    """1-item T17e1 B+C plan: disposable argv (CLI budget omitted) + C HTTP body preview at 1024."""
    source = os.environ if env is None else env
    verbatim_q = _t17e1_gold_verbatim(gold_lock_path)
    llama_argv = _build_per_request_budget_check_llama_argv(env=source, enable_thinking=enable_thinking)
    argv_bundle = assemble_disposable_server_argv_per_request_budget_check(llama_server_argv=llama_argv)
    first_messages = build_first_pass_messages(verbatim_q)
    c_http_preview = build_bc_combined_accuracy_http_request_body(
        first_messages, cache_prompt=cache_prompt
    )
    docker_run_argv = _preview_docker_run_argv(
        container_name=_COMBINED_CONTAINER,
        host_port=host_port,
        llama_server_argv=llama_argv,
    )
    wire = _combined_wire_receipt()
    return {
        "schema": _SCHEMA,
        "mode": "dry_run",
        "item_id": _T17E1_ITEM_ID,
        "verbatim_question": verbatim_q,
        "launch_performed": False,
        "live_post_performed": False,
        "docker_invoked": False,
        "generate_call_count": 0,
        "self_check_skipped": None,
        "two_pass_executed": False,
        "lead_authorization_required_env": _LEAD_AUTH_ENV,
        "lead_authorization_present": lead_bc_combined_authorized(source),
        "recorded_only": True,
        "claimed_applied": False,
        "application_claimed": False,
        "b_c_connected": True,
        "reasoning_budget_tokens": _COMBINED_REASONING_BUDGET_TOKENS,
        "cache_prompt": cache_prompt,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "legacy_field_reasoning_budget": wire["legacy_field_reasoning_budget"],
        "cli_reasoning_budget_omitted": True,
        "cli_omission_policy": CLI_OMISSION_POLICY_PER_REQUEST_CHECK,
        "wire_receipt": wire,
        "c_generate_http_body_preview": c_http_preview,
        "disposable_server_argv": argv_bundle["argv"],
        "docker_container_llama_argv": _docker_server_args(argv_bundle["argv"]),
        "docker_run_argv_preview": docker_run_argv,
        "runtime": {
            **_per_request_budget_runtime_metadata(host_port=host_port),
            "combined_host_port": host_port,
            "b_track_default_port_18710_unchanged": True,
            "c_track_default_port_18420_unchanged": True,
        },
        "two_pass": {
            "reuse": "run_bounded_two_pass",
            "max_revision_passes": 1,
            "c_http_includes_reasoning_budget_tokens_on_every_generate": True,
        },
        "forbidden": {
            "legacy_reasoning_budget_field": True,
            "reasoning_budget_tokens_128_or_320_on_combined_path": True,
            "production_ai_mimo9b": True,
            "host_ports_8080_18080_18084": True,
            "host_cpus_8_11": True,
        },
        "dynamic_thinking_budget_policy": "CONNECTED_NOT_MEASURED",
        "stage1_complete": False,
        "falsification_evidenced": False,
        "self_correction_evidenced": False,
    }


def unauthorized_bc_combined_refusal_receipt(
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    source = os.environ if env is None else env
    wire = _combined_wire_receipt()
    return {
        "schema": _SCHEMA,
        "mode": "refused",
        "item_id": _T17E1_ITEM_ID,
        "launch_performed": False,
        "live_post_performed": False,
        "docker_invoked": False,
        "generate_call_count": 0,
        "self_check_skipped": None,
        "claimed_applied": False,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "cli_reasoning_budget_omitted": True,
        "lead_authorization_required_env": _LEAD_AUTH_ENV,
        "lead_authorization_present": lead_bc_combined_authorized(source),
        "reason": f"refused: set {_LEAD_AUTH_ENV} to authorize combined B+C T17e1 execution",
        "stage1_complete": False,
    }


def prepare_bc_combined_t19e1_dry_run(
    *,
    gold_lock_path: Path | None = None,
    enable_thinking: bool = True,
    env: Mapping[str, str] | None = None,
    host_port: int = _COMBINED_T19E1_DISPOSABLE_HOST_PORT,
) -> dict[str, Any]:
    """1-item T19e1 B+C dry-run plan only (no docker/POST); same pin/budget wire as T17e1."""
    source = os.environ if env is None else env
    verbatim_q = _t19e1_gold_verbatim(gold_lock_path)
    llama_argv = _build_per_request_budget_check_llama_argv(env=source, enable_thinking=enable_thinking)
    argv_bundle = assemble_disposable_server_argv_per_request_budget_check(llama_server_argv=llama_argv)
    first_messages = build_first_pass_messages(verbatim_q)
    c_http_preview = build_bc_combined_accuracy_http_request_body(first_messages)
    docker_run_argv = _preview_docker_run_argv(
        container_name=_COMBINED_T19E1_CONTAINER,
        host_port=host_port,
        llama_server_argv=llama_argv,
    )
    wire = _combined_wire_receipt()
    return {
        "schema": _SCHEMA_T19E1,
        "mode": "dry_run",
        "item_id": _T19E1_ITEM_ID,
        "verbatim_question": verbatim_q,
        "launch_performed": False,
        "live_post_performed": False,
        "docker_invoked": False,
        "generate_call_count": 0,
        "self_check_skipped": None,
        "two_pass_executed": False,
        "lead_authorization_required_env": _LEAD_AUTH_ENV_T19E1,
        "lead_authorization_present": lead_bc_combined_t19e1_authorized(source),
        "recorded_only": True,
        "claimed_applied": False,
        "application_claimed": False,
        "b_c_connected": True,
        "reasoning_budget_tokens": _COMBINED_REASONING_BUDGET_TOKENS,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "legacy_field_reasoning_budget": wire["legacy_field_reasoning_budget"],
        "cli_reasoning_budget_omitted": True,
        "cli_omission_policy": CLI_OMISSION_POLICY_PER_REQUEST_CHECK,
        "wire_receipt": wire,
        "c_generate_http_body_preview": c_http_preview,
        "disposable_server_argv": argv_bundle["argv"],
        "docker_container_llama_argv": _docker_server_args(argv_bundle["argv"]),
        "docker_run_argv_preview": docker_run_argv,
        "runtime": {
            **_per_request_budget_runtime_metadata(host_port=host_port),
            "combined_host_port": host_port,
            "b_track_default_port_18710_unchanged": True,
            "c_track_default_port_18420_unchanged": True,
        },
        "two_pass": {
            "reuse": "run_bounded_two_pass",
            "max_revision_passes": 1,
            "c_http_includes_reasoning_budget_tokens_on_every_generate": True,
        },
        "forbidden": {
            "legacy_reasoning_budget_field": True,
            "reasoning_budget_tokens_128_or_320_on_combined_path": True,
            "production_ai_mimo9b": True,
            "host_ports_8080_18080_18084": True,
            "host_cpus_8_11": True,
        },
        "dynamic_thinking_budget_policy": "CONNECTED_NOT_MEASURED",
        "stage1_complete": False,
        "falsification_evidenced": False,
        "self_correction_evidenced": False,
    }


def unauthorized_bc_combined_t19e1_refusal_receipt(
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    source = os.environ if env is None else env
    wire = _combined_wire_receipt()
    return {
        "schema": _SCHEMA_T19E1,
        "mode": "refused",
        "item_id": _T19E1_ITEM_ID,
        "launch_performed": False,
        "live_post_performed": False,
        "docker_invoked": False,
        "generate_call_count": 0,
        "self_check_skipped": None,
        "claimed_applied": False,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "cli_reasoning_budget_omitted": True,
        "lead_authorization_required_env": _LEAD_AUTH_ENV_T19E1,
        "lead_authorization_present": lead_bc_combined_t19e1_authorized(source),
        "reason": f"refused: set {_LEAD_AUTH_ENV_T19E1} to authorize combined B+C T19e1 execution",
        "stage1_complete": False,
    }


def prepare_bc_combined_t17e2_dry_run(
    *,
    gold_lock_path: Path | None = None,
    enable_thinking: bool = True,
    env: Mapping[str, str] | None = None,
    host_port: int = _COMBINED_T17E2_DISPOSABLE_HOST_PORT,
    adaptive_budget: bool = False,
    cache_prompt: bool = True,
) -> dict[str, Any]:
    """1-item T17e2 plan; adaptive mode only changes per-request reasoning budget."""
    source = os.environ if env is None else env
    verbatim_q = _t17e2_gold_verbatim(gold_lock_path)
    llama_argv = _build_per_request_budget_check_llama_argv(env=source, enable_thinking=enable_thinking)
    argv_bundle = assemble_disposable_server_argv_per_request_budget_check(llama_server_argv=llama_argv)
    first_messages = build_first_pass_messages(verbatim_q)
    budget_plan = plan_given_input_thinking_budget(
        question_text=verbatim_q,
        completion_max_tokens=_COMBINED_REASONING_BUDGET_TOKENS,
        wire_enabled=True,
    )
    reasoning_budget_tokens = (
        int(budget_plan["server_cli_reasoning_budget_intent"])
        if adaptive_budget
        else _COMBINED_REASONING_BUDGET_TOKENS
    )
    c_http_preview = build_bc_combined_accuracy_http_request_body(
        first_messages,
        reasoning_budget_tokens=reasoning_budget_tokens,
        cache_prompt=cache_prompt,
    )
    docker_run_argv = _preview_docker_run_argv(
        container_name=_COMBINED_T17E2_CONTAINER,
        host_port=host_port,
        llama_server_argv=llama_argv,
        trace_logging=adaptive_budget,
    )
    wire = _combined_wire_receipt(reasoning_budget_tokens=reasoning_budget_tokens)
    return {
        "schema": _SCHEMA_T17E2,
        "mode": "dry_run",
        "item_id": _T17E2_ITEM_ID,
        "verbatim_question": verbatim_q,
        "launch_performed": False,
        "live_post_performed": False,
        "docker_invoked": False,
        "generate_call_count": 0,
        "self_check_skipped": None,
        "two_pass_executed": False,
        "lead_authorization_required_env": _LEAD_AUTH_ENV_T17E2,
        "lead_authorization_present": lead_bc_combined_t17e2_authorized(source),
        "recorded_only": True,
        "claimed_applied": False,
        "application_claimed": False,
        "b_c_connected": True,
        "reasoning_budget_tokens": reasoning_budget_tokens,
        "cache_prompt": cache_prompt,
        "adaptive_budget_enabled": adaptive_budget,
        "adaptive_budget_plan": budget_plan,
        "trace_logging": adaptive_budget,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "legacy_field_reasoning_budget": wire["legacy_field_reasoning_budget"],
        "cli_reasoning_budget_omitted": True,
        "cli_omission_policy": CLI_OMISSION_POLICY_PER_REQUEST_CHECK,
        "wire_receipt": wire,
        "c_generate_http_body_preview": c_http_preview,
        "disposable_server_argv": argv_bundle["argv"],
        "docker_container_llama_argv": _docker_server_args(argv_bundle["argv"], trace_logging=adaptive_budget),
        "docker_run_argv_preview": docker_run_argv,
        "runtime": {
            **_per_request_budget_runtime_metadata(host_port=host_port),
            "combined_host_port": host_port,
            "b_track_default_port_18710_unchanged": True,
            "c_track_default_port_18420_unchanged": True,
        },
        "two_pass": {
            "reuse": "run_bounded_two_pass",
            "max_revision_passes": 1,
            "c_http_includes_reasoning_budget_tokens_on_every_generate": True,
        },
        "forbidden": {
            "legacy_reasoning_budget_field": True,
            "reasoning_budget_tokens_128_or_320_on_combined_path": True,
            "production_ai_mimo9b": True,
            "host_ports_8080_18080_18084": True,
            "host_cpus_8_11": True,
        },
        "dynamic_thinking_budget_policy": "CONNECTED_NOT_MEASURED",
        "stage1_complete": False,
        "falsification_evidenced": False,
        "self_correction_evidenced": False,
    }


def unauthorized_bc_combined_t17e2_refusal_receipt(
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    source = os.environ if env is None else env
    wire = _combined_wire_receipt()
    return {
        "schema": _SCHEMA_T17E2,
        "mode": "refused",
        "item_id": _T17E2_ITEM_ID,
        "launch_performed": False,
        "live_post_performed": False,
        "docker_invoked": False,
        "generate_call_count": 0,
        "self_check_skipped": None,
        "claimed_applied": False,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "cli_reasoning_budget_omitted": True,
        "lead_authorization_required_env": _LEAD_AUTH_ENV_T17E2,
        "lead_authorization_present": lead_bc_combined_t17e2_authorized(source),
        "reason": f"refused: set {_LEAD_AUTH_ENV_T17E2} to authorize combined B+C T17e2 execution",
        "stage1_complete": False,
    }


def _bind_first_pass_thinking_probe(
    generate: Callable[[list[dict[str, str]]], str],
    first_pass_observations: list[tuple[bool, int]],
) -> Callable[[list[dict[str, str]]], str]:
    def probe_last_first_pass_thinking() -> tuple[bool, int] | None:
        observed = first_pass_observations[0] if first_pass_observations else None
        first_pass_observations.clear()
        return observed

    generate.probe_last_first_pass_thinking = probe_last_first_pass_thinking  # type: ignore[attr-defined]
    return generate


def _two_pass_thinking_receipt_fields(two_pass_summary: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "first_pass_thinking_happened": two_pass_summary["first_pass_thinking_happened"],
        "reasoning_content_present": two_pass_summary["reasoning_content_present"],
        "reasoning_content_chars": two_pass_summary["reasoning_content_chars"],
    }


def _default_http_post(url: str, body: dict[str, Any], timeout_s: float) -> tuple[int, dict[str, Any], float]:
    started = time.monotonic()
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            elapsed = time.monotonic() - started
            return response.status, json.loads(response.read().decode("utf-8")), elapsed
    except urllib.error.HTTPError as error:
        elapsed = time.monotonic() - started
        payload = error.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            parsed = {"raw": payload}
        return error.code, parsed, elapsed


def create_bc_combined_http_generate(
    endpoint_url: str,
    *,
    env: Mapping[str, str] | None = None,
    transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    evidence_recorder: _BcCombinedGenerateEvidenceRecorder | None = None,
) -> Callable[[list[dict[str, str]]], str]:
    if not lead_bc_combined_authorized(env):
        raise BcCombinedRefusedError(
            f"refused: set {_LEAD_AUTH_ENV} before creating combined HTTP generate"
        )
    url = validate_disposable_completions_url(endpoint_url)

    def post(url_: str, body: dict[str, Any]) -> dict[str, Any]:
        if transport is not None:
            return transport(url_, body)
        status, completion, _wall = _default_http_post(url_, body, 7200.0)
        if status >= 400:
            raise RuntimeError(f"http generate failed: {status}")
        return completion

    first_pass_observations: list[tuple[bool, int]] = []

    def generate(messages: list[dict[str, str]]) -> str:
        first_pass_observations.clear()
        body = build_bc_combined_accuracy_http_request_body(messages)
        if "reasoning_budget" in body:
            raise RuntimeError("legacy reasoning_budget must not be sent")
        response = post(url, body)
        if evidence_recorder is not None:
            observables = evidence_recorder.record_post(body, response)
        else:
            observables = _bc_combined_per_post_observables(body, response)
        content = parse_chat_completion_content(response)
        if body["messages"] == messages:
            observed = completed_first_pass_thinking_observation(body["messages"], response)
            if observed is not None:
                first_pass_observations.append(observed)
        return content

    return _bind_first_pass_thinking_probe(generate, first_pass_observations)


def create_bc_combined_t19e1_http_generate(
    endpoint_url: str,
    *,
    env: Mapping[str, str] | None = None,
    transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    evidence_recorder: _BcCombinedGenerateEvidenceRecorder | None = None,
) -> Callable[[list[dict[str, str]]], str]:
    if not lead_bc_combined_t19e1_authorized(env):
        raise BcCombinedRefusedError(
            f"refused: set {_LEAD_AUTH_ENV_T19E1} before creating combined T19e1 HTTP generate"
        )
    url = validate_disposable_completions_url(endpoint_url)

    def post(url_: str, body: dict[str, Any]) -> dict[str, Any]:
        if transport is not None:
            return transport(url_, body)
        status, completion, _wall = _default_http_post(url_, body, 7200.0)
        if status >= 400:
            raise RuntimeError(f"http generate failed: {status}")
        return completion

    first_pass_observations: list[tuple[bool, int]] = []

    def generate(messages: list[dict[str, str]]) -> str:
        first_pass_observations.clear()
        body = build_bc_combined_accuracy_http_request_body(messages)
        if "reasoning_budget" in body:
            raise RuntimeError("legacy reasoning_budget must not be sent")
        response = post(url, body)
        if evidence_recorder is not None:
            observables = evidence_recorder.record_post(body, response)
        else:
            observables = _bc_combined_per_post_observables(body, response)
        content = parse_chat_completion_content(response)
        if body["messages"] == messages:
            observed = completed_first_pass_thinking_observation(body["messages"], response)
            if observed is not None:
                first_pass_observations.append(observed)
        return content

    return _bind_first_pass_thinking_probe(generate, first_pass_observations)


def create_bc_combined_t17e2_http_generate(
    endpoint_url: str,
    *,
    env: Mapping[str, str] | None = None,
    transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    evidence_recorder: _BcCombinedGenerateEvidenceRecorder | None = None,
) -> Callable[[list[dict[str, str]]], str]:
    if not lead_bc_combined_t17e2_authorized(env):
        raise BcCombinedRefusedError(
            f"refused: set {_LEAD_AUTH_ENV_T17E2} before creating combined T17e2 HTTP generate"
        )
    url = validate_disposable_completions_url(endpoint_url)

    def post(url_: str, body: dict[str, Any]) -> dict[str, Any]:
        if transport is not None:
            return transport(url_, body)
        status, completion, _wall = _default_http_post(url_, body, 7200.0)
        if status >= 400:
            raise RuntimeError(f"http generate failed: {status}")
        return completion

    first_pass_observations: list[tuple[bool, int]] = []

    def generate(messages: list[dict[str, str]]) -> str:
        first_pass_observations.clear()
        body = build_bc_combined_accuracy_http_request_body(messages)
        if "reasoning_budget" in body:
            raise RuntimeError("legacy reasoning_budget must not be sent")
        response = post(url, body)
        if evidence_recorder is not None:
            observables = evidence_recorder.record_post(body, response)
        else:
            observables = _bc_combined_per_post_observables(body, response)
        content = parse_chat_completion_content(response)
        if body["messages"] == messages:
            observed = completed_first_pass_thinking_observation(body["messages"], response)
            if observed is not None:
                first_pass_observations.append(observed)
        return content

    return _bind_first_pass_thinking_probe(generate, first_pass_observations)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class _BcCombinedGenerateEvidenceRecorder:
    """Persists per-POST completions and two-pass artifacts under an evidence directory."""

    def __init__(
        self,
        out_dir: Path,
        *,
        expected_reasoning_budget_tokens: int = _COMBINED_REASONING_BUDGET_TOKENS,
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.expected_reasoning_budget_tokens = expected_reasoning_budget_tokens
        self._call_index = 0
        self.posted_bodies: list[dict[str, Any]] = []
        self.per_post_observables: list[dict[str, Any]] = []

    def record_post(self, body: Mapping[str, Any], completion: Mapping[str, Any]) -> dict[str, Any]:
        if "reasoning_budget" in body:
            raise RuntimeError("legacy reasoning_budget must not be sent")
        if body.get("reasoning_budget_tokens") != self.expected_reasoning_budget_tokens:
            raise RuntimeError(
                "combined path budget differs from the selected per-run reasoning budget"
            )
        self._call_index += 1
        index = self._call_index
        body_copy = dict(body)
        self.posted_bodies.append(body_copy)
        response_file = f"response_generate_{index}.json"
        _write_json(self.out_dir / response_file, completion)
        completion_original = json.loads(json.dumps(completion))
        observables = _bc_combined_per_post_observables(body, completion)
        row = {
            "generate_index": index,
            "response_generate_json": response_file,
            "completion_original": completion_original,
            "observables": observables,
        }
        self.per_post_observables.append(row)
        return observables

    def write_two_pass_artifacts(
        self,
        two_pass: BoundedTwoPassResult,
        two_pass_summary: Mapping[str, Any],
    ) -> None:
        payload = {
            "first_answer": two_pass.first_answer,
            "self_check_raw": two_pass.self_check_raw,
            "final_answer": two_pass.final_answer,
            "self_check_skipped": two_pass_summary["self_check_skipped"],
            "generate_call_count": two_pass_summary["generate_call_count"],
            **_two_pass_thinking_receipt_fields(two_pass_summary),
            "per_post_observables": self.per_post_observables,
        }
        _write_json(self.out_dir / "two_pass_artifacts.json", payload)
        _write_json(self.out_dir / "posted_bodies.json", {"bodies": self.posted_bodies})


def orchestrate_bc_combined_live_two_pass(
    plan: Mapping[str, Any],
    *,
    evidence_dir: Path | None = None,
    host_port: int = _COMBINED_DISPOSABLE_HOST_PORT,
    docker_cmd_runner: DockerCmdRunner | None = None,
    http_post_fn: HttpPostFn | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Authorized combined live: one disposable server, bounded two-pass with 1024 on each POST."""
    if plan.get("schema") != _SCHEMA:
        raise ValueError("invalid combined plan schema")
    verbatim_q = str(plan["verbatim_question"])
    out_dir = evidence_dir or (
        _HARNESS_ROOT
        / "evidence"
        / f"stage1_bc_combined_t17e1_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    post_fn = http_post_fn or _default_http_post
    llama_argv = list(plan["disposable_server_argv"])
    cache_prompt = bool(plan.get("cache_prompt", True))
    recorder = _BcCombinedGenerateEvidenceRecorder(out_dir)

    container_name = _COMBINED_CONTAINER
    docker_meta: dict[str, Any] | None = None
    try:
        _docker_rm(container_name, docker_cmd_runner)
        docker_meta = _docker_run_disposable(
            container_name=container_name,
            host_port=host_port,
            server_argv=llama_argv,
            docker_cmd_runner=docker_cmd_runner,
        )
        if docker_meta["returncode"] != 0:
            raise RuntimeError(f"docker run failed: {docker_meta['stderr']}")
        host_root = f"http://127.0.0.1:{host_port}"
        chat_url = f"{host_root}/v1/chat/completions"
        _wait_server_healthy(host_root, http_get_fn=http_get_fn)
        validate_disposable_completions_url(chat_url)

        first_pass_observations: list[tuple[bool, int]] = []

        def generate(messages: list[dict[str, str]]) -> str:
            first_pass_observations.clear()
            body = build_bc_combined_accuracy_http_request_body(
                messages, cache_prompt=cache_prompt
            )
            status, completion, _wall = post_fn(chat_url, body, 7200.0)
            if status >= 400:
                raise RuntimeError(f"http generate failed: {status}")
            observables = recorder.record_post(body, completion)
            content = parse_chat_completion_content(completion)
            if body["messages"] == messages:
                observed = completed_first_pass_thinking_observation(body["messages"], completion)
                if observed is not None:
                    first_pass_observations.append(observed)
            return content

        generate = _bind_first_pass_thinking_probe(generate, first_pass_observations)

        started = time.monotonic()
        two_pass = run_bounded_two_pass(verbatim_q, generate=generate)
        wall_time_seconds = round(time.monotonic() - started, 6)
    finally:
        _docker_rm(container_name, docker_cmd_runner)

    support_receipt = build_given_input_accuracy_support_receipt_from_result(
        verbatim_q,
        two_pass,
        runner_label=_SCHEMA,
        extra={"item_id": _T17E1_ITEM_ID},
    )
    two_pass_summary = two_pass.to_receipt()
    gold_lock = load_gold_lock()
    item_row = next(i for i in gold_lock["included_items"] if i["id"] == _T17E1_ITEM_ID)
    first_grading = grade_continuation_against_gold(item_row, two_pass.first_answer)
    grading = grade_continuation_against_gold(item_row, two_pass.final_answer)
    self_correction_evidence = model_self_correction_evidenced(
        two_pass, first_grading, grading
    )
    support_receipt["self_correction_evidenced"] = self_correction_evidence
    recorder.write_two_pass_artifacts(two_pass, two_pass_summary)
    wire = _combined_wire_receipt(live_post_performed=True)

    receipt = {
        "schema": _SCHEMA,
        "mode": "live",
        "item_id": _T17E1_ITEM_ID,
        "launch_performed": True,
        "live_post_performed": True,
        "docker_invoked": True,
        "claimed_applied": False,
        "application_claimed": False,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "cache_prompt": cache_prompt,
        "cli_reasoning_budget_omitted": True,
        "legacy_field_reasoning_budget": wire["legacy_field_reasoning_budget"],
        "wire_receipt": wire,
        "first_answer": two_pass.first_answer,
        "self_check_raw": two_pass.self_check_raw,
        "final_answer": two_pass.final_answer,
        "self_check_skipped": two_pass_summary["self_check_skipped"],
        "generate_call_count": two_pass_summary["generate_call_count"],
        **_two_pass_thinking_receipt_fields(two_pass_summary),
        "posted_generate_call_count": len(recorder.posted_bodies),
        "per_post_observables": recorder.per_post_observables,
        "wall_time_seconds": wall_time_seconds,
        "grading_after_generation": grading,
        "grading_by_pass": {"first_pass": first_grading, "final": grading},
        "accuracy_support": support_receipt,
        "evidence_dir": str(out_dir),
        "docker_run": docker_meta,
        "b_c_connected": True,
        "stage1_complete": False,
        "falsification_evidenced": False,
        "self_correction_evidenced": self_correction_evidence,
    }
    _write_json(out_dir / "receipt.json", receipt)
    return receipt


def orchestrate_bc_combined_t19e1_live_two_pass(
    plan: Mapping[str, Any],
    *,
    evidence_dir: Path | None = None,
    host_port: int = _COMBINED_T19E1_DISPOSABLE_HOST_PORT,
    docker_cmd_runner: DockerCmdRunner | None = None,
    http_post_fn: HttpPostFn | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Authorized combined T19e1 live: disposable server on 18422, bounded two-pass at 1024 per POST."""
    if plan.get("schema") != _SCHEMA_T19E1:
        raise ValueError("invalid combined T19e1 plan schema")
    verbatim_q = str(plan["verbatim_question"])
    out_dir = evidence_dir or (
        _HARNESS_ROOT
        / "evidence"
        / f"stage1_bc_combined_t19e1_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    post_fn = http_post_fn or _default_http_post
    llama_argv = list(plan["disposable_server_argv"])
    recorder = _BcCombinedGenerateEvidenceRecorder(out_dir)

    container_name = _COMBINED_T19E1_CONTAINER
    docker_meta: dict[str, Any] | None = None
    try:
        _docker_rm(container_name, docker_cmd_runner)
        docker_meta = _docker_run_disposable(
            container_name=container_name,
            host_port=host_port,
            server_argv=llama_argv,
            docker_cmd_runner=docker_cmd_runner,
        )
        if docker_meta["returncode"] != 0:
            raise RuntimeError(f"docker run failed: {docker_meta['stderr']}")
        host_root = f"http://127.0.0.1:{host_port}"
        chat_url = f"{host_root}/v1/chat/completions"
        _wait_server_healthy(host_root, http_get_fn=http_get_fn)
        validate_disposable_completions_url(chat_url)

        first_pass_observations: list[tuple[bool, int]] = []

        def generate(messages: list[dict[str, str]]) -> str:
            first_pass_observations.clear()
            body = build_bc_combined_accuracy_http_request_body(messages)
            status, completion, _wall = post_fn(chat_url, body, 7200.0)
            if status >= 400:
                raise RuntimeError(f"http generate failed: {status}")
            observables = recorder.record_post(body, completion)
            content = parse_chat_completion_content(completion)
            if body["messages"] == messages:
                observed = completed_first_pass_thinking_observation(body["messages"], completion)
                if observed is not None:
                    first_pass_observations.append(observed)
            return content

        generate = _bind_first_pass_thinking_probe(generate, first_pass_observations)

        started = time.monotonic()
        two_pass = run_bounded_two_pass(verbatim_q, generate=generate)
        wall_time_seconds = round(time.monotonic() - started, 6)
    finally:
        _docker_rm(container_name, docker_cmd_runner)

    support_receipt = build_given_input_accuracy_support_receipt_from_result(
        verbatim_q,
        two_pass,
        runner_label=_SCHEMA_T19E1,
        extra={"item_id": _T19E1_ITEM_ID},
    )
    two_pass_summary = two_pass.to_receipt()
    gold_lock = load_gold_lock()
    item_row = next(i for i in gold_lock["included_items"] if i["id"] == _T19E1_ITEM_ID)
    first_grading = grade_continuation_against_gold(item_row, two_pass.first_answer)
    grading = grade_continuation_against_gold(item_row, two_pass.final_answer)
    self_correction_evidence = model_self_correction_evidenced(
        two_pass, first_grading, grading
    )
    support_receipt["self_correction_evidenced"] = self_correction_evidence
    recorder.write_two_pass_artifacts(two_pass, two_pass_summary)
    wire = _combined_wire_receipt(live_post_performed=True)

    receipt = {
        "schema": _SCHEMA_T19E1,
        "mode": "live",
        "item_id": _T19E1_ITEM_ID,
        "launch_performed": True,
        "live_post_performed": True,
        "docker_invoked": True,
        "claimed_applied": False,
        "application_claimed": False,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "cli_reasoning_budget_omitted": True,
        "legacy_field_reasoning_budget": wire["legacy_field_reasoning_budget"],
        "wire_receipt": wire,
        "first_answer": two_pass.first_answer,
        "self_check_raw": two_pass.self_check_raw,
        "final_answer": two_pass.final_answer,
        "self_check_skipped": two_pass_summary["self_check_skipped"],
        "generate_call_count": two_pass_summary["generate_call_count"],
        **_two_pass_thinking_receipt_fields(two_pass_summary),
        "posted_generate_call_count": len(recorder.posted_bodies),
        "per_post_observables": recorder.per_post_observables,
        "wall_time_seconds": wall_time_seconds,
        "grading_after_generation": grading,
        "grading_by_pass": {"first_pass": first_grading, "final": grading},
        "accuracy_support": support_receipt,
        "evidence_dir": str(out_dir),
        "docker_run": docker_meta,
        "b_c_connected": True,
        "stage1_complete": False,
        "falsification_evidenced": False,
        "self_correction_evidenced": self_correction_evidence,
    }
    _write_json(out_dir / "receipt.json", receipt)
    return receipt


def orchestrate_bc_combined_t17e2_live_two_pass(
    plan: Mapping[str, Any],
    *,
    evidence_dir: Path | None = None,
    host_port: int = _COMBINED_T17E2_DISPOSABLE_HOST_PORT,
    docker_cmd_runner: DockerCmdRunner | None = None,
    http_post_fn: HttpPostFn | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Authorized combined T17e2 live with fixed or explicitly planned per-request budget."""
    if plan.get("schema") != _SCHEMA_T17E2:
        raise ValueError("invalid combined T17e2 plan schema")
    verbatim_q = str(plan["verbatim_question"])
    out_dir = evidence_dir or (
        _HARNESS_ROOT
        / "evidence"
        / f"stage1_bc_combined_t17e2_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    post_fn = http_post_fn or _default_http_post
    llama_argv = list(plan["disposable_server_argv"])
    reasoning_budget_tokens = int(
        plan.get("reasoning_budget_tokens", _COMBINED_REASONING_BUDGET_TOKENS)
    )
    cache_prompt = bool(plan.get("cache_prompt", True))
    trace_logging = bool(plan.get("trace_logging", False))
    recorder = _BcCombinedGenerateEvidenceRecorder(
        out_dir, expected_reasoning_budget_tokens=reasoning_budget_tokens
    )

    container_name = _COMBINED_T17E2_CONTAINER
    docker_meta: dict[str, Any] | None = None
    reasoning_observation: dict[str, Any] | None = None
    try:
        _docker_rm(container_name, docker_cmd_runner)
        docker_meta = _docker_run_disposable(
            container_name=container_name,
            host_port=host_port,
            server_argv=llama_argv,
            docker_cmd_runner=docker_cmd_runner,
            trace_logging=trace_logging,
        )
        if docker_meta["returncode"] != 0:
            raise RuntimeError(f"docker run failed: {docker_meta['stderr']}")
        host_root = f"http://127.0.0.1:{host_port}"
        chat_url = f"{host_root}/v1/chat/completions"
        _wait_server_healthy(host_root, http_get_fn=http_get_fn)
        validate_disposable_completions_url(chat_url)

        first_pass_observations: list[tuple[bool, int]] = []

        def generate(messages: list[dict[str, str]]) -> str:
            first_pass_observations.clear()
            body = build_bc_combined_accuracy_http_request_body(
                messages,
                reasoning_budget_tokens=reasoning_budget_tokens,
                cache_prompt=cache_prompt,
            )
            status, completion, _wall = post_fn(chat_url, body, 7200.0)
            if status >= 400:
                raise RuntimeError(f"http generate failed: {status}")
            observables = recorder.record_post(body, completion)
            content = parse_chat_completion_content(completion)
            if body["messages"] == messages:
                observed = completed_first_pass_thinking_observation(body["messages"], completion)
                if observed is not None:
                    first_pass_observations.append(observed)
            return content

        generate = _bind_first_pass_thinking_probe(generate, first_pass_observations)

        started = time.monotonic()
        two_pass = run_bounded_two_pass(verbatim_q, generate=generate)
        wall_time_seconds = round(time.monotonic() - started, 6)
        if trace_logging:
            trace = _docker_logs(container_name, docker_cmd_runner)
            reasoning_observation = build_reasoning_observation(
                trace.splitlines(),
                request_identity={
                    "container_name": container_name,
                    "generate_call_count": len(recorder.posted_bodies),
                },
                # The aggregate Docker log does not preserve per-request ordering or
                # attribution across stdout/stderr; never claim attribution for multiple posts.
                single_request_container=len(recorder.posted_bodies) == 1,
                requested_budget_tokens=reasoning_budget_tokens,
            )
    finally:
        _docker_rm(container_name, docker_cmd_runner)

    support_receipt = build_given_input_accuracy_support_receipt_from_result(
        verbatim_q,
        two_pass,
        runner_label=_SCHEMA_T17E2,
        extra={"item_id": _T17E2_ITEM_ID},
    )
    two_pass_summary = two_pass.to_receipt()
    gold_lock = load_gold_lock()
    item_row = next(i for i in gold_lock["included_items"] if i["id"] == _T17E2_ITEM_ID)
    first_grading = grade_continuation_against_gold(item_row, two_pass.first_answer)
    grading = grade_continuation_against_gold(item_row, two_pass.final_answer)
    self_correction_evidence = model_self_correction_evidenced(
        two_pass, first_grading, grading
    )
    support_receipt["self_correction_evidenced"] = self_correction_evidence
    recorder.write_two_pass_artifacts(two_pass, two_pass_summary)
    wire = _combined_wire_receipt(
        live_post_performed=True, reasoning_budget_tokens=reasoning_budget_tokens
    )

    receipt = {
        "schema": _SCHEMA_T17E2,
        "mode": "live",
        "item_id": _T17E2_ITEM_ID,
        "launch_performed": True,
        "live_post_performed": True,
        "docker_invoked": True,
        "claimed_applied": False,
        "application_claimed": False,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "reasoning_budget_tokens": reasoning_budget_tokens,
        "cache_prompt": cache_prompt,
        "adaptive_budget_enabled": bool(plan.get("adaptive_budget_enabled", False)),
        "adaptive_budget_plan": plan.get("adaptive_budget_plan"),
        "reasoning_observation": reasoning_observation,
        "cli_reasoning_budget_omitted": True,
        "legacy_field_reasoning_budget": wire["legacy_field_reasoning_budget"],
        "wire_receipt": wire,
        "first_answer": two_pass.first_answer,
        "self_check_raw": two_pass.self_check_raw,
        "final_answer": two_pass.final_answer,
        "self_check_skipped": two_pass_summary["self_check_skipped"],
        "generate_call_count": two_pass_summary["generate_call_count"],
        **_two_pass_thinking_receipt_fields(two_pass_summary),
        "posted_generate_call_count": len(recorder.posted_bodies),
        "per_post_observables": recorder.per_post_observables,
        "wall_time_seconds": wall_time_seconds,
        "grading_after_generation": grading,
        "grading_by_pass": {"first_pass": first_grading, "final": grading},
        "accuracy_support": support_receipt,
        "evidence_dir": str(out_dir),
        "docker_run": docker_meta,
        "b_c_connected": True,
        "stage1_complete": False,
        "falsification_evidenced": False,
        "self_correction_evidenced": self_correction_evidence,
    }
    _write_json(out_dir / "receipt.json", receipt)
    return receipt


def run_bc_combined_bounded_two_pass_with_injected_generate(
    *,
    generate: Callable[[list[dict[str, str]]], str],
    gold_lock_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    evidence_recorder: _BcCombinedGenerateEvidenceRecorder | None = None,
) -> dict[str, Any]:
    """Authorized bounded two-pass only (no docker); for tests and HTTP-injected runs."""
    source = os.environ if env is None else env
    if not lead_bc_combined_authorized(source):
        raise BcCombinedRefusedError(
            f"refused: set {_LEAD_AUTH_ENV} to authorize combined bounded two-pass"
        )
    verbatim_q = _t17e1_gold_verbatim(gold_lock_path)
    started = time.monotonic()
    two_pass = run_bounded_two_pass(verbatim_q, generate=generate)
    wall_time_seconds = round(time.monotonic() - started, 6)
    support_receipt = build_given_input_accuracy_support_receipt_from_result(
        verbatim_q,
        two_pass,
        runner_label=_SCHEMA,
        extra={"item_id": _T17E1_ITEM_ID},
    )
    two_pass_summary = two_pass.to_receipt()
    if evidence_recorder is not None:
        evidence_recorder.write_two_pass_artifacts(two_pass, two_pass_summary)
    wire = _combined_wire_receipt(live_post_performed=False)
    receipt = {
        "schema": _SCHEMA,
        "mode": "authorized_generate_injected",
        "item_id": _T17E1_ITEM_ID,
        "launch_performed": False,
        "live_post_performed": False,
        "docker_invoked": False,
        "claimed_applied": False,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "cli_reasoning_budget_omitted": True,
        "wire_receipt": wire,
        "first_answer": two_pass.first_answer,
        "self_check_raw": two_pass.self_check_raw,
        "final_answer": two_pass.final_answer,
        "self_check_skipped": two_pass_summary["self_check_skipped"],
        "generate_call_count": two_pass_summary["generate_call_count"],
        **_two_pass_thinking_receipt_fields(two_pass_summary),
        "posted_generate_call_count": len(evidence_recorder.posted_bodies) if evidence_recorder else None,
        "per_post_observables": evidence_recorder.per_post_observables if evidence_recorder else None,
        "evidence_dir": str(evidence_recorder.out_dir) if evidence_recorder else None,
        "wall_time_seconds": wall_time_seconds,
        "accuracy_support": support_receipt,
        "b_c_connected": True,
        "stage1_complete": False,
        "falsification_evidenced": False,
        "self_correction_evidenced": False,
    }
    if evidence_recorder is not None:
        _write_json(evidence_recorder.out_dir / "receipt.json", receipt)
    return receipt


def run_bc_combined_t19e1_bounded_two_pass_with_injected_generate(
    *,
    generate: Callable[[list[dict[str, str]]], str],
    gold_lock_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    evidence_recorder: _BcCombinedGenerateEvidenceRecorder | None = None,
) -> dict[str, Any]:
    """Authorized T19e1 bounded two-pass only (no docker); dry-run/injected evidence path."""
    source = os.environ if env is None else env
    if not lead_bc_combined_t19e1_authorized(source):
        raise BcCombinedRefusedError(
            f"refused: set {_LEAD_AUTH_ENV_T19E1} to authorize combined T19e1 bounded two-pass"
        )
    verbatim_q = _t19e1_gold_verbatim(gold_lock_path)
    started = time.monotonic()
    two_pass = run_bounded_two_pass(verbatim_q, generate=generate)
    wall_time_seconds = round(time.monotonic() - started, 6)
    support_receipt = build_given_input_accuracy_support_receipt_from_result(
        verbatim_q,
        two_pass,
        runner_label=_SCHEMA_T19E1,
        extra={"item_id": _T19E1_ITEM_ID},
    )
    two_pass_summary = two_pass.to_receipt()
    if evidence_recorder is not None:
        evidence_recorder.write_two_pass_artifacts(two_pass, two_pass_summary)
    wire = _combined_wire_receipt(live_post_performed=False)
    receipt = {
        "schema": _SCHEMA_T19E1,
        "mode": "authorized_generate_injected",
        "item_id": _T19E1_ITEM_ID,
        "launch_performed": False,
        "live_post_performed": False,
        "docker_invoked": False,
        "claimed_applied": False,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "cli_reasoning_budget_omitted": True,
        "wire_receipt": wire,
        "first_answer": two_pass.first_answer,
        "self_check_raw": two_pass.self_check_raw,
        "final_answer": two_pass.final_answer,
        "self_check_skipped": two_pass_summary["self_check_skipped"],
        "generate_call_count": two_pass_summary["generate_call_count"],
        **_two_pass_thinking_receipt_fields(two_pass_summary),
        "posted_generate_call_count": len(evidence_recorder.posted_bodies) if evidence_recorder else None,
        "per_post_observables": evidence_recorder.per_post_observables if evidence_recorder else None,
        "evidence_dir": str(evidence_recorder.out_dir) if evidence_recorder else None,
        "wall_time_seconds": wall_time_seconds,
        "accuracy_support": support_receipt,
        "b_c_connected": True,
        "stage1_complete": False,
        "falsification_evidenced": False,
        "self_correction_evidenced": False,
    }
    if evidence_recorder is not None:
        _write_json(evidence_recorder.out_dir / "receipt.json", receipt)
    return receipt


def run_bc_combined_t17e2_bounded_two_pass_with_injected_generate(
    *,
    generate: Callable[[list[dict[str, str]]], str],
    gold_lock_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    evidence_recorder: _BcCombinedGenerateEvidenceRecorder | None = None,
) -> dict[str, Any]:
    """Authorized T17e2 bounded two-pass only (no docker); dry-run/injected evidence path."""
    source = os.environ if env is None else env
    if not lead_bc_combined_t17e2_authorized(source):
        raise BcCombinedRefusedError(
            f"refused: set {_LEAD_AUTH_ENV_T17E2} to authorize combined T17e2 bounded two-pass"
        )
    verbatim_q = _t17e2_gold_verbatim(gold_lock_path)
    started = time.monotonic()
    two_pass = run_bounded_two_pass(verbatim_q, generate=generate)
    wall_time_seconds = round(time.monotonic() - started, 6)
    support_receipt = build_given_input_accuracy_support_receipt_from_result(
        verbatim_q,
        two_pass,
        runner_label=_SCHEMA_T17E2,
        extra={"item_id": _T17E2_ITEM_ID},
    )
    two_pass_summary = two_pass.to_receipt()
    if evidence_recorder is not None:
        evidence_recorder.write_two_pass_artifacts(two_pass, two_pass_summary)
    wire = _combined_wire_receipt(live_post_performed=False)
    receipt = {
        "schema": _SCHEMA_T17E2,
        "mode": "authorized_generate_injected",
        "item_id": _T17E2_ITEM_ID,
        "launch_performed": False,
        "live_post_performed": False,
        "docker_invoked": False,
        "claimed_applied": False,
        "field_sent": wire["field_sent"],
        "field_value": wire["field_value"],
        "cli_reasoning_budget_omitted": True,
        "wire_receipt": wire,
        "first_answer": two_pass.first_answer,
        "self_check_raw": two_pass.self_check_raw,
        "final_answer": two_pass.final_answer,
        "self_check_skipped": two_pass_summary["self_check_skipped"],
        "generate_call_count": two_pass_summary["generate_call_count"],
        **_two_pass_thinking_receipt_fields(two_pass_summary),
        "posted_generate_call_count": len(evidence_recorder.posted_bodies) if evidence_recorder else None,
        "per_post_observables": evidence_recorder.per_post_observables if evidence_recorder else None,
        "evidence_dir": str(evidence_recorder.out_dir) if evidence_recorder else None,
        "wall_time_seconds": wall_time_seconds,
        "accuracy_support": support_receipt,
        "b_c_connected": True,
        "stage1_complete": False,
        "falsification_evidenced": False,
        "self_correction_evidenced": False,
    }
    if evidence_recorder is not None:
        _write_json(evidence_recorder.out_dir / "receipt.json", receipt)
    return receipt


def execute_bc_combined_t19e1(
    *,
    gold_lock_path: Path | None = None,
    enable_thinking: bool = True,
    env: Mapping[str, str] | None = None,
    evidence_dir: Path | None = None,
    host_port: int = _COMBINED_T19E1_DISPOSABLE_HOST_PORT,
    docker_cmd_runner: DockerCmdRunner | None = None,
    http_post_fn: HttpPostFn | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Combined 1-item T19e1 live path (refuses without combined T19e1 Lead authorization)."""
    source = os.environ if env is None else env
    if not lead_bc_combined_t19e1_authorized(source):
        raise BcCombinedRefusedError(
            f"refused: set {_LEAD_AUTH_ENV_T19E1} to authorize combined B+C T19e1 execution"
        )
    for _key, value in source.items():
        if any(token in str(value).lower() for token in _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS):
            raise BcCombinedRefusedError("refused: production ai-mimo9b reference detected in env")
    plan = prepare_bc_combined_t19e1_dry_run(
        gold_lock_path=gold_lock_path,
        enable_thinking=enable_thinking,
        env=source,
        host_port=host_port,
    )
    return orchestrate_bc_combined_t19e1_live_two_pass(
        plan,
        evidence_dir=evidence_dir,
        host_port=host_port,
        docker_cmd_runner=docker_cmd_runner,
        http_post_fn=http_post_fn,
        http_get_fn=http_get_fn,
    )


def execute_bc_combined_t17e2(
    *,
    gold_lock_path: Path | None = None,
    enable_thinking: bool = True,
    adaptive_budget: bool = False,
    cache_prompt: bool = True,
    env: Mapping[str, str] | None = None,
    evidence_dir: Path | None = None,
    host_port: int = _COMBINED_T17E2_DISPOSABLE_HOST_PORT,
    docker_cmd_runner: DockerCmdRunner | None = None,
    http_post_fn: HttpPostFn | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Combined 1-item T17e2 live path (refuses without combined T17e2 Lead authorization)."""
    source = os.environ if env is None else env
    if not lead_bc_combined_t17e2_authorized(source):
        raise BcCombinedRefusedError(
            f"refused: set {_LEAD_AUTH_ENV_T17E2} to authorize combined B+C T17e2 execution"
        )
    for _key, value in source.items():
        if any(token in str(value).lower() for token in _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS):
            raise BcCombinedRefusedError("refused: production ai-mimo9b reference detected in env")
    plan = prepare_bc_combined_t17e2_dry_run(
        gold_lock_path=gold_lock_path,
        enable_thinking=enable_thinking,
        adaptive_budget=adaptive_budget,
        cache_prompt=cache_prompt,
        env=source,
        host_port=host_port,
    )
    return orchestrate_bc_combined_t17e2_live_two_pass(
        plan,
        evidence_dir=evidence_dir,
        host_port=host_port,
        docker_cmd_runner=docker_cmd_runner,
        http_post_fn=http_post_fn,
        http_get_fn=http_get_fn,
    )


def execute_bc_combined_t17e1(
    *,
    gold_lock_path: Path | None = None,
    enable_thinking: bool = True,
    cache_prompt: bool = True,
    env: Mapping[str, str] | None = None,
    evidence_dir: Path | None = None,
    host_port: int = _COMBINED_DISPOSABLE_HOST_PORT,
    docker_cmd_runner: DockerCmdRunner | None = None,
    http_post_fn: HttpPostFn | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Combined 1-item T17e1 live path (refuses without combined Lead authorization)."""
    source = os.environ if env is None else env
    if not lead_bc_combined_authorized(source):
        raise BcCombinedRefusedError(
            f"refused: set {_LEAD_AUTH_ENV} to authorize combined B+C T17e1 execution"
        )
    for _key, value in source.items():
        if any(token in str(value).lower() for token in _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS):
            raise BcCombinedRefusedError("refused: production ai-mimo9b reference detected in env")
    plan = prepare_bc_combined_t17e1_dry_run(
        gold_lock_path=gold_lock_path,
        enable_thinking=enable_thinking,
        cache_prompt=cache_prompt,
        env=source,
        host_port=host_port,
    )
    return orchestrate_bc_combined_live_two_pass(
        plan,
        evidence_dir=evidence_dir,
        host_port=host_port,
        docker_cmd_runner=docker_cmd_runner,
        http_post_fn=http_post_fn,
        http_get_fn=http_get_fn,
    )
