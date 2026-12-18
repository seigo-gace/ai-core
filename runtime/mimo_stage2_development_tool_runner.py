#!/usr/bin/env python3
"""Stage 2 development-tool runner: reuse containerized ``run_task`` (Lead-gated; default dry-run).

Exercises registered harness capability tools via the existing MiMo agent loop inside
the pinned harness container. Does not claim Stage 2 completion or touch production.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from runtime.mimo_stage1_dynamic_budget_measurement_runner import (
        _B13409_IMAGE_DIGEST,
        _DISPOSABLE_IMAGE_PINNED,
        _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS,
        _HOST_CPUS_ALLOWED,
        _HOST_CPUS_FORBIDDEN_NOTE,
        _MODELS_BIND,
        _docker_rm,
        _docker_run_disposable,
        _docker_server_args,
        _preview_docker_run_argv,
        _run_docker_cmd,
        _wait_server_healthy,
    )
    from runtime.mimo_stage1_given_input_accuracy_support_http import (
        validate_disposable_completions_url,
    )
    from runtime.mimo_stage1_given_input_disposable_wire import (
        STAGE1_LOCKED_DISPOSABLE_BASELINE,
        assemble_stage1_disposable_llama_server_argv,
    )
    from runtime.mimo_stage1_measurement_http import STAGE1_HTTP_MODEL
    from runtime.mimo_stage2_disposable_gate import disposable_gate_dry_run_self_check
except ModuleNotFoundError:
    from mimo_stage1_dynamic_budget_measurement_runner import (  # type: ignore[no-redef]
        _B13409_IMAGE_DIGEST,
        _DISPOSABLE_IMAGE_PINNED,
        _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS,
        _HOST_CPUS_ALLOWED,
        _HOST_CPUS_FORBIDDEN_NOTE,
        _MODELS_BIND,
        _docker_rm,
        _docker_run_disposable,
        _docker_server_args,
        _preview_docker_run_argv,
        _run_docker_cmd,
        _wait_server_healthy,
    )
    from mimo_stage1_given_input_accuracy_support_http import (  # type: ignore[no-redef]
        validate_disposable_completions_url,
    )
    from mimo_stage1_given_input_disposable_wire import (  # type: ignore[no-redef]
        STAGE1_LOCKED_DISPOSABLE_BASELINE,
        assemble_stage1_disposable_llama_server_argv,
    )
    from mimo_stage1_measurement_http import STAGE1_HTTP_MODEL  # type: ignore[no-redef]
    from mimo_stage2_disposable_gate import disposable_gate_dry_run_self_check  # type: ignore[no-redef]

_SCHEMA = "ai-core.mimo-stage2-development-tool-runner/v1"
_LEAD_AUTH_ENV = "MIMO_STAGE2_DEV_TOOLS_LEAD_AUTHORIZED"
_EQUIPMENT_CLASS = "STAGE2_DEVELOPMENT_EQUIPMENT"
_HARNESS_ROOT = Path(__file__).resolve().parents[1]
_PLANNED_SOURCE_HOST = str(_HARNESS_ROOT)
_CONTAINER_WORKSPACE = "/workspace"
_PLANNED_REPO = _CONTAINER_WORKSPACE
_WRAPPER_SCRIPT = str(_HARNESS_ROOT / "scripts" / "run-mimo-development.sh")
_COMPOSE_FILE = str(_HARNESS_ROOT / "compose.mimo-harness.yml")
_COMPOSE_STAGE2_GIT_OVERRIDE = str(_HARNESS_ROOT / "compose.mimo-harness.stage2-git.yml")
_PLANNED_TOOLS: tuple[str, ...] = (
    "skill_search",
    "skill_load",
    "repo_map",
    "read_budgeted",
    "lsp_lookup",
)
_PLANNED_LLAMA_HOST_PORT = 18424
_PLANNED_GATE_HOST_PORT = 18425
_PLANNED_CONTAINER = "mimo-bench-stage2-dev-tools"
_PLANNED_DISPOSABLE_GATE_CONTAINER = "mimo-bench-stage2-disposable-gate"
_DISPOSABLE_GATE_MODULE = "runtime/mimo_stage2_disposable_gate.py"
_PLANNED_CLEAN_SOURCE_HOST = (
    "/home/admin1/projects/ai-core/.worktrees/mimo-stage2-standalone-20261219"
)
_COMPOSE_HARNESS_IMAGE_DEFAULT = "ai-core-mimo-harness:local"
_STAGE2_PINNED_HARNESS_IMAGE = "ai-core-mimo-harness:phase-b-20261217"
_PRODUCTION_IMAGE_DIGEST_FORBIDDEN = "sha256:fffcc1af"
_PRODUCTION_GATE_CONTAINER = "ai-core-model-gate"
_FORBIDDEN_PRODUCTION_GATE_PORTS: tuple[int, ...] = (18189, 18184, 18185)
_NATIVE_INPUT_TOKENS_EVIDENCE_REL = (
    "evidence/stage1_gold_native_compact_recheck_20261218T165737Z/"
    "input_tokens_before_response.json"
)
_HARNESS_PREFLIGHT_REQUIRED_FIELDS: tuple[str, ...] = (
    "input_tokens",
    "effective_max_tokens",
    "context_tokens",
)
_SKILL_REGISTRATION_REL = "runtime/mimo_harness.py"
_REASONING_BUDGET_INTENT = 1024
_RECEIPT_IN_CONTAINER = "/candidate/receipt.json"

DockerCmdRunner = Callable[..., subprocess.CompletedProcess[str]]
SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


class Stage2DevToolsRefusedError(RuntimeError):
    """Raised when live Stage 2 dev-tool execution is attempted without Lead authorization."""


def lead_stage2_dev_tools_authorized(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    raw = source.get(_LEAD_AUTH_ENV, "")
    return isinstance(raw, str) and raw.strip().lower() in {"1", "true", "yes", "authorized"}


def build_stage2_development_task_text() -> str:
    """Task requiring development tools; do not embed the registration answer."""
    return (
        "Use the development capability tools for this harness workspace only.\n"
        "1) Use skill_search to find a skill related to systematic debugging, then "
        "skill_load that skill and skim its purpose.\n"
        "2) Use repo_map on this repository to confirm the harness layout.\n"
        f"3) Use read_budgeted to inspect `{_SKILL_REGISTRATION_REL}` and locate where "
        "skill_search is registered.\n"
        "4) In your final answer, report only the Python function name that performs "
        "that registration (no other secrets or paths)."
    )


def _planned_disposable_llama_base_url(
    *,
    host_port: int = _PLANNED_LLAMA_HOST_PORT,
) -> str:
    return f"http://127.0.0.1:{host_port}/v1"


def _planned_disposable_gate_base_url(
    *,
    host_port: int = _PLANNED_GATE_HOST_PORT,
) -> str:
    return f"http://127.0.0.1:{host_port}/v1"


def _inspect_source_repository(repo_path: Path) -> dict[str, Any]:
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_path,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        lines = [line for line in porcelain.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        return {
            "path": str(repo_path),
            "git_available": False,
            "head": None,
            "porcelain_count": None,
            "clean": None,
            "harness_prepare_error_if_used": "MIMO_SOURCE_GIT_UNAVAILABLE",
        }
    return {
        "path": str(repo_path),
        "git_available": True,
        "head": head,
        "porcelain_count": len(lines),
        "clean": len(lines) == 0,
        "harness_prepare_error_if_dirty": "MIMO_SOURCE_NOT_CLEAN",
    }


def _resolve_planned_harness_image(env: Mapping[str, str]) -> dict[str, Any]:
    env_image = env.get("MIMO_HARNESS_IMAGE")
    env_present = isinstance(env_image, str) and bool(env_image.strip())
    if env_present:
        resolved = str(env_image).strip()
        source = "MIMO_HARNESS_IMAGE"
    else:
        resolved = _STAGE2_PINNED_HARNESS_IMAGE
        source = "stage2_runner_pinned_default"
    return {
        "resolved_image": resolved,
        "source": source,
        "compose_default": _COMPOSE_HARNESS_IMAGE_DEFAULT,
        "stage2_pinned_default": _STAGE2_PINNED_HARNESS_IMAGE,
        "mimo_harness_image_env_present": env_present,
    }


def _native_llama_preflight_insufficiency_record() -> dict[str, Any]:
    evidence_path = _HARNESS_ROOT / _NATIVE_INPUT_TOKENS_EVIDENCE_REL
    payload: dict[str, Any] = {}
    if evidence_path.is_file():
        payload = json.loads(evidence_path.read_text(encoding="utf-8"))
    present = sorted(payload.keys()) if payload else []
    missing = [field for field in _HARNESS_PREFLIGHT_REQUIRED_FIELDS if field not in payload]
    return {
        "harness_preflight_endpoint": "/chat/completions/input_tokens",
        "harness_preflight_symbol": "runtime.mimo_harness.preflight_budget",
        "harness_required_integer_fields": list(_HARNESS_PREFLIGHT_REQUIRED_FIELDS),
        "native_b13409_evidence_path": str(evidence_path),
        "native_b13409_response_keys_present": present,
        "native_b13409_fields_missing_for_harness": missing,
        "gate_adds_fields_via": "runtime/model_gate.py",
        "direct_disposable_llama_insufficient_for_harness_preflight": True,
        "harness_base_url_must_not_be_native_llama_only": True,
    }


def _inspect_snapshot_repository() -> dict[str, Any]:
    snapshot_path = Path(_PLANNED_CLEAN_SOURCE_HOST)
    if not snapshot_path.is_dir():
        return {
            "path": _PLANNED_CLEAN_SOURCE_HOST,
            "exists": False,
            "git_available": False,
            "head": None,
            "porcelain_count": None,
            "clean": None,
            "standalone_git_dotgit_is_directory": False,
        }
    git_path = snapshot_path / ".git"
    if git_path.is_file():
        return {
            "path": _PLANNED_CLEAN_SOURCE_HOST,
            "exists": True,
            "git_available": False,
            "head": None,
            "porcelain_count": None,
            "clean": None,
            "standalone_git_dotgit_is_directory": False,
            "worktree_gitfile_present": True,
        }
    if not git_path.is_dir():
        return {
            "path": _PLANNED_CLEAN_SOURCE_HOST,
            "exists": True,
            "git_available": False,
            "head": None,
            "porcelain_count": None,
            "clean": None,
            "standalone_git_dotgit_is_directory": False,
        }
    inspected = _inspect_source_repository(snapshot_path)
    inspected["exists"] = True
    inspected["git_available"] = inspected.get("git_available", True)
    inspected["standalone_git_dotgit_is_directory"] = True
    return inspected


def _planned_disposable_gate_launch(
    *,
    llama_host_port: int = _PLANNED_LLAMA_HOST_PORT,
    gate_host_port: int = _PLANNED_GATE_HOST_PORT,
    gate_self_check: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "disposable_gate_started": False,
        "started_in_this_dispatch": False,
        "implementation_present": True,
        "implementation_module": _DISPOSABLE_GATE_MODULE,
        "not_production_model_gate_serve": True,
        "production_compose_gate_unreused_reason": (
            "model_gate --serve requires production compose, exclusive-traffic, parent budget, "
            "and /home/admin1/projects/ai-core/.ai-core state-dir; policy models coder/qwen35 not bench"
        ),
        "gate_contract_reuse": "runtime/model_gate.local_chat_token_budget formula and input_tokens response shape",
        "offline_self_check": dict(gate_self_check),
        "host_port": gate_host_port,
        "listen_host": "127.0.0.1",
        "planned_container_name": _PLANNED_DISPOSABLE_GATE_CONTAINER,
        "ai_core_base_url_for_harness": _planned_disposable_gate_base_url(host_port=gate_host_port),
        "backend_upstream": {
            "host": "127.0.0.1",
            "port": llama_host_port,
            "model_alias": STAGE1_HTTP_MODEL,
        },
        "preflight_role": "satisfy harness input_tokens preflight contract without production Gate",
        "forbidden": {
            "production_gate_container_ai_core_model_gate": True,
            "production_gate_ports": list(_FORBIDDEN_PRODUCTION_GATE_PORTS),
            "restart_or_reconfigure_production_gate": True,
            "production_state_dir_home_admin1_projects_ai_core": True,
        },
        "production_gate_lead_recorded_not_used": {
            "container": _PRODUCTION_GATE_CONTAINER,
            "state": "Restarting",
            "port_18189_listening": False,
            "verified_in_this_dispatch": False,
        },
    }


def _planned_live_source_snapshot_record(
    *,
    snapshot_inspected: Mapping[str, Any],
) -> dict[str, Any]:
    exists = snapshot_inspected.get("exists") is True
    clean = snapshot_inspected.get("clean") is True
    git_ready = exists and snapshot_inspected.get("git_available") is True and clean
    return {
        "planned_path": _PLANNED_CLEAN_SOURCE_HOST,
        "exists": exists,
        "git_available": snapshot_inspected.get("git_available"),
        "clean": clean if exists and snapshot_inspected.get("git_available") else None,
        "created_in_this_dispatch": False,
        "git_ready_for_live": git_ready,
        "commit_dirty_harness_tree": False,
        "method": (
            "standalone git clone under ai-core/.worktrees (real .git directory); "
            "sync Stage 2 harness overlay files; commit only inside standalone checkout"
        ),
        "top_level_under_home_admin1_projects": False,
        "standalone_git_dotgit_is_directory": snapshot_inspected.get(
            "standalone_git_dotgit_is_directory"
        ),
        "worktree_gitfile_live_source_forbidden": True,
    }


def _live_execution_blockers(
    *,
    inspected: Mapping[str, Any],
    snapshot_inspected: Mapping[str, Any],
    gate_self_check: Mapping[str, Any],
    lead_authorized: bool,
) -> list[dict[str, Any]]:
    blockers: list[dict[str, Any]] = []
    if not lead_authorized:
        blockers.append(
            {
                "code": "LEAD_AUTHORIZATION_REQUIRED",
                "required_env": _LEAD_AUTH_ENV,
                "resolution": f"set {_LEAD_AUTH_ENV} to authorize Stage 2 development-tool live execution",
            }
        )
    if snapshot_inspected.get("exists") is not True:
        blockers.append(
            {
                "code": "STANDALONE_LIVE_SOURCE_MISSING",
                "path": snapshot_inspected.get("path"),
                "resolution": "clone standalone checkout under ai-core/.worktrees (real .git directory)",
            }
        )
    elif snapshot_inspected.get("standalone_git_dotgit_is_directory") is not True:
        blockers.append(
            {
                "code": "STANDALONE_LIVE_SOURCE_DOTGIT_NOT_DIRECTORY",
                "path": snapshot_inspected.get("path"),
                "worktree_gitfile_present": snapshot_inspected.get("worktree_gitfile_present"),
                "resolution": (
                    "live source must be a standalone clone (.git directory), not a linked worktree gitfile"
                ),
            }
        )
    elif snapshot_inspected.get("git_available") is not True:
        blockers.append(
            {
                "code": "STANDALONE_LIVE_SOURCE_GIT_UNAVAILABLE",
                "path": snapshot_inspected.get("path"),
                "resolution": "standalone checkout must expose normal git metadata; no /tmp git init",
            }
        )
    elif snapshot_inspected.get("clean") is not True:
        blockers.append(
            {
                "code": "STANDALONE_LIVE_SOURCE_NOT_CLEAN",
                "path": snapshot_inspected.get("path"),
                "head": snapshot_inspected.get("head"),
                "porcelain_count": snapshot_inspected.get("porcelain_count"),
                "resolution": "commit Stage 2 harness sync inside standalone checkout until porcelain empty",
            }
        )
    if gate_self_check.get("self_check_passed") is not True:
        blockers.append(
            {
                "code": "DISPOSABLE_GATE_IMPL_SELF_CHECK_FAILED",
                "resolution": "fix runtime/mimo_stage2_disposable_gate offline contract self-check",
            }
        )
    if not lead_authorized:
        blockers.append(
            {
                "code": "STAGE2_LIVE_LEAD_ACCEPTANCE_PENDING",
                "resolution": (
                    "Lead must accept standalone live source and disposable preflight proxy before live"
                ),
            }
        )
    return blockers


def _planned_stage2_git_container_visibility() -> dict[str, Any]:
    return {
        "compose_stage2_git_override": _COMPOSE_STAGE2_GIT_OVERRIDE,
        "compose_stage2_git_override_basename": "compose.mimo-harness.stage2-git.yml",
        "live_source_standalone_dotgit_directory": True,
        "git_common_dir_host_mount": None,
        "mimo_compose_override_env": "MIMO_COMPOSE_OVERRIDE",
        "safe_directory_includes_workspace": True,
        "safe_directory_workspace_path": "/workspace",
        "production_compose_unchanged": True,
    }


def _planned_containerized_harness_launch(
    *,
    mimo_source_host: str,
    gate_host_port: int = _PLANNED_GATE_HOST_PORT,
    harness_image: str,
) -> dict[str, Any]:
    base_url = _planned_disposable_gate_base_url(host_port=gate_host_port)
    return {
        "wrapper_script": _WRAPPER_SCRIPT,
        "compose_file": _COMPOSE_FILE,
        "stage2_git_container_visibility": _planned_stage2_git_container_visibility(),
        "mimo_compose_override": _COMPOSE_STAGE2_GIT_OVERRIDE,
        "mimo_source_host": mimo_source_host,
        "harness_repo_arg": _CONTAINER_WORKSPACE,
        "receipt_in_container": _RECEIPT_IN_CONTAINER,
        "compose_env_overrides": {
            "AI_CORE_BASE_URL": base_url,
            "MIMO_MODEL": STAGE1_HTTP_MODEL,
            "MIMO_HARNESS_IMAGE": harness_image,
        },
        "wrapper_invocation_preview": {
            "argv0": _WRAPPER_SCRIPT,
            "argv1_source_repo": mimo_source_host,
            "argv2_task": "planned_task_text",
            "harness_pass_through": ["--tool-choice", "auto"],
            "wrapper_fixed_harness_args": [
                "--repo",
                _CONTAINER_WORKSPACE,
                "--receipt",
                _RECEIPT_IN_CONTAINER,
            ],
        },
        "harness_cli": {
            "omit_skill_tools": False,
            "tool_choice": "auto",
        },
        "api_key_source": "runtime.mimo_gate_credential via wrapper when AI_CORE_API_KEY unset",
        "host_run_task_forbidden": True,
        "run_task_symbol_inside_container": "runtime.mimo_harness.run_task",
    }


def _planned_llama_lock() -> dict[str, Any]:
    baseline = STAGE1_LOCKED_DISPOSABLE_BASELINE
    return {
        "model_basename": baseline["model_basename"],
        "model_quant": "Q4_K_M",
        "threads": baseline["threads"],
        "threads_batch": baseline["threads_batch"],
        "ctx_size": baseline["ctx_size"],
        "cache_type_k": baseline["cache_type_k"],
        "cache_type_v": baseline["cache_type_v"],
        "flash_attn": baseline["flash_attn"],
        "ubatch_size": baseline["ubatch_size"],
        "docker_cpuset_cpus": _HOST_CPUS_ALLOWED,
        "cpus_forbidden": _HOST_CPUS_FORBIDDEN_NOTE,
        "server_flags_note": "-fa on -ub 512 (locked disposable baseline)",
    }


def _disposable_llama_argv(*, env: Mapping[str, str] | None) -> list[str]:
    bundle = assemble_stage1_disposable_llama_server_argv(
        reasoning_budget_intent=_REASONING_BUDGET_INTENT,
        enable_thinking=True,
        env=env,
    )
    return list(bundle["argv"])


def _forbidden_env_reference(env: Mapping[str, str]) -> str | None:
    for value in env.values():
        lowered = str(value).lower()
        if any(token in lowered for token in _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS):
            return "refused: production ai-mimo9b reference detected in env"
    return None


def stage2_dev_tools_refusal_receipt(
    *,
    env: Mapping[str, str] | None = None,
    reason: str,
    live_execution_blockers: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    source = os.environ if env is None else env
    payload: dict[str, Any] = {
        "schema": _SCHEMA,
        "mode": "refused",
        "equipment_class": _EQUIPMENT_CLASS,
        "stage1_inference_support": False,
        "stage2_complete": False,
        "live_9b_inference": False,
        "mimo_invoked_tools": False,
        "production_ai_mimo9b_touched": False,
        "launch_performed": False,
        "docker_invoked": False,
        "host_run_task_invoked": False,
        "harness_container_launched": False,
        "omit_skill_tools": False,
        "lead_authorization_required_env": _LEAD_AUTH_ENV,
        "lead_authorization_present": lead_stage2_dev_tools_authorized(source),
        "unauthorized_live_refusal_path": {
            "entrypoint_flag": "--execute",
            "required_env": _LEAD_AUTH_ENV,
            "behavior": (
                "exit_nonzero_without_disposable_llama_harness_container_or_production_9b"
            ),
        },
        "reason": reason,
    }
    if live_execution_blockers is not None:
        payload["live_execution_blockers"] = list(live_execution_blockers)
    return payload


def unauthorized_stage2_dev_tools_refusal_receipt(
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return stage2_dev_tools_refusal_receipt(
        env=env,
        reason=(
            f"refused: set {_LEAD_AUTH_ENV} to authorize Stage 2 development-tool live execution"
        ),
    )


def prepare_stage2_development_tool_runner_dry_run(
    *,
    env: Mapping[str, str] | None = None,
    llama_host_port: int = _PLANNED_LLAMA_HOST_PORT,
    gate_host_port: int = _PLANNED_GATE_HOST_PORT,
) -> dict[str, Any]:
    """Plan Stage 2 dev-tool run via containerized harness; no live docker or inference."""
    source = os.environ if env is None else env
    inspected = _inspect_source_repository(_HARNESS_ROOT)
    snapshot_inspected = _inspect_snapshot_repository()
    harness_image = _resolve_planned_harness_image(source)
    preflight = _native_llama_preflight_insufficiency_record()
    gate_self_check = disposable_gate_dry_run_self_check()
    lead_auth = lead_stage2_dev_tools_authorized(source)
    blockers = _live_execution_blockers(
        inspected=inspected,
        snapshot_inspected=snapshot_inspected,
        gate_self_check=gate_self_check,
        lead_authorized=lead_auth,
    )
    live_execution_blocked = len(blockers) > 0
    snapshot = _planned_live_source_snapshot_record(snapshot_inspected=snapshot_inspected)
    planned_live_source = str(snapshot["planned_path"])
    llama_argv = _disposable_llama_argv(env=source)
    task_text = build_stage2_development_task_text()
    docker_preview = _preview_docker_run_argv(
        container_name=_PLANNED_CONTAINER,
        host_port=llama_host_port,
        llama_server_argv=llama_argv,
    )
    disposable_gate = _planned_disposable_gate_launch(
        llama_host_port=llama_host_port,
        gate_host_port=gate_host_port,
        gate_self_check=gate_self_check,
    )
    containerized = _planned_containerized_harness_launch(
        mimo_source_host=planned_live_source,
        gate_host_port=gate_host_port,
        harness_image=str(harness_image["resolved_image"]),
    )
    harness_base_url = containerized["compose_env_overrides"]["AI_CORE_BASE_URL"]
    return {
        "schema": _SCHEMA,
        "mode": "dry_run",
        "equipment_class": _EQUIPMENT_CLASS,
        "stage1_inference_support": False,
        "not_stage1_inference_support": True,
        "stage2_complete": False,
        "live_9b_inference": False,
        "mimo_invoked_tools": False,
        "production_ai_mimo9b_touched": False,
        "production_gate_touched": False,
        "launch_performed": False,
        "docker_invoked": False,
        "host_run_task_invoked": False,
        "harness_container_launched": False,
        "omit_skill_tools": False,
        "live_execution_blocked": live_execution_blocked,
        "live_execution_blockers": blockers,
        "source_repository_inspected": inspected,
        "snapshot_repository_inspected": snapshot_inspected,
        "planned_live_source_snapshot": snapshot,
        "planned_live_mimo_source_host": planned_live_source,
        "native_llama_harness_preflight": preflight,
        "planned_disposable_gate": disposable_gate,
        "disposable_gate_started": False,
        "planned_harness_image": harness_image,
        "harness_entry_reuse": {
            "symbol": "runtime.mimo_harness.run_task",
            "execution_surface": "containerized_via_scripts_run_mimo_development_sh",
            "registration_symbol": "runtime.mimo_harness._register_capability_tools",
            "new_agent_loop": False,
            "new_tool_registry": False,
            "host_python_run_task_forbidden": True,
        },
        "planned_tools": list(_PLANNED_TOOLS),
        "working_tree_host": _PLANNED_SOURCE_HOST,
        "planned_repo": _PLANNED_REPO,
        "planned_disposable_llama_host_port": llama_host_port,
        "planned_disposable_gate_host_port": gate_host_port,
        "planned_container_name": _PLANNED_CONTAINER,
        "planned_image_digest_pin": _B13409_IMAGE_DIGEST,
        "planned_image_pinned": _DISPOSABLE_IMAGE_PINNED,
        "planned_production_image_digest_forbidden": _PRODUCTION_IMAGE_DIGEST_FORBIDDEN,
        "planned_llama_lock": _planned_llama_lock(),
        "planned_task_text": task_text,
        "planned_containerized_harness_launch": containerized,
        "planned_in_container_run_task": {
            "base_url": harness_base_url,
            "repo": _CONTAINER_WORKSPACE,
            "model_name": STAGE1_HTTP_MODEL,
            "omit_skill_tools": False,
            "tool_choice": "auto",
            "receipt_path": _RECEIPT_IN_CONTAINER,
        },
        "disposable_server_argv": llama_argv,
        "docker_container_llama_argv": _docker_server_args(llama_argv),
        "docker_run_argv_preview": docker_preview,
        "models_bind": _MODELS_BIND,
        "lead_authorization_required_env": _LEAD_AUTH_ENV,
        "lead_authorization_present": lead_stage2_dev_tools_authorized(source),
        "unauthorized_live_refusal_path": unauthorized_stage2_dev_tools_refusal_receipt(env=source)[
            "unauthorized_live_refusal_path"
        ],
        "forbidden": {
            "production_ai_mimo9b": True,
            "production_gate_container_ai_core_model_gate": True,
            "production_gate_ports_18189_18184_18185": True,
            "production_image_digest_sha256_fffcc1af": True,
            "harness_ai_core_base_url_native_llama_18424_without_gate": True,
            "host_python_run_task_with_host_repo_path": True,
            "live_harness_against_dirty_working_tree": True,
            "stage1_two_pass_runners": True,
            "host_cpus_8_11": True,
            "reuse_stage1_ports_18421_18422_18423": True,
        },
        "created_new_top_level_sibling": "NO",
    }


def extract_invoked_tool_names_from_messages(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    """Extract tool names from assistant tool_calls in a harness message trace."""
    ordered: list[str] = []
    seen: set[str] = set()
    for row in messages:
        if row.get("role") != "assistant":
            continue
        tool_calls = row.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            continue
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            fn = call.get("function")
            name = fn.get("name") if isinstance(fn, dict) else None
            if isinstance(name, str) and name and name not in seen:
                seen.add(name)
                ordered.append(name)
    return ordered


def _new_evidence_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return _HARNESS_ROOT / "evidence" / f"stage2_dev_tools_{stamp}"


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _resolve_compose_api_key_for_cleanup(source_env: Mapping[str, str] | None = None) -> str | None:
    base = dict(source_env or os.environ)
    existing = (base.get("AI_CORE_API_KEY") or "").strip()
    if existing:
        return existing
    try:
        from runtime.mimo_gate_credential import resolve_model_gate_key
    except ModuleNotFoundError:
        from mimo_gate_credential import resolve_model_gate_key  # type: ignore[no-redef]
    try:
        return resolve_model_gate_key(base)
    except Exception:
        return None


def _stage2_compose_cleanup_env(source_env: Mapping[str, str] | None = None) -> dict[str, str]:
    base = dict(source_env or os.environ)
    key = _resolve_compose_api_key_for_cleanup(base)
    if key:
        base["AI_CORE_API_KEY"] = key
    return base


def _redact_secret_literals(text: str, secrets: Sequence[str]) -> str:
    redacted = text
    for value in secrets:
        if isinstance(value, str) and len(value) >= 8:
            redacted = redacted.replace(value, "[REDACTED]")
    return redacted


def _persist_wrapper_subprocess_output(
    out_dir: Path,
    wrapper_proc: subprocess.CompletedProcess[str],
    *,
    redact_values: Sequence[str] = (),
) -> dict[str, Any]:
    stdout = _redact_secret_literals(wrapper_proc.stdout or "", redact_values)
    stderr = _redact_secret_literals(wrapper_proc.stderr or "", redact_values)
    (out_dir / "harness_wrapper_stdout.txt").write_text(stdout, encoding="utf-8")
    (out_dir / "harness_wrapper_stderr.txt").write_text(stderr, encoding="utf-8")
    harness_error: dict[str, Any] | None = None
    for blob in (stdout, stderr):
        trimmed = blob.strip()
        if not trimmed:
            continue
        for line in reversed(trimmed.splitlines()):
            candidate = line.strip()
            if not candidate.startswith("{"):
                continue
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if payload.get("schema") == "ai-core.mimo-harness-error/v1":
                harness_error = payload
                break
        if harness_error is not None:
            break
    if harness_error is not None:
        _write_json(out_dir / "harness_error.json", harness_error)
    return {
        "stdout_bytes": len(stdout.encode("utf-8")),
        "stderr_bytes": len(stderr.encode("utf-8")),
        "stderr_lines": len(stderr.splitlines()),
        "harness_error_persisted": harness_error is not None,
    }


def _harness_launch_env(
    plan: Mapping[str, Any],
    *,
    candidate_host: Path,
    source_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    launch = plan["planned_containerized_harness_launch"]
    overrides = launch["compose_env_overrides"]
    base = dict(source_env or os.environ)
    # Let the wrapper resolve credentials; never propagate secrets into evidence.
    base.pop("AI_CORE_API_KEY", None)
    base["MIMO_SOURCE_HOST"] = str(launch["mimo_source_host"])
    base["AI_CORE_BASE_URL"] = str(overrides["AI_CORE_BASE_URL"])
    base["MIMO_MODEL"] = str(overrides["MIMO_MODEL"])
    harness_image = overrides.get("MIMO_HARNESS_IMAGE")
    if isinstance(harness_image, str) and harness_image.strip():
        base["MIMO_HARNESS_IMAGE"] = harness_image.strip()
    base["MIMO_CANDIDATE_HOST"] = str(candidate_host.resolve())
    base["MIMO_COMPOSE_FILE"] = str(launch["compose_file"])
    compose_override = launch.get("mimo_compose_override")
    if isinstance(compose_override, str) and compose_override.strip():
        base["MIMO_COMPOSE_OVERRIDE"] = compose_override
    return base


def _build_harness_wrapper_argv(plan: Mapping[str, Any]) -> list[str]:
    launch = plan["planned_containerized_harness_launch"]
    return [
        str(launch["wrapper_script"]),
        str(launch["mimo_source_host"]),
        str(plan["planned_task_text"]),
        "--tool-choice",
        "auto",
    ]


def _compose_file_argv_for_plan(plan: Mapping[str, Any] | None) -> list[str]:
    argv = ["-f", _COMPOSE_FILE]
    if plan is not None:
        launch = plan.get("planned_containerized_harness_launch") or {}
        override = launch.get("mimo_compose_override")
        if isinstance(override, str) and override.strip():
            argv.extend(["-f", override])
    return argv


def _cleanup_leftover_harness_compose(
    *,
    plan: Mapping[str, Any] | None = None,
    docker_cmd_runner: DockerCmdRunner | None,
    source_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    argv = [
        "docker",
        "compose",
        *_compose_file_argv_for_plan(plan),
        "--profile",
        "mimo-harness",
        "rm",
        "-f",
        "-s",
        "mimo-harness",
    ]
    cleanup_env = _stage2_compose_cleanup_env(source_env)
    if docker_cmd_runner is not None:
        proc = _run_docker_cmd(argv, docker_cmd_runner=docker_cmd_runner)
    else:
        proc = subprocess.run(argv, capture_output=True, text=True, check=False, env=cleanup_env)
    return {
        "argv": argv,
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "").strip(),
        "stderr": (proc.stderr or "").strip(),
        "ai_core_api_key_resolved_for_compose_interpolation": bool(
            (cleanup_env.get("AI_CORE_API_KEY") or "").strip()
        ),
    }


def _load_candidate_harness_receipt(candidate_host: Path) -> dict[str, Any]:
    receipt_path = candidate_host / "receipt.json"
    if not receipt_path.is_file():
        return {}
    return json.loads(receipt_path.read_text(encoding="utf-8"))


def _disposable_gate_serve_argv(
    *,
    listen_host: str,
    listen_port: int,
    upstream_root: str,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "runtime.mimo_stage2_disposable_gate",
        "--serve",
        "--listen-host",
        listen_host,
        "--listen-port",
        str(listen_port),
        "--upstream-root",
        upstream_root,
    ]


def _start_disposable_gate_process(
    *,
    listen_host: str,
    listen_port: int,
    upstream_root: str,
    subprocess_runner: SubprocessRunner | None = None,
) -> subprocess.Popen[str]:
    argv = _disposable_gate_serve_argv(
        listen_host=listen_host,
        listen_port=listen_port,
        upstream_root=upstream_root,
    )
    _ = subprocess_runner
    return subprocess.Popen(
        argv,
        cwd=str(_HARNESS_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


def _stop_disposable_gate_process(proc: subprocess.Popen[str] | None) -> dict[str, Any]:
    if proc is None:
        return {"stopped": False, "reason": "not_started"}
    returncode = proc.poll()
    if returncode is not None:
        return {"stopped": True, "already_exited": True, "returncode": returncode}
    proc.terminate()
    try:
        final = proc.wait(timeout=15.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        final = proc.wait(timeout=5.0)
    stderr_tail = ""
    if proc.stderr is not None:
        try:
            stderr_tail = (proc.stderr.read() or "")[-2000:]
        except OSError:
            pass
    return {"stopped": True, "returncode": final, "stderr_tail": stderr_tail}


def orchestrate_live_stage2_development_tool_run(
    plan: Mapping[str, Any],
    *,
    evidence_dir: Path | None = None,
    docker_cmd_runner: DockerCmdRunner | None = None,
    subprocess_runner: SubprocessRunner | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Authorized live: disposable b13409 on 18424, containerized harness, teardown."""
    if plan.get("schema") != _SCHEMA:
        raise ValueError("invalid Stage 2 dev-tool plan")
    if plan.get("planned_repo") != _CONTAINER_WORKSPACE:
        raise ValueError("planned_repo must be container /workspace")
    host_port = int(plan["planned_disposable_llama_host_port"])
    container_name = str(plan["planned_container_name"])
    if plan.get("live_execution_blocked"):
        raise Stage2DevToolsRefusedError(
            "refused: Stage 2 live execution blockers remain (standalone live source and disposable Gate required)"
        )
    out_dir = evidence_dir or _new_evidence_dir()
    candidate_host = out_dir / "candidate"
    candidate_host.mkdir(parents=True, exist_ok=True)

    llama_argv = list(plan["disposable_server_argv"])
    launch = plan["planned_containerized_harness_launch"]
    base_url = str(launch["compose_env_overrides"]["AI_CORE_BASE_URL"])
    validate_disposable_completions_url(f"{base_url}/chat/completions")
    _assert_harness_base_url_is_disposable_gate_not_native_llama(base_url)
    _assert_not_production_gate_url(base_url)

    run_conditions = {
        "schema": "ai-core.mimo-stage2-development-tool-live/v1",
        "image_digest": _B13409_IMAGE_DIGEST,
        "image_pinned": _DISPOSABLE_IMAGE_PINNED,
        "container_name": container_name,
        "host_port": host_port,
        "cpuset_cpus": _HOST_CPUS_ALLOWED,
        "planned_repo": _CONTAINER_WORKSPACE,
        "planned_live_mimo_source_host": plan.get("planned_live_mimo_source_host"),
        "ai_core_base_url": base_url,
        "production_ai_mimo9b_touched": False,
        "host_run_task_forbidden": True,
        "stage2_complete": False,
    }
    _write_json(out_dir / "run_conditions.json", run_conditions)

    harness_receipt: dict[str, Any] = {}
    wrapper_meta: dict[str, Any] = {}
    gate_proc: subprocess.Popen[str] | None = None
    harness_launch_env_for_cleanup: dict[str, str] | None = None
    gate_host_port = int(plan["planned_disposable_gate_host_port"])
    gate_listen_host = "127.0.0.1"
    gate_root = f"http://{gate_listen_host}:{gate_host_port}"
    upstream_root = f"http://127.0.0.1:{host_port}"
    started = time.monotonic()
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
        llama_health_wait_s = _wait_server_healthy(host_root, http_get_fn=http_get_fn)
        _write_json(out_dir / "docker_meta.json", docker_meta)
        _write_json(
            out_dir / "llama_health_wait_seconds.json",
            {"seconds": llama_health_wait_s},
        )

        gate_proc = _start_disposable_gate_process(
            listen_host=gate_listen_host,
            listen_port=gate_host_port,
            upstream_root=upstream_root,
            subprocess_runner=subprocess_runner,
        )
        gate_health_wait_s = _wait_server_healthy(gate_root, http_get_fn=http_get_fn)
        _write_json(
            out_dir / "disposable_gate_meta.json",
            {
                "argv": _disposable_gate_serve_argv(
                    listen_host=gate_listen_host,
                    listen_port=gate_host_port,
                    upstream_root=upstream_root,
                ),
                "listen_host": gate_listen_host,
                "listen_port": gate_host_port,
                "upstream_root": upstream_root,
                "pid": gate_proc.pid,
                "health_wait_seconds": gate_health_wait_s,
                "not_production_model_gate_serve": True,
            },
        )

        harness_env = _harness_launch_env(plan, candidate_host=candidate_host)
        harness_launch_env_for_cleanup = harness_env
        wrapper_argv = _build_harness_wrapper_argv(plan)
        runner = subprocess_runner or subprocess.run
        wrapper_proc = runner(
            wrapper_argv,
            cwd=str(_HARNESS_ROOT),
            env=harness_env,
            capture_output=True,
            text=True,
            check=False,
        )
        redact_values: list[str] = []
        resolved_key = _resolve_compose_api_key_for_cleanup(harness_env)
        if resolved_key:
            redact_values.append(resolved_key)
        wrapper_io = _persist_wrapper_subprocess_output(
            out_dir,
            wrapper_proc,
            redact_values=redact_values,
        )
        wrapper_meta = {
            "argv": wrapper_argv,
            "returncode": wrapper_proc.returncode,
            "wrapper_script": launch["wrapper_script"],
            "mimo_candidate_host": str(candidate_host.resolve()),
            "stderr_lines": wrapper_io["stderr_lines"],
            "stdout_persisted": True,
            "stderr_persisted": True,
            "harness_error_persisted": wrapper_io["harness_error_persisted"],
        }
        _write_json(out_dir / "harness_wrapper_meta.json", wrapper_meta)

        harness_receipt = _load_candidate_harness_receipt(candidate_host)
        if harness_receipt:
            _write_json(out_dir / "harness_receipt.json", harness_receipt)
        messages = harness_receipt.get("messages") or []
        invoked = extract_invoked_tool_names_from_messages(messages)
        if messages:
            _write_json(out_dir / "messages.json", list(messages))
        _write_json(
            out_dir / "tool_invocation_observables.json",
            {"invoked_tool_names": invoked, "source": "assistant_tool_calls_in_messages"},
        )

        wall_s = round(time.monotonic() - started, 6)
        receipt = {
            "schema": _SCHEMA,
            "mode": "live",
            "equipment_class": _EQUIPMENT_CLASS,
            "stage1_inference_support": False,
            "stage2_complete": False,
            "live_9b_inference": True,
            "mimo_invoked_tools": bool(invoked),
            "invoked_tool_names": invoked,
            "production_ai_mimo9b_touched": False,
            "launch_performed": True,
            "docker_invoked": True,
            "host_run_task_invoked": False,
            "harness_container_launched": True,
            "omit_skill_tools": False,
            "planned_tools": list(_PLANNED_TOOLS),
            "planned_repo": _CONTAINER_WORKSPACE,
            "planned_live_mimo_source_host": plan.get("planned_live_mimo_source_host"),
            "ai_core_base_url": base_url,
            "disposable_gate_started": True,
            "disposable_gate_listen_port": gate_host_port,
            "evidence_dir": str(out_dir),
            "harness_status": harness_receipt.get("status"),
            "harness_wrapper_returncode": wrapper_proc.returncode,
            "wall_time_seconds": wall_s,
            "lead_authorization_required_env": _LEAD_AUTH_ENV,
            "lead_authorization_present": True,
        }
        _write_json(out_dir / "stage2_dev_tools_receipt.json", receipt)
        return receipt
    finally:
        gate_stop = _stop_disposable_gate_process(gate_proc)
        _write_json(out_dir / "disposable_gate_teardown.json", gate_stop)
        _docker_rm(container_name, docker_cmd_runner)
        cleanup = _cleanup_leftover_harness_compose(
            plan=plan,
            docker_cmd_runner=docker_cmd_runner,
            source_env=harness_launch_env_for_cleanup,
        )
        _write_json(out_dir / "harness_compose_cleanup.json", cleanup)


def execute_stage2_development_tool_run(
    *,
    env: Mapping[str, str] | None = None,
    evidence_dir: Path | None = None,
    llama_host_port: int = _PLANNED_LLAMA_HOST_PORT,
    gate_host_port: int = _PLANNED_GATE_HOST_PORT,
    docker_cmd_runner: DockerCmdRunner | None = None,
    subprocess_runner: SubprocessRunner | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Live entrypoint; refuses unless Lead authorization env is set."""
    source = os.environ if env is None else env
    if not lead_stage2_dev_tools_authorized(source):
        raise Stage2DevToolsRefusedError(
            f"refused: set {_LEAD_AUTH_ENV} to authorize Stage 2 development-tool live execution"
        )
    env_refusal = _forbidden_env_reference(source)
    if env_refusal is not None:
        raise Stage2DevToolsRefusedError(env_refusal)
    plan = prepare_stage2_development_tool_runner_dry_run(
        env=source,
        llama_host_port=llama_host_port,
        gate_host_port=gate_host_port,
    )
    if plan.get("live_execution_blocked"):
        raise Stage2DevToolsRefusedError(
            "refused: Stage 2 live execution blockers remain (see live_execution_blockers in dry-run plan)"
        )
    return orchestrate_live_stage2_development_tool_run(
        plan,
        evidence_dir=evidence_dir,
        docker_cmd_runner=docker_cmd_runner,
        subprocess_runner=subprocess_runner,
        http_get_fn=http_get_fn,
    )


def _port_in_url(base_url: str) -> int | None:
    for port in (
        _PLANNED_GATE_HOST_PORT,
        _PLANNED_LLAMA_HOST_PORT,
        *_FORBIDDEN_PRODUCTION_GATE_PORTS,
    ):
        if f":{port}" in base_url:
            return port
    return None


def _assert_not_production_gate_url(base_url: str) -> None:
    lowered = base_url.lower()
    if _PRODUCTION_GATE_CONTAINER.replace("_", "-") in lowered or "ai-core-model-gate" in lowered:
        raise ValueError("forbidden production Gate reference in base URL")
    port = _port_in_url(base_url)
    if port in _FORBIDDEN_PRODUCTION_GATE_PORTS:
        raise ValueError(f"forbidden production Gate port {port} in base URL")


def _assert_harness_base_url_is_disposable_gate_not_native_llama(base_url: str) -> None:
    if f":{_PLANNED_LLAMA_HOST_PORT}/" in base_url or base_url.rstrip("/").endswith(
        f":{_PLANNED_LLAMA_HOST_PORT}/v1"
    ):
        raise ValueError("harness must not target native disposable llama without Gate preflight fields")
    if not (
        f":{_PLANNED_GATE_HOST_PORT}/" in base_url
        or base_url.rstrip("/").endswith(f":{_PLANNED_GATE_HOST_PORT}/v1")
    ):
        raise ValueError("harness base URL must target planned disposable Gate port 18425")


def _dry_run_self_check(receipt: Mapping[str, Any]) -> None:
    required_false = (
        ("stage2_complete", False),
        ("live_9b_inference", False),
        ("mimo_invoked_tools", False),
        ("production_ai_mimo9b_touched", False),
        ("host_run_task_invoked", False),
        ("harness_container_launched", False),
        ("docker_invoked", False),
    )
    for key, expected in required_false:
        if receipt.get(key) is not expected:
            raise RuntimeError(f"dry-run self-check failed: {key} expected {expected!r}")
    if receipt.get("schema") != _SCHEMA:
        raise RuntimeError("dry-run self-check failed: schema")
    if receipt.get("mode") != "dry_run":
        raise RuntimeError("dry-run self-check failed: mode")
    if receipt.get("omit_skill_tools") is not False:
        raise RuntimeError("dry-run self-check failed: omit_skill_tools")
    tools = receipt.get("planned_tools")
    if list(_PLANNED_TOOLS) != tools:
        raise RuntimeError("dry-run self-check failed: planned_tools")
    if receipt.get("planned_disposable_llama_host_port") != _PLANNED_LLAMA_HOST_PORT:
        raise RuntimeError("dry-run self-check failed: llama host port")
    if receipt.get("planned_disposable_gate_host_port") != _PLANNED_GATE_HOST_PORT:
        raise RuntimeError("dry-run self-check failed: gate host port")
    blocker_codes = [
        str(row.get("code") or "")
        for row in (receipt.get("live_execution_blockers") or [])
        if isinstance(row, dict)
    ]
    if "DISPOSABLE_GATE_NOT_STARTED" in blocker_codes:
        raise RuntimeError(
            "dry-run self-check failed: DISPOSABLE_GATE_NOT_STARTED must not be a plan-time blocker"
        )
    if receipt.get("lead_authorization_present") is not True:
        if receipt.get("live_execution_blocked") is not True:
            raise RuntimeError(
                "dry-run self-check failed: unauthorized dry-run must keep live_execution_blocked true"
            )
    else:
        expected_blocked = len(blocker_codes) > 0
        if receipt.get("live_execution_blocked") is not expected_blocked:
            raise RuntimeError(
                "dry-run self-check failed: live_execution_blocked must match blocker list"
            )
    if receipt.get("planned_container_name") != _PLANNED_CONTAINER:
        raise RuntimeError("dry-run self-check failed: container name")
    if receipt.get("planned_image_digest_pin") != _B13409_IMAGE_DIGEST:
        raise RuntimeError("dry-run self-check failed: image digest pin")
    if receipt.get("planned_repo") != _CONTAINER_WORKSPACE:
        raise RuntimeError("dry-run self-check failed: planned_repo must be /workspace not host path")
    inspected = receipt.get("source_repository_inspected") or {}
    snapshot_inspected = receipt.get("snapshot_repository_inspected") or {}
    if snapshot_inspected.get("exists") is not True:
        raise RuntimeError("dry-run self-check failed: snapshot directory must exist")
    if inspected.get("path") != _PLANNED_SOURCE_HOST:
        raise RuntimeError("dry-run self-check failed: inspected path")
    live_source = str(receipt.get("planned_live_mimo_source_host") or "")
    if live_source != _PLANNED_CLEAN_SOURCE_HOST:
        raise RuntimeError("dry-run self-check failed: planned_live_mimo_source_host")
    snapshot = receipt.get("planned_live_source_snapshot") or {}
    if snapshot.get("exists") is not True:
        raise RuntimeError("dry-run self-check failed: planned_live_source_snapshot must exist")
    in_container = receipt.get("planned_in_container_run_task") or {}
    if in_container.get("repo") != _CONTAINER_WORKSPACE:
        raise RuntimeError("dry-run self-check failed: in-container repo")
    base_url = str(in_container.get("base_url") or "")
    _assert_harness_base_url_is_disposable_gate_not_native_llama(base_url)
    _assert_not_production_gate_url(base_url)
    launch = receipt.get("planned_containerized_harness_launch")
    if not isinstance(launch, dict):
        raise RuntimeError("dry-run self-check failed: planned_containerized_harness_launch")
    if launch.get("mimo_source_host") != _PLANNED_CLEAN_SOURCE_HOST:
        raise RuntimeError(
            "dry-run self-check failed: launch must use standalone live source host path not dirty tree"
        )
    if launch.get("mimo_source_host") == _PLANNED_SOURCE_HOST and inspected.get("clean") is False:
        raise RuntimeError("dry-run self-check failed: must not plan live against dirty working tree")
    if launch.get("harness_repo_arg") != _CONTAINER_WORKSPACE:
        raise RuntimeError("dry-run self-check failed: harness_repo_arg")
    if launch.get("mimo_compose_override") != _COMPOSE_STAGE2_GIT_OVERRIDE:
        raise RuntimeError("dry-run self-check failed: mimo_compose_override")
    git_vis = launch.get("stage2_git_container_visibility") or {}
    if git_vis.get("safe_directory_includes_workspace") is not True:
        raise RuntimeError("dry-run self-check failed: safe.directory must include /workspace")
    if git_vis.get("live_source_standalone_dotgit_directory") is not True:
        raise RuntimeError("dry-run self-check failed: standalone live source contract")
    if snapshot_inspected.get("standalone_git_dotgit_is_directory") is not True:
        raise RuntimeError("dry-run self-check failed: snapshot .git must be a directory")
    overrides = launch.get("compose_env_overrides") or {}
    harness_url = str(overrides.get("AI_CORE_BASE_URL") or "")
    _assert_harness_base_url_is_disposable_gate_not_native_llama(harness_url)
    _assert_not_production_gate_url(harness_url)
    if overrides.get("MIMO_MODEL") != STAGE1_HTTP_MODEL:
        raise RuntimeError("dry-run self-check failed: MIMO_MODEL must be bench")
    image_plan = receipt.get("planned_harness_image") or {}
    if not image_plan.get("resolved_image"):
        raise RuntimeError("dry-run self-check failed: planned harness image")
    gate_plan = receipt.get("planned_disposable_gate") or {}
    if gate_plan.get("host_port") != _PLANNED_GATE_HOST_PORT:
        raise RuntimeError("dry-run self-check failed: disposable gate port")
    if gate_plan.get("disposable_gate_started") is not False:
        raise RuntimeError("dry-run self-check failed: disposable gate must not start in dry-run")
    if gate_plan.get("implementation_present") is not True:
        raise RuntimeError("dry-run self-check failed: disposable gate implementation")
    offline = gate_plan.get("offline_self_check") or {}
    if offline.get("self_check_passed") is not True:
        raise RuntimeError("dry-run self-check failed: disposable gate offline self-check")
    if receipt.get("disposable_gate_started") is not False:
        raise RuntimeError("dry-run self-check failed: disposable_gate_started")
    preflight = receipt.get("native_llama_harness_preflight") or {}
    if preflight.get("direct_disposable_llama_insufficient_for_harness_preflight") is not True:
        raise RuntimeError("dry-run self-check failed: native llama preflight insufficiency")
    if str(receipt.get("planned_repo", "")) != _CONTAINER_WORKSPACE:
        raise RuntimeError("dry-run self-check failed: planned_repo must be /workspace")
    if not isinstance(receipt.get("planned_task_text"), str) or not receipt["planned_task_text"].strip():
        raise RuntimeError("dry-run self-check failed: planned_task_text")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 2 development-tool runner (default dry-run; live requires Lead env)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help=f"Request live disposable inference + containerized harness (requires {_LEAD_AUTH_ENV})",
    )
    args = parser.parse_args()

    if args.execute:
        try:
            receipt = execute_stage2_development_tool_run()
        except Stage2DevToolsRefusedError as exc:
            blockers: list[Mapping[str, Any]] | None = None
            if lead_stage2_dev_tools_authorized():
                try:
                    plan = prepare_stage2_development_tool_runner_dry_run()
                    blockers = list(plan.get("live_execution_blockers") or [])
                except Exception:
                    blockers = None
            receipt = stage2_dev_tools_refusal_receipt(
                reason=str(exc),
                live_execution_blockers=blockers,
            )
            print(json.dumps(receipt, ensure_ascii=False, indent=2))
            return 1
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        return 0 if receipt.get("mode") == "live" else 2

    receipt = prepare_stage2_development_tool_runner_dry_run()
    _dry_run_self_check(receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())