#!/usr/bin/env python3
"""Stage 1 dynamic-budget measurement runner (disposable llama.cpp only; lead-gated)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from runtime.mimo_stage1_gold_lock_given_input import (
        DEFAULT_GOLD_LOCK_PATH,
        DEFAULT_S12_RESULTS_DIR,
        grade_continuation_against_gold,
        load_gold_lock,
        load_s12_completion,
    )
    from runtime.mimo_stage1_given_input_disposable_wire import (
        DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
        STAGE1_LOCKED_DISPOSABLE_BASELINE,
        build_stage1_given_input_disposable_path_receipt,
    )
except ModuleNotFoundError:
    from mimo_stage1_gold_lock_given_input import (  # type: ignore[no-redef]
        DEFAULT_GOLD_LOCK_PATH,
        DEFAULT_S12_RESULTS_DIR,
        grade_continuation_against_gold,
        load_gold_lock,
        load_s12_completion,
    )
    from mimo_stage1_given_input_disposable_wire import (  # type: ignore[no-redef]
        DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
        STAGE1_LOCKED_DISPOSABLE_BASELINE,
        build_stage1_given_input_disposable_path_receipt,
    )

try:
    from runtime.mimo_stage1_b13409_reasoning_budget_wire import (
        B13409_REASONING_BUDGET_SOURCE_CITATIONS,
        CLI_OMISSION_POLICY_PER_REQUEST_CHECK,
        PER_REQUEST_BUDGET_TOKEN_PROBE_VALUES,
        T17E1_SAVED_VERBATIM_Q,
        UNKNOWN_PROBLEM_128_320_VALIDITY_PLAN,
        assemble_disposable_server_argv_per_request_budget_check,
        build_per_request_reasoning_budget_check_http_body,
        per_request_budget_wire_receipt,
    )
    from runtime.mimo_stage1_given_input_disposable_wire import (
        assemble_stage1_disposable_llama_server_argv,
    )
    from runtime.mimo_stage1_measurement_http import (
        STAGE1_HTTP_MODEL,
        build_measurement_http_request_body,
        build_verbatim_only_chat_messages,
    )
except ModuleNotFoundError:
    from mimo_stage1_b13409_reasoning_budget_wire import (  # type: ignore[no-redef]
        B13409_REASONING_BUDGET_SOURCE_CITATIONS,
        CLI_OMISSION_POLICY_PER_REQUEST_CHECK,
        PER_REQUEST_BUDGET_TOKEN_PROBE_VALUES,
        T17E1_SAVED_VERBATIM_Q,
        UNKNOWN_PROBLEM_128_320_VALIDITY_PLAN,
        assemble_disposable_server_argv_per_request_budget_check,
        build_per_request_reasoning_budget_check_http_body,
        per_request_budget_wire_receipt,
    )
    from mimo_stage1_given_input_disposable_wire import (  # type: ignore[no-redef]
        assemble_stage1_disposable_llama_server_argv,
    )
    from mimo_stage1_measurement_http import (  # type: ignore[no-redef]
        STAGE1_HTTP_MODEL,
        build_measurement_http_request_body,
        build_verbatim_only_chat_messages,
    )

_SCHEMA = "ai-core.mimo-stage1-dynamic-budget-measurement/v1"
_PER_REQUEST_BUDGET_CHECK_SCHEMA = "ai-core.mimo-per-request-reasoning-budget-token-check/v1"
_LEAD_AUTH_ENV = "MIMO_STAGE1_DYNAMIC_BUDGET_MEASUREMENT_LEAD_AUTHORIZED"
_FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS = ("ai-mimo9b",)
_PER_REQUEST_BUDGET_CHECK_CONTAINER = "mimo-bench-stage1-per-request-budget-check"
_B13409_IMAGE_DIGEST = "sha256:bb30a85b3f1963cb1b731c0dc989a6762a5e9cfbb19005796aa0ee9cd8e01ba1"
_DISPOSABLE_IMAGE_PINNED = (
    f"ghcr.io/ggml-org/llama.cpp:server-b13409@{_B13409_IMAGE_DIGEST}"
)
_HOST_CPUS_ALLOWED = "0-7"
_HOST_CPUS_FORBIDDEN_NOTE = "never bind CPUs 8-11"
_CONTAINER_PREFIX = "mimo-bench-stage1-dynamic-budget-"
_MODELS_BIND = "/home/admin1/projects/ai-core/models:/models:ro"
_HARNESS_ROOT = Path(__file__).resolve().parents[1]
DockerCmdRunner = Callable[..., subprocess.CompletedProcess[str]]
HttpPostFn = Callable[[str, dict[str, Any], float], tuple[int, dict[str, Any], float]]


class MeasurementRefusedError(RuntimeError):
    """Raised when live measurement is attempted without Lead authorization."""


def lead_measurement_authorized(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    raw = source.get(_LEAD_AUTH_ENV, "")
    return isinstance(raw, str) and raw.strip().lower() in {"1", "true", "yes", "authorized"}


def stage1_http_alignment_metadata(*, enable_thinking: bool) -> dict[str, Any]:
    extras = ["cache_prompt", "timings_per_token", "chat_template_kwargs.enable_thinking"] if enable_thinking else []
    return {
        "core_fields_match_155330Z": [
            "model=bench",
            "messages[user]=verbatim_q",
            "temperature=0.4",
            "seed=1",
            "max_tokens=1024",
            "stream=false",
        ],
        "recorded_extras_for_dynamic_budget_measurement": extras,
        "prompt_policy": "direct_verbatim_q_only",
    }


def _verbatim_items_from_gold_lock(gold_lock_path: Path | None = None) -> list[dict[str, str]]:
    gold_lock = load_gold_lock(gold_lock_path)
    return [
        {"item_id": item["id"], "verbatim_q": str(item["verbatim_q"])}
        for item in gold_lock["included_items"]
    ]


def prepare_dynamic_budget_measurement_dry_run(
    *,
    gold_lock_path: Path | None = None,
    completion_max_tokens: int = DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
    enable_thinking: bool = True,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble measurement plan and receipts without launching llama-server."""
    if type(completion_max_tokens) is not int or completion_max_tokens < 1:
        raise ValueError("invalid completion_max_tokens")
    source = os.environ if env is None else env
    items = _verbatim_items_from_gold_lock(gold_lock_path)
    verbatim_questions = [row["verbatim_q"] for row in items]
    path_receipt = build_stage1_given_input_disposable_path_receipt(
        verbatim_questions=verbatim_questions,
        enable_thinking=enable_thinking,
        completion_max_tokens=completion_max_tokens,
        env=source,
    )
    http_alignment = stage1_http_alignment_metadata(enable_thinking=enable_thinking)
    item_runs: list[dict[str, Any]] = []
    for index, row in enumerate(items):
        budget = path_receipt["per_item_server_restart_schedule"]["items"][index][
            "server_cli_reasoning_budget_intent"
        ]
        argv_bundle = path_receipt["disposable_llama_server_argv"][index]
        http_preview = build_measurement_http_request_body(
            verbatim_question=row["verbatim_q"],
            enable_thinking=enable_thinking,
        )
        item_runs.append(
            {
                "item_id": row["item_id"],
                "verbatim_q": row["verbatim_q"],
                "server_cli_reasoning_budget_intent": budget,
                "disposable_server_argv": argv_bundle["argv"],
                "http_request_preview": http_preview,
                "http_alignment": http_alignment,
                "grading_policy": "independent_gold_after_generation_only",
            }
        )

    return {
        "schema": _SCHEMA,
        "mode": "dry_run",
        "launch_performed": False,
        "lead_authorization_required_env": _LEAD_AUTH_ENV,
        "lead_authorization_present": lead_measurement_authorized(source),
        "recorded_only": True,
        "application_claimed": False,
        "dynamic_thinking_budget_policy": "CONNECTED_NOT_MEASURED",
        "forbidden": {
            "per_request_reasoning_budget": True,
            "fixed_budget_32": True,
            "production_ai_mimo9b": True,
            "s12_baseline_remeasure": True,
            "host_cpus_8_11": True,
        },
        "comparison_baseline": {
            "reuse_saved_s12_completions": True,
            "s12_results_dir": str(DEFAULT_S12_RESULTS_DIR),
            "remeasure_s12_forbidden": True,
        },
        "runtime": {
            "image": STAGE1_LOCKED_DISPOSABLE_BASELINE["image"],
            "image_pinned": _DISPOSABLE_IMAGE_PINNED,
            "image_digest": _B13409_IMAGE_DIGEST,
            "docker_cpuset": _HOST_CPUS_ALLOWED,
            "docker_cpuset_note": STAGE1_LOCKED_DISPOSABLE_BASELINE["docker_cpuset_note"],
            "threads": STAGE1_LOCKED_DISPOSABLE_BASELINE["threads"],
            "ctx_size": STAGE1_LOCKED_DISPOSABLE_BASELINE["ctx_size"],
            "kv_cache": STAGE1_LOCKED_DISPOSABLE_BASELINE["cache_type_k"],
            "flash_attn": STAGE1_LOCKED_DISPOSABLE_BASELINE["flash_attn"],
            "ubatch_size": STAGE1_LOCKED_DISPOSABLE_BASELINE["ubatch_size"],
            "mixed_set_server_mode": path_receipt["mixed_set_server_mode"],
            "planning_completion_max_tokens": completion_max_tokens,
        },
        "gold_lock_path": str(gold_lock_path or DEFAULT_GOLD_LOCK_PATH),
        "item_count": len(items),
        "path_receipt": path_receipt,
        "item_runs": item_runs,
        "live_orchestration_available": True,
    }


def _new_evidence_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return _HARNESS_ROOT / "evidence" / f"stage1_dynamic_budget_measurement_{stamp}"


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_resources() -> dict[str, Any]:
    snap: dict[str, Any] = {}
    meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
    for line in meminfo.splitlines():
        if line.startswith(("MemAvailable:", "SwapFree:", "MemTotal:", "SwapTotal:")):
            key, value = line.split(":", 1)
            snap[key.strip()] = int(value.strip().split()[0])
    psi = Path("/proc/pressure/memory")
    if psi.is_file():
        snap["psi_memory"] = psi.read_text(encoding="utf-8").strip()
    return snap


def _default_http_post(url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any], float]:
    started = time.monotonic()
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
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


def _run_docker_cmd(
    argv: list[str],
    *,
    docker_cmd_runner: DockerCmdRunner | None,
    timeout_s: float | None = None,
) -> subprocess.CompletedProcess[str]:
    for token in _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS:
        if token in " ".join(argv):
            raise MeasurementRefusedError(f"refused: forbidden production reference in docker argv ({token})")
    runner = docker_cmd_runner or subprocess.run
    return runner(argv, capture_output=True, text=True, check=False, **({"timeout":timeout_s} if timeout_s is not None else {}))


def _diagnostic_require_absent(container_name,docker_cmd_runner):
    state=_run_docker_cmd(["docker","ps","-a","--filter",f"name=^/{container_name}$","--format","{{.ID}}"],
        docker_cmd_runner=docker_cmd_runner,timeout_s=8)
    if state.returncode!=0 or state.stdout.strip():
        raise MeasurementRefusedError("disposable diagnostic name occupied or unknown; no removal")


def _diagnostic_remove_owned(container_id,docker_cmd_runner):
    if not isinstance(container_id,str) or not re.fullmatch(r"[a-f0-9]{64}",container_id):
        raise MeasurementRefusedError("diagnostic disposable identity unknown; no removal")
    state=_run_docker_cmd(["docker","inspect","--format","{{.Id}} {{.Image}}",container_id],
        docker_cmd_runner=docker_cmd_runner,timeout_s=8)
    if state.returncode!=0 or state.stdout.strip()!=f"{container_id} {_B13409_IMAGE_DIGEST}":
        raise MeasurementRefusedError("diagnostic disposable identity changed; no removal")
    removal=_run_docker_cmd(["docker","rm","-f",container_id],docker_cmd_runner=docker_cmd_runner,timeout_s=20)
    if removal.returncode!=0:raise MeasurementRefusedError("diagnostic exact disposable cleanup unverified")


def _diagnostic_log_snapshot(container_id, docker_cmd_runner):
    """Same exact disposable only; bounded separate streams, no raw persistence."""
    if not isinstance(container_id,str) or not re.fullmatch(r"[a-f0-9]{64}",container_id):
        return None
    try:
        state = _run_docker_cmd(["docker","inspect","--format","{{.Id}} {{.Image}} {{.State.Running}}",container_id],
            docker_cmd_runner=docker_cmd_runner, timeout_s=8)
        if state.returncode!=0 or state.stdout.strip()!=f"{container_id} {_B13409_IMAGE_DIGEST} true":return None
        logs = _run_docker_cmd(["docker","logs","--tail","8192",container_id],
            docker_cmd_runner=docker_cmd_runner, timeout_s=8)
        if logs.returncode!=0:return None
        streams=(logs.stdout,logs.stderr)
        if any(not isinstance(v,str) or len(v.encode('utf-8',errors='replace'))>2*1024*1024 for v in streams):return None
        return streams
    except (OSError,ValueError,TypeError,subprocess.TimeoutExpired):return None


class _DiagnosticNoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None


def _diagnostic_http_post(url,body,timeout):
    # Same native HTTP body serialization as the original runner, but the
    # optional evidence route must not redirect or proxy a request.
    started=time.monotonic();data=json.dumps(body).encode('utf-8')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),_DiagnosticNoRedirect())
    req=urllib.request.Request(url,data=data,headers={"Content-Type":"application/json"},method="POST")
    try:
        with opener.open(req,timeout=min(timeout,180)) as response:
            lengths=response.headers.get_all('Content-Length',[]);encodings=response.headers.get_all('Transfer-Encoding',[])
            if (len(lengths)>1 or len(encodings)>1 or lengths and encodings
                    or encodings and encodings[0].strip().lower()!='chunked'
                    or lengths and not re.fullmatch(r'[0-9]{1,10}',lengths[0].strip())):raise ValueError('diagnostic response framing')
            raw=response.read(2*1024*1024+1)
            if (len(raw)>2*1024*1024 or lengths and len(raw)!=int(lengths[0])):raise ValueError('diagnostic response limit or framing')
            return response.status,json.loads(raw),time.monotonic()-started
    except urllib.error.HTTPError as error:
        return error.code,{},time.monotonic()-started


def _diagnostic_native_idle(root,http_get_fn):
    try:
        def get(path):
            if http_get_fn is not None:
                status,raw=http_get_fn(root+path,3)
            else:
                op=urllib.request.build_opener(urllib.request.ProxyHandler({}),_DiagnosticNoRedirect())
                with op.open(root+path,timeout=3) as response:
                    status,raw=response.status,response.read(65537)
            if status!=200 or len(raw)>65536:raise ValueError
            return json.loads(raw)
        props=get('/props');slots=get('/slots')
        return (isinstance(props,dict) and type(props.get('total_slots')) is int
                and props['total_slots']==1 and isinstance(slots,list) and len(slots)==1
                and isinstance(slots[0],dict) and slots[0].get('is_processing') is False)
    except (OSError,ValueError,TypeError,AttributeError):return False


def _docker_rm(container_name: str, docker_cmd_runner: DockerCmdRunner | None) -> None:
    _run_docker_cmd(["docker", "rm", "-f", container_name], docker_cmd_runner=docker_cmd_runner)


def _docker_logs(container_name: str, docker_cmd_runner: DockerCmdRunner | None) -> str:
    """Collect only transient trace input via the existing guarded Docker runner."""
    proc = _run_docker_cmd(["docker", "logs", container_name], docker_cmd_runner=docker_cmd_runner)
    if proc.returncode != 0:
        raise RuntimeError("disposable Docker trace collection failed")
    # Docker preserves stdout/stderr separately here; no raw log is persisted.
    return "\n".join(value for value in (proc.stdout, proc.stderr) if value)


def _docker_server_args(llama_argv: list[str], *, trace_logging: bool = False, reasoning_diagnostic: bool = False) -> list[str]:
    if not llama_argv or llama_argv[0] != "/app/llama-server":
        raise ValueError("expected /app/llama-server argv prefix")
    args = list(llama_argv[1:])
    cleaned: list[str] = []
    skip = False
    for index, token in enumerate(args):
        if skip:
            skip = False
            continue
        if token in {"--host", "--port"}:
            skip = True
            continue
        cleaned.append(token)
    if reasoning_diagnostic:
        # DEBUG=5 is needed to distinguish sampler prefill acceptance from gen.
        # Only the explicit fixed-public-case diagnostic enables this.
        cleaned.extend(["--log-verbosity", "5"])
    elif trace_logging:
        # llama.cpp b13409 (e2dd959de) common/arg.cpp, common/log.h: TRACE=4.
        cleaned.extend(["--log-verbosity", "4"])
    cleaned.extend(["-a", "bench", "--host", "0.0.0.0", "--port", "8080"])
    return cleaned


def _build_per_request_budget_check_llama_argv(
    *,
    env: Mapping[str, str] | None,
    enable_thinking: bool,
) -> list[str]:
    argv_bundle = assemble_stage1_disposable_llama_server_argv(
        reasoning_budget_intent=0,
        enable_thinking=enable_thinking,
        omit_cli_reasoning_budget=True,
        env=env,
    )
    stripped = assemble_disposable_server_argv_per_request_budget_check(
        llama_server_argv=argv_bundle["argv"],
    )
    llama_argv = stripped["argv"]
    if "--reasoning-budget" in llama_argv:
        raise RuntimeError("per-request check argv must omit CLI --reasoning-budget")
    return llama_argv


def _preview_docker_run_argv(
    *,
    container_name: str,
    host_port: int,
    llama_server_argv: list[str],
    trace_logging: bool = False,
    reasoning_diagnostic: bool = False,
) -> list[str]:
    return [
        "docker",
        "run",
        "-d",
        *(["--pull", "never"] if reasoning_diagnostic else []),
        "--cpuset-cpus",
        _HOST_CPUS_ALLOWED,
        "--name",
        container_name,
        "-p",
        f"127.0.0.1:{host_port}:8080",
        "-v",
        _MODELS_BIND,
        _DISPOSABLE_IMAGE_PINNED,
        *_docker_server_args(llama_server_argv, trace_logging=trace_logging, reasoning_diagnostic=reasoning_diagnostic),
    ]


def _per_request_budget_runtime_metadata(*, host_port: int) -> dict[str, Any]:
    return {
        "endpoint": "/v1/chat/completions",
        "health_path": "/health",
        "image_digest": _B13409_IMAGE_DIGEST,
        "image_pinned": _DISPOSABLE_IMAGE_PINNED,
        "docker_cpuset": _HOST_CPUS_ALLOWED,
        "host_publish": f"127.0.0.1:{host_port}:8080",
        "container_bind": {"host": "0.0.0.0", "port": 8080},
        "model_alias": "bench",
    }


def _extract_per_request_completion_observables(completion: Mapping[str, Any]) -> dict[str, Any]:
    choice = (completion.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    reasoning_raw = message.get("reasoning_content")
    if reasoning_raw is None:
        reasoning_raw = message.get("reasoning", "")
    reasoning_text = reasoning_raw if isinstance(reasoning_raw, str) else str(reasoning_raw or "")
    usage = completion.get("usage") or {}
    completion_tokens = usage.get("completion_tokens")
    observables: dict[str, Any] = {
        "finish_reason": choice.get("finish_reason"),
        "reasoning_content_chars": len(reasoning_text),
        "completion_tokens": completion_tokens,
        "usage_keys_present": sorted(usage.keys()) if isinstance(usage, dict) else [],
    }
    if "reasoning_tokens" in usage:
        observables["usage_reasoning_tokens_recorded_only_not_invented"] = usage.get("reasoning_tokens")
    return observables


def prepare_per_request_reasoning_budget_token_check_dry_run(
    *,
    verbatim_question: str | None = None,
    reasoning_budget_tokens: int | None = None,
    item_id: str = "T17e1",
    enable_thinking: bool = True,
    env: Mapping[str, str] | None = None,
    host_port: int = 18710,
    trace_diagnostics: bool = False,
) -> dict[str, Any]:
    """1-item per-request budget observation plan (no docker, no POST; CLI budget omitted)."""
    source = os.environ if env is None else env
    question = T17E1_SAVED_VERBATIM_Q if verbatim_question is None else verbatim_question
    if type(trace_diagnostics) is not bool or trace_diagnostics and (question!=T17E1_SAVED_VERBATIM_Q or enable_thinking is not True):
        raise MeasurementRefusedError("trace diagnostic fixed public case only")
    token_values = (
        (reasoning_budget_tokens,)
        if reasoning_budget_tokens is not None
        else PER_REQUEST_BUDGET_TOKEN_PROBE_VALUES
    )
    llama_argv = _build_per_request_budget_check_llama_argv(env=source, enable_thinking=enable_thinking)
    container_llama_argv = _docker_server_args(llama_argv,reasoning_diagnostic=trace_diagnostics)
    docker_run_argv = _preview_docker_run_argv(
        container_name=_PER_REQUEST_BUDGET_CHECK_CONTAINER,
        host_port=host_port,
        llama_server_argv=llama_argv,
        reasoning_diagnostic=trace_diagnostics,
    )
    http_probes: list[dict[str, Any]] = []
    for tokens in token_values:
        if type(tokens) is not int:
            raise ValueError("reasoning_budget_tokens must be int")
        body = build_per_request_reasoning_budget_check_http_body(
            verbatim_question=question,
            reasoning_budget_tokens=tokens,
            enable_thinking=enable_thinking,
        )
        http_probes.append(
            {
                "reasoning_budget_tokens": tokens,
                "http_request_body": body,
                "wire_receipt": per_request_budget_wire_receipt(reasoning_budget_tokens=tokens),
            }
        )
    primary_tokens = http_probes[0]["reasoning_budget_tokens"]
    return {
        "schema": _PER_REQUEST_BUDGET_CHECK_SCHEMA,
        "mode": "dry_run",
        "launch_performed": False,
        "trace_diagnostics": trace_diagnostics,
        "live_post_performed": False,
        "live_execute_available": True,
        "lead_authorization_required_env": _LEAD_AUTH_ENV,
        "lead_authorization_present": lead_measurement_authorized(source),
        "recorded_only": True,
        "application_claimed": False,
        "claimed_applied": False,
        "item_id": item_id,
        "verbatim_question": question,
        "reasoning_budget_tokens": primary_tokens,
        "http_request_body": http_probes[0]["http_request_body"],
        "http_probes": http_probes,
        "llama_server_argv": llama_argv,
        "docker_container_llama_argv": container_llama_argv,
        "disposable_server_argv": llama_argv,
        "docker_run_argv_preview": docker_run_argv,
        "cli_reasoning_budget_omitted": True,
        "cli_omission_policy": CLI_OMISSION_POLICY_PER_REQUEST_CHECK,
        "b13409_source": B13409_REASONING_BUDGET_SOURCE_CITATIONS,
        "wire_receipt": http_probes[0]["wire_receipt"],
        "unknown_problem_128_320_plan": UNKNOWN_PROBLEM_128_320_VALIDITY_PLAN,
        "runtime": _per_request_budget_runtime_metadata(host_port=host_port),
        "forbidden": {
            "legacy_reasoning_budget_field": True,
            "cli_reasoning_budget_on_this_path": True,
            "production_ai_mimo9b": True,
            "sixteen_item_remeasure": True,
            "wrong_field_t17e1_mechanism_remeasure": True,
        },
        "dynamic_thinking_budget_policy": "CONNECTED_NOT_MEASURED",
    }


def orchestrate_live_per_request_reasoning_budget_token_check(
    plan: Mapping[str, Any],
    *,
    evidence_dir: Path | None = None,
    enable_thinking: bool = True,
    host_port: int = 18710,
    docker_cmd_runner: DockerCmdRunner | None = None,
    http_post_fn: HttpPostFn | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Bounded 1-item disposable live check (caller must enforce Lead authorization)."""
    if plan.get("schema") != _PER_REQUEST_BUDGET_CHECK_SCHEMA:
        raise ValueError("invalid per-request budget check plan")
    trace_diagnostics=plan.get("trace_diagnostics",False)
    if type(trace_diagnostics) is not bool:raise MeasurementRefusedError("invalid trace diagnostic mode")
    if trace_diagnostics:
        # Debug logs can include template content. Restrict to exact existing
        # public exercise and canonical bodies; no arbitrary private prompts.
        if (plan.get("verbatim_question")!=T17E1_SAVED_VERBATIM_Q or enable_thinking is not True
                or http_post_fn is not None or plan.get("llama_server_argv")!=_build_per_request_budget_check_llama_argv(env={},enable_thinking=True)
                or not isinstance(plan.get("http_probes"),list)
                or not plan["http_probes"] or len(plan["http_probes"])>2
                or any(row.get("reasoning_budget_tokens") not in PER_REQUEST_BUDGET_TOKEN_PROBE_VALUES
                    or row.get("http_request_body")!=build_per_request_reasoning_budget_check_http_body(
                        verbatim_question=T17E1_SAVED_VERBATIM_Q,
                        reasoning_budget_tokens=row["reasoning_budget_tokens"],enable_thinking=True)
                    for row in plan["http_probes"])):
            raise MeasurementRefusedError("trace diagnostic fixed public case and native transport only")
        try:
            from .mimo_stage1_reasoning_observer import build_request_reasoning_diagnostic
        except ImportError:
            from mimo_stage1_reasoning_observer import build_request_reasoning_diagnostic
    out_dir = evidence_dir or (
        _HARNESS_ROOT
        / "evidence"
        / f"stage1_per_request_reasoning_budget_tokens_check_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    post_fn = _diagnostic_http_post if trace_diagnostics else http_post_fn or _default_http_post
    llama_argv = list(plan["llama_server_argv"])
    run_conditions = {
        "schema": "ai-core.stage1-per-request-reasoning-budget-tokens-live/v1",
        "item_id": plan.get("item_id"),
        "verbatim_source": "T17e1_saved_verbatim_q_text_only",
        "image_pinned": _DISPOSABLE_IMAGE_PINNED,
        "image_digest": _B13409_IMAGE_DIGEST,
        "cpuset": _HOST_CPUS_ALLOWED,
        "cli_reasoning_budget_omitted": True,
        "http_probes": [row["reasoning_budget_tokens"] for row in plan["http_probes"]],
        "claimed_applied": False,
        "trace_diagnostics": trace_diagnostics,
        "stage1_complete": False,
        "production_untouched": True,
        "forbidden_legacy_reasoning_budget": True,
        "remeasure_banned_dirs": UNKNOWN_PROBLEM_128_320_VALIDITY_PLAN.get("remeasure_banned", []),
    }
    _write_json(out_dir / "run_conditions.json", run_conditions)
    _write_json(out_dir / "docker_container_llama_argv.json", plan["docker_container_llama_argv"])

    container_name = _PER_REQUEST_BUDGET_CHECK_CONTAINER
    probe_results: list[dict[str, Any]] = []
    docker_meta: dict[str, Any] | None = None
    health_wait_s = 0.0
    diagnostic_container_id=None
    try:
        if trace_diagnostics:_diagnostic_require_absent(container_name,docker_cmd_runner)
        else:_docker_rm(container_name, docker_cmd_runner)
        docker_meta = _docker_run_disposable(
            container_name=container_name,
            host_port=host_port,
            server_argv=llama_argv,
            docker_cmd_runner=docker_cmd_runner,
            reasoning_diagnostic=trace_diagnostics,
        )
        if docker_meta["returncode"] != 0:
            if trace_diagnostics:raise MeasurementRefusedError("diagnostic disposable launch unverified; no name-based removal")
            raise RuntimeError(f"docker run failed: {docker_meta['stderr']}")
        if trace_diagnostics:
            diagnostic_container_id=docker_meta.get("stdout","").strip()
            if not re.fullmatch(r"[a-f0-9]{64}",diagnostic_container_id):raise MeasurementRefusedError("diagnostic launch identity unknown")
        host_root = f"http://127.0.0.1:{host_port}"
        api_base = f"{host_root}/v1"
        health_wait_s = _wait_server_healthy(host_root, http_get_fn=http_get_fn, **({"timeout_s":60.0} if trace_diagnostics else {}))
        chat_url = f"{api_base}/chat/completions"
        for probe in plan["http_probes"]:
            body = dict(probe["http_request_body"])
            if "reasoning_budget" in body:
                raise RuntimeError("legacy reasoning_budget must not be sent")
            tokens = probe["reasoning_budget_tokens"]
            _write_json(out_dir / f"request_tokens_{tokens}.json", body)
            if trace_diagnostics:
                container_id=diagnostic_container_id
                idle_before=_diagnostic_native_idle(host_root,http_get_fn)
                trace_before=_diagnostic_log_snapshot(container_id,docker_cmd_runner)
                if not idle_before or trace_before is None:
                    raise MeasurementRefusedError("diagnostic pre-request idle or exact trace readback unverified; no submission")
            status, completion, http_wall = post_fn(chat_url, body, 7200.0)
            _write_json(out_dir / f"response_tokens_{tokens}.json", completion)
            observables = _extract_per_request_completion_observables(completion)
            diagnostic=None
            if trace_diagnostics:
                trace_after=_diagnostic_log_snapshot(container_id,docker_cmd_runner)
                idle_after=_diagnostic_native_idle(host_root,http_get_fn)
                diagnostic=build_request_reasoning_diagnostic(body=body,response=completion,status=status,
                    container_id=container_id,before=trace_before,after=trace_after,
                    idle_before=idle_before,idle_after=idle_after,default_http_transport=True)
                # Store only content-free source/trace observation, not raw logs.
                _write_json(out_dir/f"reasoning_diagnostic_tokens_{tokens}.json",diagnostic)
            probe_results.append(
                {
                    "reasoning_budget_tokens": tokens,
                    "http_status": status,
                    "http_chat_url": chat_url,
                    "http_wall_seconds": round(http_wall, 3),
                    "observables": observables,
                    **({"reasoning_diagnostic":diagnostic} if diagnostic is not None else {}),
                }
            )
            if trace_diagnostics and (status!=200 or trace_after is None or not idle_after):
                # The completed response/unknown evidence is preserved, but do
                # not begin another independent probe after unsafe readback.
                break
    finally:
        if trace_diagnostics:
            if diagnostic_container_id is not None:_diagnostic_remove_owned(diagnostic_container_id,docker_cmd_runner)
        else:_docker_rm(container_name, docker_cmd_runner)

    summary = {
        "probe_count": len(probe_results),
        "health_wait_seconds": round(health_wait_s, 3) if probe_results else None,
        "claimed_applied": False,
        "evidence_dir": str(out_dir),
    }
    _write_json(out_dir / "probe_summary.json", summary)
    return {
        "schema": _PER_REQUEST_BUDGET_CHECK_SCHEMA,
        "mode": "live",
        "launch_performed": True,
        "live_post_performed": True,
        "claimed_applied": False,
        "application_claimed": False,
        "dynamic_thinking_budget_policy": "CONNECTED_NOT_MEASURED",
        "evidence_dir": str(out_dir),
        "probe_results": probe_results,
        "docker_run": docker_meta,
        "summary": summary,
    }


def execute_per_request_reasoning_budget_token_check(
    *,
    verbatim_question: str | None = None,
    item_id: str = "T17e1",
    enable_thinking: bool = True,
    env: Mapping[str, str] | None = None,
    evidence_dir: Path | None = None,
    docker_cmd_runner: DockerCmdRunner | None = None,
    http_post_fn: HttpPostFn | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
    host_port: int = 18710,
    trace_diagnostics: bool = False,
) -> dict[str, Any]:
    """1-item per-request reasoning_budget_tokens live check (refuses without Lead auth)."""
    source = os.environ if env is None else env
    if not lead_measurement_authorized(source):
        raise MeasurementRefusedError(
            f"refused: set {_LEAD_AUTH_ENV} to authorize per-request reasoning budget token check"
        )
    for _key, value in source.items():
        if any(token in str(value).lower() for token in _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS):
            raise MeasurementRefusedError("refused: production ai-mimo9b reference detected in env")
    plan = prepare_per_request_reasoning_budget_token_check_dry_run(
        verbatim_question=verbatim_question,
        item_id=item_id,
        enable_thinking=enable_thinking,
        env=source,
        host_port=host_port,
        trace_diagnostics=trace_diagnostics,
    )
    return orchestrate_live_per_request_reasoning_budget_token_check(
        plan,
        evidence_dir=evidence_dir,
        enable_thinking=enable_thinking,
        host_port=host_port,
        docker_cmd_runner=docker_cmd_runner,
        http_post_fn=http_post_fn,
        http_get_fn=http_get_fn,
    )


def _docker_run_disposable(
    *,
    container_name: str,
    host_port: int,
    server_argv: list[str],
    docker_cmd_runner: DockerCmdRunner | None,
    trace_logging: bool = False,
    reasoning_diagnostic: bool = False,
) -> dict[str, Any]:
    if any(token in container_name for token in _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS):
        raise MeasurementRefusedError("refused: forbidden production container name")
    argv = _preview_docker_run_argv(
        container_name=container_name,
        host_port=host_port,
        llama_server_argv=server_argv,
        trace_logging=trace_logging,
        reasoning_diagnostic=reasoning_diagnostic,
    )
    proc = _run_docker_cmd(argv, docker_cmd_runner=docker_cmd_runner)
    return {
        "argv": argv,
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "").strip(),
        "stderr": (proc.stderr or "").strip(),
        "host_port": host_port,
        "image_pinned": _DISPOSABLE_IMAGE_PINNED,
        "cpuset_cpus": _HOST_CPUS_ALLOWED,
        "cpus_forbidden": _HOST_CPUS_FORBIDDEN_NOTE,
        "container_server_bind": {"host": "0.0.0.0", "port": 8080},
    }


def _wait_server_healthy(
    base_url: str,
    *,
    timeout_s: float = 900.0,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
) -> float:
    started = time.monotonic()
    get_fn = http_get_fn
    if get_fn is None:
        def _get(url: str, timeout: float) -> tuple[int, str]:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.status, response.read().decode("utf-8", errors="replace")

        get_fn = _get
    while time.monotonic() - started < timeout_s:
        try:
            status, _body = get_fn(f"{base_url}/health", 5.0)
            if status == 200:
                return time.monotonic() - started
        except (urllib.error.URLError, TimeoutError, ConnectionResetError):
            pass
        time.sleep(1.0)
    raise TimeoutError(f"llama-server health not ready at {base_url}")


def build_s12_saved_baseline_grades(
    *,
    gold_lock_path: Path | None = None,
    s12_results_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Regrade saved S1-2 completions (no live S1-2 inference)."""
    gold_lock = load_gold_lock(gold_lock_path)
    results_dir = s12_results_dir or DEFAULT_S12_RESULTS_DIR
    rows: list[dict[str, Any]] = []
    for item in gold_lock["included_items"]:
        item_id = item["id"]
        message = load_s12_completion(item_id, results_dir=results_dir)
        text = str(message.get("content") or "")
        grade = grade_continuation_against_gold(item, text)
        grade["baseline_source"] = "saved_s12_completion_no_remeasure"
        rows.append(grade)
    return rows


def orchestrate_live_dynamic_budget_measurement(
    plan: Mapping[str, Any],
    *,
    evidence_dir: Path | None = None,
    enable_thinking: bool = True,
    host_port: int = 18710,
    docker_cmd_runner: DockerCmdRunner | None = None,
    http_post_fn: HttpPostFn | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
    gold_lock_path: Path | None = None,
    s12_results_dir: Path | None = None,
) -> dict[str, Any]:
    """Bounded disposable live orchestration (caller must enforce Lead authorization)."""
    if plan.get("schema") != _SCHEMA:
        raise ValueError("invalid measurement plan")
    out_dir = evidence_dir or _new_evidence_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    post_fn = http_post_fn or _default_http_post

    run_conditions = {
        "schema": "ai-core.stage1-dynamic-budget-measurement-live/v1",
        "image": STAGE1_LOCKED_DISPOSABLE_BASELINE["image"],
        "image_pinned": _DISPOSABLE_IMAGE_PINNED,
        "image_digest": _B13409_IMAGE_DIGEST,
        "cpuset": _HOST_CPUS_ALLOWED,
        "cpus_forbidden": _HOST_CPUS_FORBIDDEN_NOTE,
        "per_item_server_restart": True,
            "http_model": STAGE1_HTTP_MODEL,
        "http_alignment": stage1_http_alignment_metadata(enable_thinking=enable_thinking),
        "dynamic_thinking_budget_policy": "CONNECTED_NOT_MEASURED",
        "stage1_complete": False,
        "production_untouched": True,
        "forbidden_per_request_reasoning_budget": True,
        "forbidden_fixed_budget_32": True,
    }
    _write_json(out_dir / "run_conditions.json", run_conditions)

    resources_before = _read_resources()
    _write_json(out_dir / "resources_before.json", resources_before)
    run_started = time.monotonic()

    item_results: list[dict[str, Any]] = []
    docker_invocations = 0
    for index, item_run in enumerate(plan["item_runs"]):
        item_id = item_run["item_id"]
        container_name = f"{_CONTAINER_PREFIX}{index}"
        item_started = time.monotonic()
        docker_meta: dict[str, Any] | None = None
        try:
            _docker_rm(container_name, docker_cmd_runner)
            docker_meta = _docker_run_disposable(
                container_name=container_name,
                host_port=host_port,
                server_argv=item_run["disposable_server_argv"],
                docker_cmd_runner=docker_cmd_runner,
            )
            docker_invocations += 1
            if docker_meta["returncode"] != 0:
                raise RuntimeError(f"docker run failed for {item_id}: {docker_meta['stderr']}")
            host_root = f"http://127.0.0.1:{host_port}"
            api_base = f"{host_root}/v1"
            health_wait_s = _wait_server_healthy(host_root, http_get_fn=http_get_fn)
            http_body = build_measurement_http_request_body(
                verbatim_question=str(item_run["verbatim_q"]),
                enable_thinking=enable_thinking,
            )
            _write_json(out_dir / f"item_{index:02d}_{item_id.replace(':', '_')}_request.json", http_body)
            chat_url = f"{api_base}/chat/completions"
            status, completion, http_wall = post_fn(
                chat_url,
                http_body,
                7200.0,
            )
            _write_json(out_dir / f"item_{index:02d}_response.json", completion)
            choice = (completion.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = str(message.get("content") or "")
            usage = completion.get("usage") or {}
            grade = grade_measurement_outputs(gold_lock_path, item_id, content)
            item_results.append(
                {
                    "item_id": item_id,
                    "server_cli_reasoning_budget_intent": item_run["server_cli_reasoning_budget_intent"],
                    "http_status": status,
                    "http_chat_url": chat_url,
                    "http_wall_seconds": round(http_wall, 3),
                    "health_wait_seconds": round(health_wait_s, 3),
                    "item_wall_seconds_including_restart": round(time.monotonic() - item_started, 3),
                    "usage": usage,
                    "grade": grade,
                    "docker_run": docker_meta,
                }
            )
        finally:
            _docker_rm(container_name, docker_cmd_runner)
            docker_invocations += 1

    resources_after = _read_resources()
    _write_json(out_dir / "resources_after.json", resources_after)
    s12_baseline = build_s12_saved_baseline_grades(
        gold_lock_path=gold_lock_path,
        s12_results_dir=s12_results_dir,
    )
    _write_json(out_dir / "s12_saved_baseline_grades.json", s12_baseline)

    summary = {
        "item_count": len(item_results),
        "dynamic_pass_count": sum(1 for row in item_results if row["grade"].get("pass")),
        "s12_baseline_pass_count": sum(1 for row in s12_baseline if row.get("pass")),
        "wall_time_seconds_including_restarts": round(time.monotonic() - run_started, 3),
        "docker_invocations": docker_invocations,
        "evidence_dir": str(out_dir),
    }
    _write_json(out_dir / "measurement_summary.json", summary)

    return {
        "schema": _SCHEMA,
        "mode": "live",
        "launch_performed": True,
        "recorded_only": False,
        "application_claimed": False,
        "dynamic_thinking_budget_policy": "CONNECTED_NOT_MEASURED",
        "evidence_dir": str(out_dir),
        "item_results": item_results,
        "s12_saved_baseline_grades": s12_baseline,
        "summary": summary,
        "docker_invocations": docker_invocations,
    }


def execute_dynamic_budget_measurement(
    *,
    gold_lock_path: Path | None = None,
    completion_max_tokens: int = DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
    enable_thinking: bool = True,
    env: Mapping[str, str] | None = None,
    evidence_dir: Path | None = None,
    docker_cmd_runner: DockerCmdRunner | None = None,
    http_post_fn: HttpPostFn | None = None,
    http_get_fn: Callable[[str, float], tuple[int, str]] | None = None,
    s12_results_dir: Path | None = None,
    host_port: int = 18710,
) -> dict[str, Any]:
    """Live measurement entrypoint (refuses unless Lead authorization env is set)."""
    source = os.environ if env is None else env
    if not lead_measurement_authorized(source):
        raise MeasurementRefusedError(
            f"refused: set {_LEAD_AUTH_ENV} to authorize bounded dynamic-budget measurement"
        )
    for _key, value in source.items():
        if any(token in str(value).lower() for token in _FORBIDDEN_PRODUCTION_CONTAINER_SUBSTRINGS):
            raise MeasurementRefusedError("refused: production ai-mimo9b reference detected in env")
    plan = prepare_dynamic_budget_measurement_dry_run(
        gold_lock_path=gold_lock_path,
        completion_max_tokens=completion_max_tokens,
        enable_thinking=enable_thinking,
        env=source,
    )
    return orchestrate_live_dynamic_budget_measurement(
        plan,
        evidence_dir=evidence_dir,
        enable_thinking=enable_thinking,
        host_port=host_port,
        docker_cmd_runner=docker_cmd_runner,
        http_post_fn=http_post_fn,
        http_get_fn=http_get_fn,
        gold_lock_path=gold_lock_path,
        s12_results_dir=s12_results_dir,
    )


def grade_measurement_outputs(
    gold_lock_path: Path | None,
    item_id: str,
    generated_text: str,
) -> dict[str, Any]:
    """Post-generation independent grading only (not part of prompts)."""
    gold_lock = load_gold_lock(gold_lock_path)
    by_id = {item["id"]: item for item in gold_lock["included_items"]}
    if item_id not in by_id:
        raise ValueError("unknown item_id")
    return grade_continuation_against_gold(by_id[item_id], generated_text)


def prompt_leaks_gold_metadata(
    *,
    item_id: str,
    prompt_messages: list[dict[str, Any]],
    gold_lock_path: Path | None = None,
) -> bool:
    """Return True if this item's prompt includes its gold metadata beyond verbatim_q."""
    gold_lock = load_gold_lock(gold_lock_path)
    by_id = {item["id"]: item for item in gold_lock["included_items"]}
    if item_id not in by_id:
        raise ValueError("unknown item_id")
    item = by_id[item_id]
    blob = json.dumps(prompt_messages, ensure_ascii=False).casefold()
    verbatim = str(item.get("verbatim_q") or "").casefold()
    note = item.get("computation_note")
    if isinstance(note, str) and note.strip() and note.casefold() in blob:
        return True
    gold = item.get("gold") or {}
    for key in ("value", "display"):
        raw = gold.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        token = raw.casefold()
        if token in verbatim:
            continue
        if token in blob:
            return True
    return False