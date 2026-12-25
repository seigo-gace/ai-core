"""HTTP generate adapter for Stage 1 accuracy-support (Lead-gated; no server launch here)."""
from __future__ import annotations

import json
import hashlib
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlsplit

from runtime.mimo_stage1_given_input_accuracy_support_runner import (
    AccuracySupportRunRefusedError,
    _LEAD_AUTH_ENV,
    execute_given_input_accuracy_support_run,
    lead_accuracy_support_run_authorized,
)
from runtime.mimo_stage1_given_input_checkpoint_policy import (
    max_input_tokens_for_context,
    native_tokenizer_input_measurement,
)
from runtime.mimo_stage1_given_input_continuation import run_native_do_compact_on_messages
from runtime.mimo_stage1_gold_lock_given_input import load_gold_lock
from runtime.mimo_stage1_given_input_accuracy_support import build_first_pass_messages
from runtime.mimo_given_input_difficulty import plan_given_input_thinking_budget

_SCHEMA = "ai-core.mimo-stage1-given-input-accuracy-support-http/v1"
_DEFAULT_ENDPOINT_ENV = "MIMO_STAGE1_DISPOSABLE_COMPLETIONS_URL"
# C-track disposable default (184xx). Not 8080, not 18080-18084, not B's 18710.
_C_TRACK_DISPOSABLE_HOST_PORT = 18420
_DEFAULT_DISPOSABLE_ENDPOINT = (
    f"http://127.0.0.1:{_C_TRACK_DISPOSABLE_HOST_PORT}/v1/chat/completions"
)
_HTTP_TIMEOUT_SECONDS = 7200
_FORBIDDEN_DISPOSABLE_PORTS = frozenset({8080, 18080, 18081, 18082, 18083, 18084})
_FORBIDDEN_ENDPOINT_MARKERS = ("ai-mimo9b",)

_LOCKED_MODEL = "bench"
_LOCKED_TEMPERATURE = 0.4
_LOCKED_SEED = 1
_LOCKED_MAX_TOKENS = 1024


def locked_stage1_accuracy_support_sampling(*, max_tokens: int = _LOCKED_MAX_TOKENS) -> dict[str, Any]:
    """Locked per-request sampling aligned with Stage 1 disposable planning defaults."""
    if type(max_tokens) is not int or max_tokens < 2:
        raise ValueError("max_tokens must be an integer >= 2")
    return {
        "model": _LOCKED_MODEL,
        "temperature": _LOCKED_TEMPERATURE,
        "seed": _LOCKED_SEED,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": True},
    }


def build_accuracy_support_http_request_body(
    messages: list[dict[str, str]],
    *,
    max_tokens: int = _LOCKED_MAX_TOKENS,
    cache_prompt: bool = True,
    reasoning_budget_tokens: int | None = None,
) -> dict[str, Any]:
    """Build OpenAI-style chat body from accuracy-support messages (not S1-2 verbatim-only shape)."""
    body = locked_stage1_accuracy_support_sampling(max_tokens=max_tokens)
    body["messages"] = [dict(m) for m in messages]
    body["cache_prompt"] = bool(cache_prompt)
    if reasoning_budget_tokens is not None:
        body["reasoning_budget_tokens"] = reasoning_budget_tokens
    return body


def parse_chat_completion_content(response: dict[str, Any]) -> str:
    message = ((response.get("choices") or [{}])[0].get("message") or {})
    return str(message.get("content") or "")


def completed_first_pass_thinking_observation(
    messages: list[dict[str, Any]], response: Any,
) -> tuple[bool, int] | None:
    """Only current completed first-pass response evidence, not token telemetry.

    The caller owns request identity and capacity; this helper neither alters
    messages nor grants inference authority. Never return raw reasoning.
    """
    is_first_pass = (len(messages) == 2 and messages[0].get("role") == "system"
                     and messages[1].get("role") == "user"
                     and str(messages[1].get("content") or "").startswith(
                         "Answer the following verbatim question. Plain text only.\n\n"))
    if is_first_pass and isinstance(response, dict) and response.get("error") is None:
        choices = response.get("choices")
        if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
            choice = choices[0]
            message = choice.get("message")
            if (choice.get("finish_reason") == "stop" and isinstance(message, dict)
                    and isinstance(message.get("content"), str) and message["content"].strip()
                    and message.get("tool_calls") in (None, []) and message.get("function_call") is None):
                reasoning = message.get("reasoning_content")
                if reasoning is None:
                    reasoning = message.get("reasoning")
                if isinstance(reasoning, str) and reasoning.strip():
                    return True, len(reasoning)
    return None


def default_endpoint_policy() -> dict[str, Any]:
    return {
        "explicit_env": _DEFAULT_ENDPOINT_ENV,
        "fallback_when_env_unset": _DEFAULT_DISPOSABLE_ENDPOINT,
        "forbidden_host_ports": sorted(_FORBIDDEN_DISPOSABLE_PORTS),
        "forbidden_endpoint_markers": list(_FORBIDDEN_ENDPOINT_MARKERS),
        "no_production_default": True,
        "b_track_port_18710_not_used_as_default": True,
        "http_timeout_seconds": _HTTP_TIMEOUT_SECONDS,
    }


def validate_disposable_completions_url(url: str) -> str:
    """Refuse production/legacy listener ports before any HTTP POST."""
    text = (url or "").strip()
    if not text:
        raise AccuracySupportRunRefusedError(
            "refused: disposable completions URL must be explicit"
        )
    lowered = text.casefold()
    if any(marker in lowered for marker in _FORBIDDEN_ENDPOINT_MARKERS):
        raise AccuracySupportRunRefusedError(
            "refused: disposable endpoint must not reference production ai-mimo9b"
        )
    parsed = urlparse(text)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise AccuracySupportRunRefusedError("refused: invalid disposable completions URL")
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    if port in _FORBIDDEN_DISPOSABLE_PORTS:
        raise AccuracySupportRunRefusedError(
            f"refused: disposable endpoint host port {port} is forbidden for C-track HTTP"
        )
    return text


def urllib_http_transport(
    url: str,
    body: dict[str, Any],
    *,
    timeout_seconds: int = _HTTP_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    validate_disposable_completions_url(url)
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"http generate failed: {exc.code} {payload[:500]}") from exc


def disposable_endpoint_url(env: Mapping[str, str] | None = None) -> str:
    import os

    source = os.environ if env is None else env
    raw = source.get(_DEFAULT_ENDPOINT_ENV, "").strip()
    candidate = raw or _DEFAULT_DISPOSABLE_ENDPOINT
    return validate_disposable_completions_url(candidate)


def create_existing_native_overflow_delegate(
    endpoint_url: str,
    *,
    model_name: str = _LOCKED_MODEL,
    max_tokens: int = _LOCKED_MAX_TOKENS,
    temperature: float = _LOCKED_TEMPERATURE,
) -> Callable[[list[dict[str, str]], int, int], list[dict[str, str]]]:
    """Adapt the existing pinned native ``_do_compact`` path to overflow.

    This is a bounded callback, not a second loop. It is intentionally created
    only for the real HTTP path by ``execute_*``; injected transports must pass
    an explicit test delegate so offline tests never contact a model. A failed
    or non-reducing compaction returns the original messages and lets the
    caller fail closed after remeasurement.
    """
    parsed = urlsplit(validate_disposable_completions_url(endpoint_url))
    base_url = f"{parsed.scheme}://{parsed.netloc}"

    def delegate(
        messages: list[dict[str, str]],
        measured_tokens: int,
        context_limit: int,
    ) -> list[dict[str, str]]:
        before_chars = sum(len(str(message.get("content") or "")) for message in messages)
        latest_user_content = next(
            (
                str(message.get("content") or "")
                for message in reversed(messages)
                if message.get("role") == "user" and str(message.get("content") or "").strip()
            ),
            None,
        )
        projected, compact_receipt = run_native_do_compact_on_messages(
            [dict(message) for message in messages],
            base_url=base_url,
            model_name=model_name,
            max_tokens=max_tokens,
            temperature=temperature,
            context_window=context_limit,
            http_captures=delegate.http_captures,  # type: ignore[attr-defined]
        )
        latest_user_preserved = (
            latest_user_content is None
            or any(
                message.get("role") == "user"
                and str(message.get("content") or "") == latest_user_content
                for message in projected
            )
        )
        if latest_user_content is not None and not latest_user_preserved:
            # Keep the active request verbatim after the existing native summary.
            # The caller remeasures this projection and fails closed if the
            # preserved anchor leaves no valid context headroom.
            projected = [
                *projected,
                {"role": "user", "content": latest_user_content},
            ]
        after_chars = sum(len(str(message.get("content") or "")) for message in projected)
        delegate.last_receipt = {  # type: ignore[attr-defined]
            "source": "runtime.mimo_stage1_given_input_continuation.run_native_do_compact_on_messages",
            "input_tokens_before": measured_tokens,
            "context_limit": context_limit,
            "content_chars_before": before_chars,
            "content_chars_after": after_chars,
            "latest_user_turn_preserved": latest_user_preserved,
            "latest_user_turn_reappended": bool(
                latest_user_content is not None and not latest_user_preserved
            ),
            "native_compaction": dict(compact_receipt),
        }
        if (
            not compact_receipt.get("native_compact_applied")
            or not isinstance(projected, list)
            or not projected
            or after_chars >= before_chars
        ):
            return [dict(message) for message in messages]
        return [dict(message) for message in projected]

    delegate.http_captures = []  # type: ignore[attr-defined]
    delegate.last_receipt = None  # type: ignore[attr-defined]
    return delegate


def create_accuracy_support_http_generate(
    endpoint_url: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    max_tokens: int = _LOCKED_MAX_TOKENS,
    self_check_max_tokens: int | None = None,
    revision_max_tokens: int | None = None,
    cache_prompt: bool = True,
    reasoning_budget_tokens: int | None = None,
    input_token_measurement: Callable[[list[dict[str, str]]], int] | None = None,
    context_limit: int | None = None,
    overflow_delegate: Callable[[list[dict[str, str]], int, int], list[dict[str, str]]] | None = None,
    durable_checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> Callable[[list[dict[str, str]]], str]:
    """Return a ``generate`` callback that POSTs locked sampling to a disposable endpoint."""
    if not lead_accuracy_support_run_authorized(env):
        raise AccuracySupportRunRefusedError(
            f"refused: set {_LEAD_AUTH_ENV} before creating HTTP generate adapter"
        )
    url = validate_disposable_completions_url(endpoint_url or disposable_endpoint_url(env))
    if self_check_max_tokens is not None:
        locked_stage1_accuracy_support_sampling(max_tokens=self_check_max_tokens)
    if revision_max_tokens is not None:
        locked_stage1_accuracy_support_sampling(max_tokens=revision_max_tokens)
    post = transport or urllib_http_transport
    capacity_observations: list[dict[str, Any]] = []
    budget_observations: list[dict[str, Any]] = []
    current_reasoning_budget = reasoning_budget_tokens
    first_pass_thinking_observation: tuple[bool, int] | None = None

    def checkpoint_before_overflow_delegate(
        request_messages: list[dict[str, str]],
        measured_tokens: int,
        context_limit: int,
        reason: str,
    ) -> None:
        """Persist bounded pre-compaction state through the existing receipt path.

        The message bodies are intentionally excluded. The caller already owns
        the durable receipt and the next completed turn will replace this
        RUNNING checkpoint with its normal redacted response record.
        """
        if durable_checkpoint is None:
            return
        durable_checkpoint({
            "message_kind": "overflow_precompaction",
            "response_chars": 0,
            "response_sha256": None,
            "public_answer": None,
            "capacity": {
                "input_tokens": measured_tokens,
                "context_limit": context_limit,
                "capacity_decision": reason,
                "generation_posted": False,
                "message_count": len(request_messages),
            },
            "budget_observations": list(budget_observations),
        })

    def generate(messages: list[dict[str, str]]) -> str:
        nonlocal first_pass_thinking_observation
        # Never allow a prior run/turn or failed transport to qualify this call.
        first_pass_thinking_observation = None
        is_revision = any(
            str(message.get("content") or "").lstrip().startswith("Revision pass.")
            for message in messages
            if message.get("role") == "user"
        )
        is_self_check = any(
            str(message.get("content") or "").lstrip().startswith("Self-check pass only.")
            for message in messages
            if message.get("role") == "user"
        )
        effective_max_tokens = (
            revision_max_tokens if is_revision and revision_max_tokens is not None else max_tokens
        )
        if is_self_check and self_check_max_tokens is not None:
            effective_max_tokens = self_check_max_tokens
        request_cache_prompt = bool(cache_prompt)
        measured_tokens: int | None = None
        capacity_decision = "static_request"
        overflow_delegated = False
        request_messages = [dict(message) for message in messages]
        if input_token_measurement is not None:
            measured_tokens = int(input_token_measurement(request_messages))
            if context_limit is not None and context_limit >= 1024:
                max_input = max_input_tokens_for_context(
                    context_window=context_limit,
                    continuation_max_tokens=effective_max_tokens,
                )
                if measured_tokens <= max_input:
                    request_cache_prompt = bool(cache_prompt)
                    capacity_decision = "within_limit_keep_kv"
                else:
                    if measured_tokens > context_limit:
                        if overflow_delegate is None:
                            capacity_observations.append({
                                "input_tokens": measured_tokens,
                                "context_limit": context_limit,
                                "capacity_decision": "refused_input_exceeds_context",
                                "generation_posted": False,
                            })
                            raise AccuracySupportRunRefusedError(
                                "refused: measured input exceeds context window; "
                                "delegate to existing checkpoint/compaction policy before generation"
                            )
                        checkpoint_before_overflow_delegate(
                            request_messages,
                            measured_tokens,
                            context_limit,
                            "overflow_delegate_pending",
                        )
                        delegated = overflow_delegate(
                            request_messages,
                            measured_tokens,
                            context_limit,
                        )
                        if not isinstance(delegated, list) or not all(
                            isinstance(message, dict) for message in delegated
                        ):
                            raise AccuracySupportRunRefusedError(
                                "refused: overflow delegate returned invalid messages"
                            )
                        request_messages = [dict(message) for message in delegated]
                        measured_tokens = int(input_token_measurement(request_messages))
                        overflow_delegated = True
                        if measured_tokens > max_input:
                            capacity_observations.append({
                                "input_tokens": measured_tokens,
                                "context_limit": context_limit,
                                "capacity_decision": (
                                    "delegate_failed_input_still_exceeds_context"
                                    if measured_tokens > context_limit
                                    else "delegate_failed_answer_reserve"
                                ),
                                "generation_posted": False,
                            })
                            raise AccuracySupportRunRefusedError(
                                "refused: overflow delegate did not restore configured context and answer reserve"
                            )
                        capacity_decision = "delegated_checkpoint_compaction_resumed"
                        max_input = max_input_tokens_for_context(
                            context_window=context_limit,
                            continuation_max_tokens=effective_max_tokens,
                        )
                    elif context_limit - measured_tokens < 2:
                        # The input technically fits, but no valid completion
                        # request (max_tokens >= 2) can be formed. Treat this
                        # boundary exactly like overflow instead of allowing a
                        # max_tokens=1 exception to escape the policy.
                        if overflow_delegate is None:
                            capacity_observations.append({
                                "input_tokens": measured_tokens,
                                "context_limit": context_limit,
                                "capacity_decision": "refused_insufficient_generation_headroom",
                                "generation_posted": False,
                            })
                            raise AccuracySupportRunRefusedError(
                                "refused: measured input leaves insufficient context for a valid completion"
                            )
                        checkpoint_before_overflow_delegate(
                            request_messages,
                            measured_tokens,
                            context_limit,
                            "overflow_delegate_pending_generation_headroom",
                        )
                        delegated = overflow_delegate(
                            request_messages,
                            measured_tokens,
                            context_limit,
                        )
                        if not isinstance(delegated, list) or not all(
                            isinstance(message, dict) for message in delegated
                        ):
                            raise AccuracySupportRunRefusedError(
                                "refused: overflow delegate returned invalid messages"
                            )
                        request_messages = [dict(message) for message in delegated]
                        measured_tokens = int(input_token_measurement(request_messages))
                        overflow_delegated = True
                        if measured_tokens > max_input:
                            capacity_observations.append({
                                "input_tokens": measured_tokens,
                                "context_limit": context_limit,
                                "capacity_decision": (
                                    "delegate_failed_input_still_exceeds_context"
                                    if measured_tokens > context_limit
                                    else "delegate_failed_answer_reserve"
                                ),
                                "generation_posted": False,
                            })
                            raise AccuracySupportRunRefusedError(
                                "refused: overflow delegate did not restore configured answer reserve"
                            )
                        capacity_decision = "delegated_checkpoint_compaction_resumed"
                        max_input = max_input_tokens_for_context(
                            context_window=context_limit,
                            continuation_max_tokens=effective_max_tokens,
                        )
                    if measured_tokens <= max_input:
                        request_cache_prompt = bool(cache_prompt)
                        if not overflow_delegated:
                            capacity_decision = "within_limit_keep_kv"
                    else:
                        # KV disablement does not reduce an already measured input.
                        request_cache_prompt = False
                        available = context_limit - measured_tokens
                        effective_max_tokens = min(effective_max_tokens, available)
                        capacity_decision = (
                            "delegated_disable_kv_bound_answer"
                            if overflow_delegated
                            else "overflow_disable_kv_bound_answer"
                        )
        effective_reasoning_budget = current_reasoning_budget
        if effective_reasoning_budget is not None:
            effective_reasoning_budget = min(
                int(effective_reasoning_budget), max(1, int(effective_max_tokens) - 1)
            )
        body = build_accuracy_support_http_request_body(
            request_messages,
            max_tokens=effective_max_tokens,
            cache_prompt=request_cache_prompt,
            reasoning_budget_tokens=effective_reasoning_budget,
        )
        response = post(url, body)
        response_content = parse_chat_completion_content(response)
        # Keep R35's exact request/capacity gate; share only the strict
        # completed-response observation with the existing BC runner.
        if (request_messages == messages and not overflow_delegated
                and effective_max_tokens == max_tokens):
            first_pass_thinking_observation = completed_first_pass_thinking_observation(
                body["messages"], response)
        capacity_observations.append({
            "message_kind": "revision" if is_revision else "self_check" if is_self_check else "independent_cove" if any(
                str(message.get("content") or "").lstrip().startswith("Independent verification pass.")
                for message in messages if message.get("role") == "user"
            ) else "first_pass",
            "input_tokens": measured_tokens,
            "context_limit": context_limit,
            "max_tokens_sent": effective_max_tokens,
            "reasoning_budget_tokens_sent": effective_reasoning_budget,
            "cache_prompt_sent": request_cache_prompt,
            "capacity_decision": capacity_decision,
            "overflow_delegated": overflow_delegated,
        })
        if durable_checkpoint is not None:
            durable_checkpoint({
                "message_kind": capacity_observations[-1]["message_kind"],
                "response_chars": len(response_content),
                "response_sha256": hashlib.sha256(
                    response_content.encode("utf-8")
                ).hexdigest(),
                "public_answer": (
                    response_content
                    if capacity_observations[-1]["message_kind"] in {"first_pass", "revision"}
                    else None
                ),
                "capacity": dict(capacity_observations[-1]),
                "budget_observations": list(budget_observations),
            })
        return response_content

    def set_reasoning_budget_tokens(value: int | None) -> None:
        nonlocal current_reasoning_budget
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("reasoning budget must be a non-negative int or None")
        current_reasoning_budget = value
        budget_observations.append({
            "reasoning_budget_tokens": value,
            "source": "bounded_reallocation",
            "application_claimed": False,
        })

    def probe_last_first_pass_thinking() -> tuple[bool, int] | None:
        nonlocal first_pass_thinking_observation
        observed = first_pass_thinking_observation
        first_pass_thinking_observation = None
        return observed

    generate.probe_last_first_pass_thinking = probe_last_first_pass_thinking  # type: ignore[attr-defined]
    generate.capacity_observations = capacity_observations  # type: ignore[attr-defined]
    generate.budget_observations = budget_observations  # type: ignore[attr-defined]
    generate.set_reasoning_budget_tokens = set_reasoning_budget_tokens  # type: ignore[attr-defined]
    return generate


def execute_given_input_accuracy_support_http_run(
    item_id: str,
    *,
    endpoint_url: str | None = None,
    env: Mapping[str, str] | None = None,
    transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    gold_lock_path: Any = None,
    s12_results_dir: Any = None,
    max_tokens: int = _LOCKED_MAX_TOKENS,
    self_check_max_tokens: int | None = None,
    revision_max_tokens: int | None = None,
    measure_input_tokens: bool = False,
    independent_cove: bool = False,
    wire_planned_budget: bool = False,
    overflow_delegate: Callable[[list[dict[str, str]], int, int], list[dict[str, str]]] | None = None,
    receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Authorized-only HTTP-backed accuracy-support run (injected transport for tests)."""
    if not lead_accuracy_support_run_authorized(env):
        raise AccuracySupportRunRefusedError(
            f"refused: set {_LEAD_AUTH_ENV} to authorize HTTP generate"
        )
    url = validate_disposable_completions_url(endpoint_url or disposable_endpoint_url(env))
    context_tokens: int | None = None
    context_measurement_source: str | None = None
    context_limit: int | None = None
    cache_prompt = True
    capacity_judgement: dict[str, Any] | None = None
    budget_plan: dict[str, Any] | None = None
    reasoning_budget_tokens: int | None = None
    item: dict[str, Any] | None = None
    durable_requests: list[dict[str, Any]] = []

    started_at = time.time()

    def write_durable_checkpoint(
        *,
        status: str,
        failure: dict[str, str] | None = None,
    ) -> None:
        if receipt_path is None:
            return
        target = Path(receipt_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "ai-core.mimo-stage1-given-input-accuracy-support-http-checkpoint/v1",
            "status": status,
            "item_id": item_id,
            "started_at": started_at,
            "request_count": len(durable_requests),
            "requests": list(durable_requests),
            "context_measurement": {
                "enabled": measure_input_tokens,
                "input_tokens": context_tokens,
                "source": context_measurement_source,
                "capacity_judgement": capacity_judgement,
            },
            "budget": {
                "planned": wire_planned_budget,
                "requested_reasoning_budget_tokens": reasoning_budget_tokens,
                "plan": budget_plan,
            },
        }
        if failure is not None:
            payload["failure"] = dict(failure)
        temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target)

    def persist_request_checkpoint(record: dict[str, Any]) -> None:
        if receipt_path is None:
            return
        durable_requests.append(dict(record))
        write_durable_checkpoint(status="RUNNING")

    # Establish a durable run identity before any model-facing or tokenizer
    # operation. This leaves an auditable RUNNING state even if the session
    # times out before its first completed response.
    write_durable_checkpoint(status="RUNNING")

    if wire_planned_budget or measure_input_tokens:
        item = next(
            candidate for candidate in load_gold_lock(gold_lock_path)["included_items"]
            if candidate["id"] == item_id
        )
    if wire_planned_budget:
        budget_plan = plan_given_input_thinking_budget(
            question_text=str(item["verbatim_q"]),
            completion_max_tokens=max_tokens,
            wire_enabled=True,
        )
        reasoning_budget_tokens = int(budget_plan["server_cli_reasoning_budget_intent"])
    if measure_input_tokens:
        parsed = urlsplit(url)
        base_url = f"{parsed.scheme}://{parsed.netloc}"

        def input_token_post(
            input_url: str,
            body: dict[str, Any],
            timeout_seconds: float,
        ) -> dict[str, Any]:
            if transport is not None:
                return transport(input_url, body)
            return urllib_http_transport(
                input_url,
                body,
                timeout_seconds=max(1, int(timeout_seconds)),
            )

        measure = native_tokenizer_input_measurement(
            base_url=base_url,
            model_name=_LOCKED_MODEL,
            max_tokens=max_tokens,
            temperature=_LOCKED_TEMPERATURE,
            seed=_LOCKED_SEED,
            enable_thinking=True,
            http_post_fn=input_token_post,
        )
        context_tokens = measure(build_first_pass_messages(str(item["verbatim_q"])))
        context_limit_raw = str((env or {}).get("MIMO_CONTEXT_WINDOW", "")).strip()
        try:
            context_limit = int(context_limit_raw) if context_limit_raw else None
        except ValueError:
            context_limit = None
        if context_limit is not None and context_limit >= 1024:
            max_input = max_input_tokens_for_context(
                context_window=context_limit,
                continuation_max_tokens=max_tokens,
            )
            fits = context_tokens <= max_input
            cache_prompt = fits
            capacity_judgement = {
                "input_tokens": context_tokens,
                "context_limit": context_limit,
                "max_input_tokens": max_input,
                "answer_reserve_tokens": context_limit - max_input,
                "answer_reserve_satisfied": fits,
                "execution_effect": "keep_existing_kv_reuse" if fits else "overflow_compaction_candidate",
                "compaction_executed": False,
            }
        context_measurement_source = "llama_cpp_input_tokens_preflight"
        effective_overflow_delegate = overflow_delegate
        if effective_overflow_delegate is None and transport is None and context_limit is not None:
            effective_overflow_delegate = create_existing_native_overflow_delegate(
                url,
                max_tokens=max_tokens,
            )
        if (
            context_limit is not None
            and context_tokens is not None
            and context_tokens > context_limit
            and effective_overflow_delegate is None
        ):
            raise AccuracySupportRunRefusedError(
                "refused: preflight input exceeds context window; "
                "delegate to existing checkpoint/compaction policy before generation"
            )
    else:
        effective_overflow_delegate = overflow_delegate

    input_measurement = None
    if measure_input_tokens:
        input_measurement = measure
    http_generate = create_accuracy_support_http_generate(
        url,
        env=env,
        transport=transport,
        max_tokens=max_tokens,
        self_check_max_tokens=self_check_max_tokens,
        revision_max_tokens=revision_max_tokens,
        cache_prompt=cache_prompt,
        reasoning_budget_tokens=reasoning_budget_tokens,
        input_token_measurement=input_measurement,
        context_limit=(capacity_judgement or {}).get("context_limit") if capacity_judgement else None,
        overflow_delegate=effective_overflow_delegate,
        durable_checkpoint=persist_request_checkpoint if receipt_path is not None else None,
    )
    started = time.monotonic()
    try:
        receipt = execute_given_input_accuracy_support_run(
            item_id,
            generate=http_generate,
            gold_lock_path=gold_lock_path,
            s12_results_dir=s12_results_dir,
            env=env,
            completion_max_tokens=max_tokens,
            context_tokens=context_tokens,
            context_measurement_source=context_measurement_source,
            independent_cove=independent_cove,
            wire_planned_budget=wire_planned_budget,
        )
    except BaseException as exc:
        # TimeoutError and KeyboardInterrupt are model-free stand-ins for the
        # two outer termination paths. Persist only bounded diagnostic metadata
        # before re-raising; response bodies remain governed by the existing
        # redaction policy.
        write_durable_checkpoint(
            status="FAILED",
            failure={
                "type": type(exc).__name__,
                "message": str(exc)[:500],
            },
        )
        raise
    receipt.update(
        {
            "http_adapter_schema": _SCHEMA,
            "http_generate_used": True,
            "disposable_completions_endpoint": url,
            "wall_time_seconds": round(time.monotonic() - started, 6),
            "prompt_shape_note": {
                "s12_baseline_prompt": "verbatim_user_only",
                "accuracy_support_prompt": "system_plus_wrapped_verbatim_user",
                "same_prompt_as_s12_remeasure": False,
            },
            "locked_http_sampling": locked_stage1_accuracy_support_sampling(max_tokens=max_tokens),
            "self_check_max_tokens": self_check_max_tokens,
            "revision_max_tokens": revision_max_tokens,
            "disposable_endpoint_policy": default_endpoint_policy(),
            "http_timeout_seconds": _HTTP_TIMEOUT_SECONDS,
            "context_measurement": {
                "enabled": measure_input_tokens,
                "input_tokens": context_tokens,
                "source": context_measurement_source,
                "capacity_judgement": capacity_judgement,
                "cache_prompt_sent": cache_prompt,
            },
            "independent_cove_requested": independent_cove,
            "dynamic_budget_wire": {
                "enabled": wire_planned_budget,
                "requested_tokens": reasoning_budget_tokens,
                "claimed_applied": False,
                "plan": budget_plan,
            },
            "per_request_capacity_observations": getattr(http_generate, "capacity_observations", []),
            "budget_reallocation_observations": getattr(http_generate, "budget_observations", []),
            "overflow_delegate_connected": effective_overflow_delegate is not None,
            "overflow_delegate_receipt": getattr(effective_overflow_delegate, "last_receipt", None),
            "durable_request_checkpoints": list(durable_requests),
            "durable_checkpoint_path": str(receipt_path) if receipt_path is not None else None,
        }
    )
    if receipt_path is not None:
        target = Path(receipt_path)
        temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
        temporary.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, target)
    return receipt
