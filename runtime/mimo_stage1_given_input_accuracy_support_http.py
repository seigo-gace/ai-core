"""HTTP generate adapter for Stage 1 accuracy-support (Lead-gated; no server launch here)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlparse

from runtime.mimo_stage1_given_input_accuracy_support_runner import (
    AccuracySupportRunRefusedError,
    _LEAD_AUTH_ENV,
    execute_given_input_accuracy_support_run,
    lead_accuracy_support_run_authorized,
)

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


def locked_stage1_accuracy_support_sampling() -> dict[str, Any]:
    """Locked per-request sampling aligned with Stage 1 disposable planning defaults."""
    return {
        "model": _LOCKED_MODEL,
        "temperature": _LOCKED_TEMPERATURE,
        "seed": _LOCKED_SEED,
        "max_tokens": _LOCKED_MAX_TOKENS,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": True},
    }


def build_accuracy_support_http_request_body(
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    """Build OpenAI-style chat body from accuracy-support messages (not S1-2 verbatim-only shape)."""
    body = locked_stage1_accuracy_support_sampling()
    body["messages"] = [dict(m) for m in messages]
    return body


def parse_chat_completion_content(response: dict[str, Any]) -> str:
    message = ((response.get("choices") or [{}])[0].get("message") or {})
    return str(message.get("content") or "")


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


def create_accuracy_support_http_generate(
    endpoint_url: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> Callable[[list[dict[str, str]]], str]:
    """Return a ``generate`` callback that POSTs locked sampling to a disposable endpoint."""
    if not lead_accuracy_support_run_authorized(env):
        raise AccuracySupportRunRefusedError(
            f"refused: set {_LEAD_AUTH_ENV} before creating HTTP generate adapter"
        )
    url = validate_disposable_completions_url(endpoint_url or disposable_endpoint_url(env))
    post = transport or urllib_http_transport

    def generate(messages: list[dict[str, str]]) -> str:
        body = build_accuracy_support_http_request_body(messages)
        response = post(url, body)
        return parse_chat_completion_content(response)

    return generate


def execute_given_input_accuracy_support_http_run(
    item_id: str,
    *,
    endpoint_url: str | None = None,
    env: Mapping[str, str] | None = None,
    transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    gold_lock_path: Any = None,
    s12_results_dir: Any = None,
) -> dict[str, Any]:
    """Authorized-only HTTP-backed accuracy-support run (injected transport for tests)."""
    if not lead_accuracy_support_run_authorized(env):
        raise AccuracySupportRunRefusedError(
            f"refused: set {_LEAD_AUTH_ENV} to authorize HTTP generate"
        )
    url = validate_disposable_completions_url(endpoint_url or disposable_endpoint_url(env))
    http_generate = create_accuracy_support_http_generate(
        url,
        env=env,
        transport=transport,
    )
    started = time.monotonic()
    receipt = execute_given_input_accuracy_support_run(
        item_id,
        generate=http_generate,
        gold_lock_path=gold_lock_path,
        s12_results_dir=s12_results_dir,
        env=env,
    )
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
            "locked_http_sampling": locked_stage1_accuracy_support_sampling(),
            "disposable_endpoint_policy": default_endpoint_policy(),
            "http_timeout_seconds": _HTTP_TIMEOUT_SECONDS,
        }
    )
    return receipt