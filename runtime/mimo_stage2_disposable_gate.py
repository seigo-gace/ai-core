#!/usr/bin/env python3
"""Minimal disposable preflight proxy for Stage 2 (not production ``model_gate.py --serve``).

Listens on 127.0.0.1:18425, forwards ``/v1/chat/completions`` to native llama on 18424,
and implements ``/v1/chat/completions/input_tokens`` with the Gate budget contract reused
from ``runtime.model_gate.local_chat_token_budget`` semantics.
"""
from __future__ import annotations

import argparse
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

_SCHEMA = "ai-core.mimo-stage2-disposable-gate/v1"
_HARNESS_CLIENT_HEADER = "mimo-harness"
_DEFAULT_LISTEN_HOST = "127.0.0.1"
_DEFAULT_LISTEN_PORT = 18425
_DEFAULT_UPSTREAM_ROOT = "http://127.0.0.1:18424"
_MAX_REQUEST_BYTES = 8 * 1024 * 1024
_MARGIN_TOKENS = 32
HttpGetFn = Callable[[str, float], dict[str, Any]]
HttpPostFn = Callable[[str, dict[str, Any], float], dict[str, Any]]


class DisposableGateError(Exception):
    def __init__(self, status: int, code: str) -> None:
        self.status = status
        self.code = code
        super().__init__(code)


def compute_token_budget(
    *,
    context_tokens: int,
    input_tokens: int,
    requested_max_tokens: int,
) -> tuple[int, int, bool]:
    """Gate budget formula: ``budget = context - input_tokens - 32``."""
    if type(context_tokens) is not int or context_tokens < 1:
        raise ValueError("invalid context_tokens")
    if type(input_tokens) is not int or input_tokens < 1:
        raise ValueError("invalid input_tokens")
    if type(requested_max_tokens) is not int or requested_max_tokens < 1:
        raise ValueError("invalid requested_max_tokens")
    budget = context_tokens - input_tokens - _MARGIN_TOKENS
    enough = budget >= min(256, requested_max_tokens)
    effective = min(requested_max_tokens, budget) if enough else 0
    return budget, effective, enough


def build_input_tokens_response(
    *,
    model: str,
    context_tokens: int,
    input_tokens: int,
    requested_max_tokens: int,
) -> dict[str, Any]:
    available, effective, enough = compute_token_budget(
        context_tokens=context_tokens,
        input_tokens=input_tokens,
        requested_max_tokens=requested_max_tokens,
    )
    if not enough:
        raise DisposableGateError(422, "MIMO_CONTEXT_INSUFFICIENT")
    return {
        "object": "chat.completion.input_tokens",
        "model": model,
        "context_tokens": context_tokens,
        "input_tokens": input_tokens,
        "output_tokens_available": available,
        "requested_max_tokens": requested_max_tokens,
        "effective_max_tokens": effective,
        "margin_tokens": _MARGIN_TOKENS,
    }


def _default_http_get_json(url: str, timeout: float) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _default_http_post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        if isinstance(parsed, dict):
            parsed["_http_status"] = error.code
        raise DisposableGateError(error.code, "UPSTREAM_HTTP_ERROR") from error


def read_upstream_context(
    upstream_root: str,
    *,
    http_get_fn: HttpGetFn | None = None,
    practice_cap: int | None = None,
) -> int:
    get_fn = http_get_fn or (lambda url, timeout: _default_http_get_json(url, timeout))
    props = get_fn(f"{upstream_root.rstrip('/')}/props", 30.0)
    settings = props.get("default_generation_settings")
    context = settings.get("n_ctx") if isinstance(settings, dict) else None
    if type(context) is not int or context < 1 or props.get("total_slots") != 1:
        raise DisposableGateError(503, "DISPOSABLE_GATE_CONTEXT_UNVERIFIED")
    if practice_cap is not None:
        context = min(context, practice_cap)
    return context


def read_upstream_input_tokens(
    upstream_root: str,
    payload: dict[str, Any],
    *,
    http_post_fn: HttpPostFn | None = None,
) -> int:
    post_fn = http_post_fn or _default_http_post_json
    native = post_fn(
        f"{upstream_root.rstrip('/')}/v1/chat/completions/input_tokens",
        payload,
        60.0,
    )
    input_tokens = native.get("input_tokens")
    if type(input_tokens) is not int or input_tokens < 1:
        raise DisposableGateError(503, "DISPOSABLE_GATE_TOKEN_COUNT_INVALID")
    return input_tokens


def preflight_input_tokens(
    upstream_root: str,
    body: dict[str, Any],
    *,
    http_get_fn: HttpGetFn | None = None,
    http_post_fn: HttpPostFn | None = None,
) -> dict[str, Any]:
    if not isinstance(body, dict) or body.get("stream", False) is not False:
        raise DisposableGateError(422, "MIMO_HARNESS_PREFLIGHT_INVALID")
    requested = body.get("max_tokens")
    if type(requested) is not int or requested < 1:
        raise DisposableGateError(422, "MIMO_OUTPUT_BUDGET_REQUIRED")
    model = str(body.get("model") or "bench")
    context = read_upstream_context(upstream_root, http_get_fn=http_get_fn)
    input_tokens = read_upstream_input_tokens(upstream_root, body, http_post_fn=http_post_fn)
    return build_input_tokens_response(
        model=model,
        context_tokens=context,
        input_tokens=input_tokens,
        requested_max_tokens=requested,
    )


def disposable_gate_dry_run_self_check() -> dict[str, Any]:
    """Offline checks for Gate budget contract (no listen socket, no llama)."""
    response = build_input_tokens_response(
        model="bench",
        context_tokens=16384,
        input_tokens=3128,
        requested_max_tokens=512,
    )
    required = (
        "input_tokens",
        "effective_max_tokens",
        "context_tokens",
        "output_tokens_available",
        "requested_max_tokens",
        "margin_tokens",
        "object",
        "model",
    )
    missing = [key for key in required if key not in response]
    budget, effective, enough = compute_token_budget(
        context_tokens=16384,
        input_tokens=3128,
        requested_max_tokens=512,
    )
    ok = not missing and enough and effective == 512 and budget == 16384 - 3128 - 32
    return {
        "schema": _SCHEMA,
        "self_check_passed": ok,
        "required_response_fields": list(required),
        "missing_fields": missing,
        "sample_budget": {
            "context_tokens": 16384,
            "input_tokens": 3128,
            "requested_max_tokens": 512,
            "output_tokens_available": budget,
            "effective_max_tokens": effective,
        },
        "harness_client_header_required": _HARNESS_CLIENT_HEADER,
        "not_production_model_gate_serve": True,
    }


def _proxy_post_raw(
    upstream_root: str,
    path: str,
    raw_body: bytes,
    headers: list[tuple[str, str]],
) -> tuple[int, bytes, list[tuple[str, str]]]:
    url = f"{upstream_root.rstrip('/')}{path}"
    forward_headers = {
        name: value
        for name, value in headers
        if name.lower() not in {"host", "content-length", "connection"}
    }
    request = urllib.request.Request(url, data=raw_body, headers=forward_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=7200.0) as response:
            resp_headers = list(response.headers.items())
            return response.status, response.read(), resp_headers
    except urllib.error.HTTPError as error:
        return error.code, error.read(), list(error.headers.items())


def serve_disposable_gate(
    *,
    listen_host: str = _DEFAULT_LISTEN_HOST,
    listen_port: int = _DEFAULT_LISTEN_PORT,
    upstream_root: str = _DEFAULT_UPSTREAM_ROOT,
) -> ThreadingHTTPServer:
    upstream = upstream_root

    class Handler(BaseHTTPRequestHandler):
        server_version = "MiMoStage2DisposableGate/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in {"/health", "/healthz"}:
                self._send_json(200, {"status": "ok", "schema": _SCHEMA})
                return
            if self.path == "/v1/models":
                try:
                    with urllib.request.urlopen(f"{upstream}/v1/models", timeout=10.0) as response:
                        data = response.read()
                        self.send_response(response.status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                except urllib.error.HTTPError as error:
                    data = error.read()
                    self.send_response(error.code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                return
            self._send_json(404, {"error": {"code": "NOT_FOUND"}})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > _MAX_REQUEST_BYTES:
                self._send_json(413, {"error": {"code": "INVALID_REQUEST_SIZE"}})
                return
            raw = self.rfile.read(length)
            if self.path == "/v1/chat/completions/input_tokens":
                if self.headers.get("X-AI-Core-Client") != _HARNESS_CLIENT_HEADER:
                    self._send_json(403, {"error": {"code": "MIMO_HARNESS_CLIENT_REQUIRED"}})
                    return
                try:
                    obj = json.loads(raw.decode("utf-8"))
                    result = preflight_input_tokens(upstream, obj)
                    self._send_json(200, result)
                except DisposableGateError as error:
                    self._send_json(error.status, {"error": {"code": error.code}})
                except (json.JSONDecodeError, UnicodeDecodeError):
                    self._send_json(422, {"error": {"code": "INVALID_JSON"}})
                return
            if self.path == "/v1/chat/completions":
                status, body, _hdrs = _proxy_post_raw(
                    upstream,
                    self.path,
                    raw,
                    list(self.headers.items()),
                )
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json(404, {"error": {"code": "NOT_FOUND"}})

    server = ThreadingHTTPServer((listen_host, listen_port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 disposable preflight proxy (not production Gate)")
    parser.add_argument("--serve", action="store_true", help="Bind listen socket (not used in Stage 2 dry-run)")
    parser.add_argument("--listen-host", default=_DEFAULT_LISTEN_HOST)
    parser.add_argument("--listen-port", type=int, default=_DEFAULT_LISTEN_PORT)
    parser.add_argument("--upstream-root", default=_DEFAULT_UPSTREAM_ROOT)
    args = parser.parse_args()
    if args.serve:
        serve_disposable_gate(
            listen_host=args.listen_host,
            listen_port=args.listen_port,
            upstream_root=args.upstream_root,
        )
        print(json.dumps({"schema": _SCHEMA, "listening": True, "port": args.listen_port}, ensure_ascii=False))
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            return 0
    check = disposable_gate_dry_run_self_check()
    print(json.dumps(check, ensure_ascii=False, indent=2))
    return 0 if check.get("self_check_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())