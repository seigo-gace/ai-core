"""Stage 1 measurement HTTP bodies (no docker / no b13409 budget wire cycle)."""
from __future__ import annotations

from typing import Any

try:
    from runtime.mimo_stage1_given_input_disposable_wire import (
        DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
        STAGE1_LOCKED_DISPOSABLE_BASELINE,
    )
except ModuleNotFoundError:
    from mimo_stage1_given_input_disposable_wire import (  # type: ignore[no-redef]
        DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
        STAGE1_LOCKED_DISPOSABLE_BASELINE,
    )

STAGE1_HTTP_MODEL = "bench"


def build_verbatim_only_chat_messages(verbatim_question: str) -> list[dict[str, str]]:
    """HTTP prompt uses verbatim question text only (no gold, no S1-2 vault)."""
    text = (verbatim_question or "").strip()
    if not text:
        raise ValueError("verbatim_question must be non-empty")
    return [{"role": "user", "content": text}]


def build_measurement_http_request_body(
    *,
    verbatim_question: str,
    enable_thinking: bool = True,
) -> dict[str, Any]:
    """Locked HTTP sampling aligned with Stage 1 / 155330Z core fields."""
    body: dict[str, Any] = {
        "model": STAGE1_HTTP_MODEL,
        "messages": build_verbatim_only_chat_messages(verbatim_question),
        "temperature": STAGE1_LOCKED_DISPOSABLE_BASELINE["temperature"],
        "seed": STAGE1_LOCKED_DISPOSABLE_BASELINE["seed"],
        "max_tokens": DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
        "stream": False,
    }
    if enable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": True}
        body["cache_prompt"] = True
        body["timings_per_token"] = True
    if "reasoning_budget" in body:
        raise RuntimeError("internal error: reasoning_budget must not be sent")
    if "reasoning_budget_tokens" in body:
        raise RuntimeError(
            "internal error: reasoning_budget_tokens belongs on per-request check path only"
        )
    return body