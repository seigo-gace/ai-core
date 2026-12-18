"""Stage 1 given-input long-thinking continuation via existing compaction helpers."""
from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

try:
    from runtime.mimo_harness import _mimoagent_compaction_slice, _mimocode_local_compaction_projection
except ModuleNotFoundError:
    from mimo_harness import _mimoagent_compaction_slice, _mimocode_local_compaction_projection


DEFAULT_STAGE1_CONTINUATION_USER = (
    "Continue from the workspace and summarize the next smallest action only."
)

_SCHEMA = "ai-core.mimo-stage1-given-input-continuation/v1"
_NATIVE_AVAIL_SCHEMA = "ai-core.mimo-stage1-native-compact-availability/v1"


def _content_chars(messages: list[dict[str, Any]]) -> int:
    return sum(len(str(message.get("content") or "")) for message in messages)


def _strip_trailing_continuation_users(
    messages: list[dict[str, Any]], tail: str,
) -> list[dict[str, Any]]:
    working = [dict(message) for message in messages]
    while working and working[-1].get("role") == "user" and working[-1].get("content") == tail:
        working.pop()
    return working


def _append_single_continuation_user(
    messages: list[dict[str, Any]], tail: str,
) -> list[dict[str, Any]]:
    projected = [dict(message) for message in messages]
    while projected and projected[-1].get("role") == "user" and projected[-1].get("content") == tail:
        projected.pop()
    projected.append({"role": "user", "content": tail})
    return projected


def _continuation_tail_count(messages: list[dict[str, Any]], tail: str) -> int:
    return sum(
        1 for message in messages
        if message.get("role") == "user" and message.get("content") == tail
    )


def _prose_outside_tool_markup(text: str) -> str:
    without_blocks = re.sub(r"<tool_call>.*?</tool_call>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    without_tags = re.sub(r"<[^>]+>", " ", without_blocks)
    return re.sub(r"\s+", " ", without_tags).strip()


def classify_stage1_continuation_usability(content: str | None) -> dict[str, Any]:
    """Strict Stage 1 given-input continuation judge (no tool execution)."""
    text = (content or "").strip()
    tool_call_only = False
    if text:
        lowered = text.lower()
        if "<tool_call>" in lowered or ("<function=" in lowered and "parameter=" in lowered):
            tool_call_only = len(_prose_outside_tool_markup(text)) < 16
        elif "tools.exec_command" in lowered or "function=exec" in lowered:
            tool_call_only = True
    return {
        "content_nonempty": bool(text),
        "tool_call_only": tool_call_only,
        "usable_stage1_given_input_continuation": bool(text) and not tool_call_only,
    }


def prepare_given_input_continuation(
    messages: list[dict[str, Any]],
    *,
    max_user_tokens: int = 512,
    continuation_user: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compact a saved multi-turn prompt and append one bounded continuation user turn.

    Reuses the pinned non-generative local compaction projection and records
    mimoagent slice status. Does not invoke MimocodeAgent, tools, or ``_do_compact``.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    if type(max_user_tokens) is not int or max_user_tokens < 256:
        raise ValueError("invalid max_user_tokens")
    tail = continuation_user if continuation_user is not None else DEFAULT_STAGE1_CONTINUATION_USER
    if not isinstance(tail, str) or not tail.strip():
        raise ValueError("invalid continuation user message")

    original = [dict(message) for message in messages]
    working = _strip_trailing_continuation_users(original, tail)
    _slice_messages, slice_receipt = _mimoagent_compaction_slice(working)
    compacted, local_receipt = _mimocode_local_compaction_projection(
        working, max_user_tokens=max_user_tokens,
    )
    projected = _append_single_continuation_user(compacted, tail)
    tail_count = _continuation_tail_count(projected, tail)

    receipt: dict[str, Any] = {
        "schema": _SCHEMA,
        "stage1_path": "given_input_local_compaction_plus_single_continuation_turn",
        "generative_native_do_compact": False,
        "tool_loop_required": False,
        "mimoagent_slice": slice_receipt,
        "local_compaction": local_receipt,
        "message_count_before": len(original),
        "message_count_working": len(working),
        "message_count_after": len(projected),
        "content_chars_before": _content_chars(original),
        "content_chars_after": _content_chars(projected),
        "continuation_user_chars": len(tail),
        "continuation_tail_count": tail_count,
        "max_user_tokens": max_user_tokens,
    }
    return projected, receipt


def chat_completions_input_tokens_body(
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float = 0.4,
    seed: int | None = 1,
    enable_thinking: bool = True,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a raw llama.cpp ``/v1/chat/completions/input_tokens`` JSON body."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if seed is not None:
        body["seed"] = seed
    if extra:
        body.update(extra)
    return body


def native_generative_compact_availability() -> dict[str, Any]:
    """FACT: whether pinned ``MimocodeAgent._do_compact`` can run without a tool loop."""
    return {
        "schema": _NATIVE_AVAIL_SCHEMA,
        "standalone_do_compact_without_query_loop": True,
        "compact_tool_defers_to_next_query": True,
        "tool_execution_required_for_do_compact": False,
        "mimocode_agent_instance_required": True,
        "model_endpoint_required": True,
        "full_harness_tool_turn_loop_required": False,
        "stage2_tool_loop_required_for_direct_do_compact": False,
        "blocked": False,
        "blocked_code": None,
        "evidence": "mimoagent MimocodeAgent._do_compact issues a plain model.query (no tools); "
        "mimo_harness calls agent_ref._do_compact() directly on overflow recovery.",
    }


def run_native_do_compact_on_messages(
    messages: list[dict[str, Any]],
    *,
    base_url: str,
    model_name: str,
    api_key: str = "local",
    max_tokens: int = 2048,
    temperature: float = 0.4,
    enable_thinking: bool = True,
    context_window: int = 16384,
    compaction_buffer: int = 1024,
    http_captures: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Invoke generative native compaction once. Does not execute tools or agent ``query()``."""
    from mimoagent.agents.mimocode import MimocodeAgent
    from mimoagent.environments.local import LocalEnvironment
    from mimoagent.models.openai_chat import OpenAIChatModel, _CLIENT_KWARGS

    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    captures = http_captures if http_captures is not None else []

    class _CapturingOpenAIChatModel(OpenAIChatModel):
        def _query(self, messages: list[dict[str, Any]], **kwargs: Any) -> tuple[Any, dict[str, Any]]:
            call_kwargs = {
                k: v for k, v in (self.config.model_kwargs | kwargs).items() if k not in _CLIENT_KWARGS
            }
            stream = bool(call_kwargs.pop("stream", False))
            request_body: dict[str, Any] = {
                "model": self.config.model_name,
                "messages": messages,
                "stream": stream,
                **call_kwargs,
            }
            captures.append({"phase": "native_compact_summary", "direction": "request", "body": request_body})
            token_count, payload = super()._query(messages, **kwargs)
            captures.append({
                "phase": "native_compact_summary",
                "direction": "response",
                "body": {
                    "content": payload.get("content"),
                    "reasoning_content": payload.get("reasoning_content"),
                    "tool_calls": payload.get("tool_calls"),
                    "input_tokens": getattr(token_count, "input_tokens", None),
                    "output_tokens": getattr(token_count, "output_tokens", None),
                },
            })
            return token_count, payload

    model = _CapturingOpenAIChatModel(
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        model_kwargs={
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        },
    )
    work_dir = Path(tempfile.mkdtemp(prefix="stage1-native-compact-"))
    env = LocalEnvironment(cwd=str(work_dir), timeout=60)
    env.start()
    agent = MimocodeAgent(
        model=model,
        env=env,
        tools=[],
        show_context_usage=False,
        msg_path=None,
        step_limit=0,
        compaction_context_window=context_window,
        compaction_buffer_tokens=compaction_buffer,
        compaction_threshold_tokens=context_window - compaction_buffer,
    )
    agent.messages = [dict(message) for message in messages]
    before_count = len(agent.messages)
    compact_before = int(getattr(agent, "_compact_count", 0))
    agent._do_compact()
    compact_after = int(getattr(agent, "_compact_count", 0))
    succeeded = compact_after > compact_before
    receipt: dict[str, Any] = {
        "generative_native_do_compact": succeeded,
        "tool_loop_required": False,
        "native_compact_applied": succeeded,
        "compact_count_before": compact_before,
        "compact_count_after": compact_after,
        "message_count_before": before_count,
        "message_count_after": len(agent.messages),
        "content_chars_before": _content_chars(messages),
        "content_chars_after": _content_chars(agent.messages),
        "http_capture_count": len(captures),
    }
    if not succeeded:
        receipt["failure"] = "native_compact_no_change"
    return [dict(message) for message in agent.messages], receipt


def prepare_given_input_native_compact_continuation(
    messages: list[dict[str, Any]],
    *,
    base_url: str,
    model_name: str,
    continuation_user: str | None = None,
    http_captures: list[dict[str, Any]] | None = None,
    **native_compact_kwargs: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generative native ``_do_compact`` then exactly one continuation user turn."""
    tail = continuation_user if continuation_user is not None else DEFAULT_STAGE1_CONTINUATION_USER
    original = [dict(message) for message in messages]
    working = _strip_trailing_continuation_users(original, tail)
    compacted, native_receipt = run_native_do_compact_on_messages(
        working,
        base_url=base_url,
        model_name=model_name,
        http_captures=http_captures,
        **native_compact_kwargs,
    )
    projected = _append_single_continuation_user(compacted, tail)
    receipt: dict[str, Any] = {
        "schema": _SCHEMA,
        "stage1_path": "given_input_native_do_compact_plus_single_continuation_turn",
        "generative_native_do_compact": native_receipt.get("native_compact_applied", False),
        "tool_loop_required": False,
        "native_compaction": native_receipt,
        "message_count_before": len(original),
        "message_count_working": len(working),
        "message_count_after": len(projected),
        "continuation_tail_count": _continuation_tail_count(projected, tail),
    }
    return projected, receipt