"""Stage 1 given-input Checkpoint / Compaction / Continuation policy (no tool-loop repair)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Literal

from runtime.mimo_stage1_gold_lock_given_input import (
    PURPOSE_MARKER,
    STAGE1_GOLD_COMPARISON_CONTINUATION_USER,
    STAGE1_GOLD_GIVEN_INPUT_SYSTEM,
    UNRESOLVED_VERBATIM_HEADER,
    _unresolved_verbatim_snippets,
    build_native_generative_compact_input_messages,
    build_s12_checkpoint_transcript,
    build_stage1_gold_lock_long_given_input_messages,
    compaction_ready_openai_messages,
    load_gold_lock,
    verify_gold_lock_handoff,
    verify_native_compact_structural_handoff,
    write_given_input_checkpoint_snapshot,
)
from runtime.mimo_stage1_given_input_continuation import (
    chat_completions_input_tokens_body,
    prepare_given_input_continuation,
    prepare_given_input_native_compact_continuation,
)
from runtime.mimo_stage2_disposable_gate import read_upstream_input_tokens

_POLICY_SCHEMA = "ai-core.mimo-stage1-given-input-checkpoint-policy/v1"
_HARNESS_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CHECKPOINT_DIR = (
    _HARNESS_ROOT / "evidence" / "temp" / "stage1_given_input_checkpoint_policy"
)
_CHECKPOINT_FILENAME = "given_input_checkpoint_snapshot.json"
_LOCKED_CONTEXT_WINDOW = 16384
_DEFAULT_COMPACTION_BUFFER = 1024
_DEFAULT_CONTINUATION_MAX_TOKENS = 1024
_CHARS_PER_TOKEN_ESTIMATE = 4

CompactBackend = Literal["local", "native"]
CompactionDecision = Literal[
    "skip_uncompressed",
    "compact_local",
    "compact_native",
    "compact_backend_unselected",
]


def stage1_checkpoint_policy_rules() -> dict[str, Any]:
    """Human- and test-readable policy contract (no inference)."""
    return {
        "schema": _POLICY_SCHEMA,
        "checkpoint": {
            "always_persist": True,
            "checkpoint_path_optional_override_only": True,
            "default_snapshot_path": (
                "evidence/temp/stage1_given_input_checkpoint_policy/"
                "answered_item_count_<n>/given_input_checkpoint_snapshot.json"
            ),
            "source": "build_s12_checkpoint_transcript + write_given_input_checkpoint_snapshot",
            "protected_fields": [
                "purpose",
                "plain_text_no_tools_constraints",
                "locked_item_ids",
                "confirmed_s12_answers",
                "unresolved_verbatim_questions",
            ],
            "grading_gold_in_inference_messages": False,
        },
        "compaction": {
            "skip_when": "protected_given_input_plus_continuation fits locked ctx with answer reserve",
            "compact_when": "estimated_input_exceeds_budget OR explicit_request_compact",
            "default_overflow_backend": "unselected_pending_measurement",
            "backends": {
                "local": "explicit diagnostic override only; rejected for adoption after quality regression",
                "native": "explicit candidate only; prepare_given_input_native_compact_continuation with anchor-first input",
            },
            "forbidden": ["repair_prompt", "tool_loop_continuation"],
        },
        "context": {
            "locked_context_window": _LOCKED_CONTEXT_WINDOW,
            "compaction_buffer_tokens": _DEFAULT_COMPACTION_BUFFER,
            "continuation_max_tokens_default": _DEFAULT_CONTINUATION_MAX_TOKENS,
            "max_input_tokens_formula": "context_window - continuation_max_tokens - compaction_buffer",
        },
        "stage1_complete": False,
    }


def answer_reserve_tokens(
    *,
    continuation_max_tokens: int = _DEFAULT_CONTINUATION_MAX_TOKENS,
    compaction_buffer: int = _DEFAULT_COMPACTION_BUFFER,
) -> int:
    if continuation_max_tokens < 1 or compaction_buffer < 1:
        raise ValueError("invalid continuation or compaction buffer")
    return continuation_max_tokens + compaction_buffer


def max_input_tokens_for_context(
    *,
    context_window: int = _LOCKED_CONTEXT_WINDOW,
    continuation_max_tokens: int = _DEFAULT_CONTINUATION_MAX_TOKENS,
    compaction_buffer: int = _DEFAULT_COMPACTION_BUFFER,
) -> int:
    reserve = answer_reserve_tokens(
        continuation_max_tokens=continuation_max_tokens,
        compaction_buffer=compaction_buffer,
    )
    budget = context_window - reserve
    if budget < 1:
        raise ValueError("context window too small for answer reserve")
    return budget


def default_checkpoint_snapshot_path(*, answered_item_count: int = 10) -> Path:
    """Deterministic harness temp path when ``checkpoint_path`` is not supplied."""
    if answered_item_count < 0:
        raise ValueError("invalid answered_item_count")
    return (
        _DEFAULT_CHECKPOINT_DIR
        / f"answered_item_count_{answered_item_count}"
        / _CHECKPOINT_FILENAME
    )


def resolve_checkpoint_path(
    checkpoint_path: Path | None,
    *,
    answered_item_count: int = 10,
) -> Path:
    return checkpoint_path if checkpoint_path is not None else default_checkpoint_snapshot_path(
        answered_item_count=answered_item_count,
    )


def default_estimate_input_tokens(messages: list[dict[str, Any]]) -> int:
    """Conservative offline estimate (chars/4); inject server ``input_tokens`` when available."""
    chars = sum(len(str(message.get("content") or "")) for message in messages)
    return max(1, chars // _CHARS_PER_TOKEN_ESTIMATE)


def native_tokenizer_input_measurement(
    *,
    base_url: str,
    model_name: str,
    max_tokens: int = _DEFAULT_CONTINUATION_MAX_TOKENS,
    temperature: float = 0.4,
    seed: int | None = 1,
    enable_thinking: bool = True,
    http_post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> Callable[[list[dict[str, Any]]], int]:
    """Return a measurer using the existing llama.cpp input-token endpoint.

    The callback performs no generation. It is intentionally explicit so the
    caller can keep offline policy tests and real tokenizer measurement
    separate. The existing disposable-gate HTTP helper owns response
    validation; no token estimate is promoted when the endpoint is absent.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url is required for native tokenizer measurement")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name is required for native tokenizer measurement")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")

    def measure(messages: list[dict[str, Any]]) -> int:
        body = chat_completions_input_tokens_body(
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            enable_thinking=enable_thinking,
        )
        return read_upstream_input_tokens(
            base_url,
            body,
            http_post_fn=http_post_fn,
        )

    return measure


def extract_protected_given_input_state(
    checkpoint_receipt: dict[str, Any],
    checkpoint_messages: list[dict[str, Any]],
    *,
    gold_lock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize protected checkpoint fields without grading-gold payloads."""
    text = "\n".join(str(message.get("content") or "") for message in checkpoint_messages)
    unresolved_ids = list(checkpoint_receipt.get("unresolved_item_ids") or [])
    unresolved_blocks: list[dict[str, str]] = []
    by_id = {
        item["id"]: item
        for item in (gold_lock or {}).get("included_items") or []
    }
    for item_id in unresolved_ids:
        excerpt = ""
        marker = f"[{item_id}]"
        if UNRESOLVED_VERBATIM_HEADER in text and marker in text:
            tail = text.split(UNRESOLVED_VERBATIM_HEADER, 1)[1]
            if marker in tail:
                start = tail.index(marker)
                rest = tail[start:]
                end = rest.find("\n\n[", len(marker))
                excerpt = (rest if end < 0 else rest[:end]).strip()
        elif marker in text:
            start = text.index(marker)
            rest = text[start:]
            end = rest.find("\n\n[", len(marker))
            excerpt = (rest if end < 0 else rest[:end]).strip()
        elif item_id in by_id:
            verbatim = str(by_id[item_id].get("verbatim_q") or "")
            excerpt = f"[{item_id}]\n{verbatim}"
        if excerpt:
            unresolved_blocks.append({"item_id": item_id, "verbatim_excerpt": excerpt[:240]})

    return {
        "purpose": PURPOSE_MARKER,
        "constraints": {
            "plain_text_only": True,
            "no_tools": "Do not use tools" in text,
            "system_prompt": STAGE1_GOLD_GIVEN_INPUT_SYSTEM,
        },
        "locked_item_ids": list(checkpoint_receipt.get("item_ids") or []),
        "confirmed_s12_item_ids": list(checkpoint_receipt.get("confirmed_item_ids") or []),
        "unresolved_item_ids": list(checkpoint_receipt.get("unresolved_item_ids") or []),
        "unresolved_verbatim_blocks": unresolved_blocks,
        "grading_gold_included": False,
    }


def grading_gold_absent_from_messages(
    messages: list[dict[str, Any]],
    gold_lock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """FACT check: explicit bench grading-gold payloads were not injected into inference messages."""
    blob = "\n".join(str(message.get("content") or "") for message in messages)
    lowered = blob.lower()
    forbidden_markers = (
        "grading gold:",
        "grading_gold_value",
        "published_appendix_gold_lock.json",
        "stage1_published_appendix_gold_lock",
    )
    marker_hits = [marker for marker in forbidden_markers if marker.lower() in lowered]
    structured_hits: list[str] = []
    if gold_lock:
        for item in gold_lock.get("included_items") or []:
            item_id = item["id"]
            gold = item.get("gold") or {}
            gtype = str(gold.get("type") or "")
            val = str(gold.get("value") or "")
            needle = f"[{item_id}] grading gold:"
            if needle.lower() in lowered:
                structured_hits.append(item_id)
                continue
            if gtype and val and f'"type": "{gtype}"' in blob and f'"value": "{val}"' in blob:
                structured_hits.append(item_id)
    leak_ids = sorted(set(structured_hits))
    return {
        "explicit_grading_gold_marker_hits": marker_hits,
        "structured_grading_gold_leak_item_ids": leak_ids,
        "grading_gold_absent": not marker_hits and not leak_ids,
    }


def decide_compaction(
    *,
    estimated_input_tokens: int,
    max_input_tokens: int,
    request_compact: bool = False,
    compact_backend: CompactBackend | None = None,
) -> CompactionDecision:
    if not request_compact and estimated_input_tokens <= max_input_tokens:
        return "skip_uncompressed"
    if compact_backend is None:
        return "compact_backend_unselected"
    if compact_backend == "native":
        return "compact_native"
    return "compact_local"


def _append_continuation_tail(messages: list[dict[str, Any]], tail: str) -> list[dict[str, Any]]:
    projected = [dict(message) for message in messages]
    if not (projected and projected[-1].get("role") == "user" and projected[-1].get("content") == tail):
        projected.append({"role": "user", "content": tail})
    return projected


def _record_post_compaction_capacity(
    projected: list[dict[str, Any]],
    *,
    policy_receipt: dict[str, Any],
    native_input_token_measure: Callable[[list[dict[str, Any]]], int] | None,
    max_input_tokens: int,
    context_window: int,
) -> None:
    """Remeasure a compacted projection through the existing native callback.

    A structural handoff is not a capacity proof. When the real tokenizer is
    available, refuse a projection that still cannot leave the configured
    continuation reserve. No estimate is promoted to a native measurement.
    """
    if native_input_token_measure is None:
        policy_receipt["post_compaction_input_tokens"] = None
        policy_receipt["post_compaction_measurement_source"] = None
        policy_receipt["post_compaction_capacity_judgement"] = {
            "measured": False,
            "status": "UNKNOWN_NATIVE_REMEASUREMENT_UNAVAILABLE",
        }
        return
    measured_after = native_input_token_measure(projected)
    if type(measured_after) is not int or measured_after < 1:
        raise RuntimeError("native tokenizer returned invalid post-compaction input token count")
    capacity = {
        "input_tokens": measured_after,
        "context_window": context_window,
        "max_input_tokens": max_input_tokens,
        "answer_reserve_satisfied": measured_after <= max_input_tokens,
        "remaining_context_tokens": max(0, context_window - measured_after),
        "measured": True,
    }
    policy_receipt["post_compaction_input_tokens"] = measured_after
    policy_receipt["post_compaction_measurement_source"] = "native_tokenizer_endpoint"
    policy_receipt["post_compaction_capacity_judgement"] = capacity
    if measured_after > max_input_tokens:
        raise RuntimeError(
            "compaction did not restore input within context and answer reserve"
        )


def apply_stage1_given_input_checkpoint_policy(
    *,
    continuation_user: str | None = None,
    answered_item_count: int = 10,
    context_window: int = _LOCKED_CONTEXT_WINDOW,
    continuation_max_tokens: int = _DEFAULT_CONTINUATION_MAX_TOKENS,
    compaction_buffer: int = _DEFAULT_COMPACTION_BUFFER,
    request_compact: bool = False,
    compact_backend: CompactBackend | None = None,
    local_max_user_tokens: int = 4096,
    checkpoint_path: Path | None = None,
    estimate_input_tokens: Callable[[list[dict[str, Any]]], int] | None = None,
    native_input_token_measure: Callable[[list[dict[str, Any]]], int] | None = None,
    native_compact_runner: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] | None = None,
    gold_lock_path: Path | None = None,
    s12_results_dir: Path | None = None,
    base_url: str | None = None,
    model_name: str | None = None,
    **native_compact_kwargs: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Checkpoint always; compaction only on overflow or explicit request; single continuation turn."""
    tail = continuation_user or STAGE1_GOLD_COMPARISON_CONTINUATION_USER
    estimator = estimate_input_tokens or default_estimate_input_tokens
    max_input = max_input_tokens_for_context(
        context_window=context_window,
        continuation_max_tokens=continuation_max_tokens,
        compaction_buffer=compaction_buffer,
    )

    compaction_messages, build_receipt = build_stage1_gold_lock_long_given_input_messages(
        gold_lock_path=gold_lock_path,
        s12_results_dir=s12_results_dir,
        answered_item_count=answered_item_count,
    )
    checkpoint_messages, checkpoint_receipt = build_s12_checkpoint_transcript(
        gold_lock_path=gold_lock_path,
        s12_results_dir=s12_results_dir,
        answered_item_count=answered_item_count,
    )
    gold_lock = load_gold_lock(gold_lock_path)
    protected_state = extract_protected_given_input_state(
        checkpoint_receipt, checkpoint_messages, gold_lock=gold_lock,
    )
    checkpoint_receipt_out = {**checkpoint_receipt, "protected_state": protected_state}

    resolved_checkpoint_path = resolve_checkpoint_path(
        checkpoint_path,
        answered_item_count=answered_item_count,
    )
    try:
        checkpoint_snapshot = write_given_input_checkpoint_snapshot(
            checkpoint_messages,
            resolved_checkpoint_path,
            receipt=checkpoint_receipt_out,
        )
    except OSError as error:
        raise RuntimeError(
            f"checkpoint persistence failed (fail closed): {resolved_checkpoint_path}"
        ) from error

    unresolved_ids = build_receipt["unresolved_item_ids"]
    verbatim_snippets = _unresolved_verbatim_snippets(gold_lock, unresolved_ids)

    wire_before_compact = compaction_ready_openai_messages(
        _append_continuation_tail(compaction_messages, tail),
    )
    estimated = estimator(wire_before_compact)
    measured: int | None = None
    if native_input_token_measure is not None:
        measured = native_input_token_measure(wire_before_compact)
        if type(measured) is not int or measured < 1:
            raise RuntimeError("native tokenizer returned invalid input token count")
    decision_input_tokens = measured if measured is not None else estimated
    decision = decide_compaction(
        estimated_input_tokens=decision_input_tokens,
        max_input_tokens=max_input,
        request_compact=request_compact,
        compact_backend=compact_backend,
    )

    policy_receipt: dict[str, Any] = {
        "schema": _POLICY_SCHEMA,
        "policy_rules": stage1_checkpoint_policy_rules(),
        "checkpoint_snapshot": checkpoint_snapshot,
        "checkpoint_path": str(resolved_checkpoint_path),
        "protected_state": protected_state,
        "build_receipt_schema": build_receipt.get("schema"),
        "decision": decision,
        "request_compact": request_compact,
        "compact_backend": compact_backend,
        "estimated_input_tokens": estimated,
        "measured_input_tokens": measured,
        "input_token_measurement_source": (
            "native_tokenizer_endpoint" if measured is not None else "offline_chars_per_four_estimate"
        ),
        "capacity_judgement": {
            "input_tokens": decision_input_tokens,
            "max_input_tokens": max_input,
            "answer_reserve_tokens": answer_reserve_tokens(
                continuation_max_tokens=continuation_max_tokens,
                compaction_buffer=compaction_buffer,
            ),
            "remaining_context_tokens": max(0, context_window - decision_input_tokens),
            "answer_reserve_satisfied": decision_input_tokens <= max_input,
            "measured": measured is not None,
        },
        "max_input_tokens": max_input,
        "context_window": context_window,
        "answer_reserve_tokens": answer_reserve_tokens(
            continuation_max_tokens=continuation_max_tokens,
            compaction_buffer=compaction_buffer,
        ),
        "continuation_max_tokens": continuation_max_tokens,
        "repair_prompt": False,
        "tool_loop_continuation": False,
        "model_inference": False,
        "stage1_complete": False,
    }

    if decision == "skip_uncompressed":
        projected = wire_before_compact
        gold_check = grading_gold_absent_from_messages(projected, gold_lock)
        handoff = verify_gold_lock_handoff(
            compaction_messages,
            projected,
            item_ids=build_receipt["item_ids"],
            confirmed_fingerprints=build_receipt["confirmed_fingerprints"],
            unresolved_item_ids=unresolved_ids,
            unresolved_verbatim_snippets=verbatim_snippets,
        )
        policy_receipt["stage1_path"] = "gold_lock_uncompressed_plus_continuation"
        policy_receipt["compaction_skipped"] = True
        policy_receipt["compaction_applied"] = False
        policy_receipt["handoff"] = handoff
        policy_receipt["grading_gold_check"] = gold_check
        return projected, policy_receipt

    if decision == "compact_backend_unselected":
        raise RuntimeError(
            "context overflow requires an explicitly selected compaction candidate; "
            "native compaction remains unadopted pending measurement"
        )

    if decision == "compact_local":
        projected, glue = prepare_given_input_continuation(
            list(compaction_messages) + [{"role": "user", "content": tail}],
            max_user_tokens=local_max_user_tokens,
            continuation_user=tail,
        )
        handoff = verify_gold_lock_handoff(
            compaction_messages,
            projected,
            item_ids=build_receipt["item_ids"],
            confirmed_fingerprints=build_receipt["confirmed_fingerprints"],
            unresolved_item_ids=unresolved_ids,
            unresolved_verbatim_snippets=verbatim_snippets,
        )
        gold_check = grading_gold_absent_from_messages(projected, gold_lock)
        policy_receipt.update({
            "stage1_path": glue.get("stage1_path"),
            "compaction_skipped": False,
            "compaction_applied": True,
            "glue": glue,
            "handoff": handoff,
            "grading_gold_check": gold_check,
            "local_max_user_tokens": local_max_user_tokens,
        })
        _record_post_compaction_capacity(
            projected,
            policy_receipt=policy_receipt,
            native_input_token_measure=native_input_token_measure,
            max_input_tokens=max_input,
            context_window=context_window,
        )
        return projected, policy_receipt

    native_messages, shape_receipt = build_native_generative_compact_input_messages(
        gold_lock_path=gold_lock_path,
        s12_results_dir=s12_results_dir,
        answered_item_count=answered_item_count,
    )
    runner = native_compact_runner
    if runner is None:
        if not base_url or not model_name:
            raise ValueError("native compact requires base_url and model_name or native_compact_runner")
        runner = lambda msgs, **kw: prepare_given_input_native_compact_continuation(  # noqa: E731
            msgs,
            base_url=base_url,
            model_name=model_name,
            continuation_user=tail,
            **native_compact_kwargs,
        )
    projected, glue = runner(native_messages, continuation_user=tail)
    compacted_only = projected
    if projected and projected[-1].get("role") == "user" and projected[-1].get("content") == tail:
        compacted_only = projected[:-1]
    native_handoff = verify_native_compact_structural_handoff(
        compacted_only,
        item_ids=shape_receipt["item_ids"],
        confirmed_fingerprints=checkpoint_receipt["confirmed_fingerprints"],
        unresolved_item_ids=unresolved_ids,
        unresolved_verbatim_snippets=verbatim_snippets,
    )
    gold_check = grading_gold_absent_from_messages(projected, gold_lock)
    policy_receipt.update({
        "stage1_path": glue.get("stage1_path"),
        "compaction_skipped": False,
        "compaction_applied": True,
        "glue": glue,
        "native_input_shape": shape_receipt,
        "native_structural_handoff": native_handoff,
        "grading_gold_check": gold_check,
    })
    _record_post_compaction_capacity(
        projected,
        policy_receipt=policy_receipt,
        native_input_token_measure=native_input_token_measure,
        max_input_tokens=max_input,
        context_window=context_window,
    )
    return projected, policy_receipt


def policy_receipt_json(receipt: dict[str, Any]) -> str:
    return json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
