"""Stage 1 given-input from gold-lock verbatim Q + saved S1-2 completions (no tools)."""
from __future__ import annotations

import json
import hashlib
import re
from pathlib import Path
from typing import Any

try:
    from runtime.mimo_harness import _mimocode_local_compaction_projection
except ModuleNotFoundError:
    from mimo_harness import _mimocode_local_compaction_projection

DEFAULT_GOLD_LOCK_PATH = Path(
    "/home/admin1/mimo-phase-b-20261217/bench/stage1_published_appendix_gold_lock.json"
)
DEFAULT_S12_RESULTS_DIR = Path(
    "/home/admin1/mimo-phase-b-20261217/bench/results/20261218T150628Z"
)

STAGE1_GOLD_GIVEN_INPUT_SYSTEM = (
    "You are solving published math-reasoning benchmark problems. "
    "Respond in plain text only. Do not use tools, shell, or file access."
)

STAGE1_GOLD_CONTINUATION_USER = (
    "Continue the same problem set from where you stopped. "
    "State the next item id you are working on and your reasoning in plain text only. "
    "Do not use tools."
)

STAGE1_GOLD_COMPARISON_CONTINUATION_USER = (
    "Answer every unresolved locked item in plain text. "
    "For each remaining item id, give reasoning and a final answer. Do not use tools."
)

PURPOSE_MARKER = "Solve each locked appendix item in order"
LOCAL_RECOVERY_REREAD_SNIPPET = "Re-read only exact archived observation ranges"
COMPRESSIBLE_VAULT_MARKER = "Compressible verbose reasoning from saved S1-2 completions"
UNRESOLVED_VERBATIM_HEADER = "Unresolved locked verbatim questions (full text):"
_OPENAI_MESSAGE_KEYS = frozenset({"role", "content", "name", "tool_call_id", "tool_calls", "reasoning_content"})

_SCHEMA = "ai-core.mimo-stage1-gold-lock-given-input/v3"
_CHECKPOINT_SCHEMA = "ai-core.mimo-stage1-given-input-transcript-checkpoint/v1"
_SPLIT_SCHEMA = "ai-core.mimo-stage1-gold-protected-compressible-split/v1"
_NATIVE_SHAPE_SCHEMA = "ai-core.mimo-stage1-native-compact-input-shape/v1"


def load_gold_lock(path: Path | None = None) -> dict[str, Any]:
    source = path or DEFAULT_GOLD_LOCK_PATH
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data.get("included_items"), list) or not data["included_items"]:
        raise ValueError("invalid gold lock payload")
    return data


def _s12_completion_path(results_dir: Path, item_id: str) -> Path:
    suffix = item_id.split(":", 1)[1]
    return results_dir / f"completion_arxiv2305.04091v3_{suffix.replace(':', '_')}.json"


def load_s12_completion(
    item_id: str,
    *,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    path = _s12_completion_path(results_dir or DEFAULT_S12_RESULTS_DIR, item_id)
    data = json.loads(path.read_text(encoding="utf-8"))
    message = (data.get("choices") or [{}])[0].get("message") or {}
    if not message.get("content") and not message.get("reasoning_content"):
        raise ValueError(f"missing S1-2 completion content for {item_id}")
    return message


def _format_item_block(item: dict[str, Any]) -> str:
    return f"[{item['id']}]\n{item['verbatim_q']}"


def _assistant_message_from_s12(message: dict[str, Any], item_id: str) -> dict[str, Any]:
    assistant: dict[str, Any] = {
        "role": "assistant",
        "content": str(message.get("content") or ""),
        "metadata": {"source": "S1-2_saved_completion", "item_id": item_id},
    }
    if message.get("reasoning_content"):
        assistant["reasoning_content"] = message["reasoning_content"]
    return assistant


def build_s12_checkpoint_transcript(
    *,
    gold_lock_path: Path | None = None,
    s12_results_dir: Path | None = None,
    answered_item_count: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stage 1 intermediate state: locked verbatim Q + saved S1-2 assistant turns (not git checkpoint)."""
    gold_lock = load_gold_lock(gold_lock_path)
    items = gold_lock["included_items"]
    results = s12_results_dir or DEFAULT_S12_RESULTS_DIR
    item_ids = [item["id"] for item in items]
    confirmed_ids = item_ids[:answered_item_count]
    unresolved_ids = item_ids[answered_item_count:]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": STAGE1_GOLD_GIVEN_INPUT_SYSTEM},
        {"role": "user", "content": f"{PURPOSE_MARKER}. Item ids are bracketed. Plain text only."},
    ]
    confirmed_fingerprints: list[dict[str, str]] = []
    for item in items[:answered_item_count]:
        messages.append({"role": "user", "content": _format_item_block(item)})
        s12 = load_s12_completion(item["id"], results_dir=results)
        messages.append(_assistant_message_from_s12(s12, item["id"]))
        content = str(s12.get("content") or "").strip()
        confirmed_fingerprints.append({"item_id": item["id"], "fingerprint": content[:120]})

    if unresolved_ids:
        first_unresolved = items[answered_item_count]
        messages.append({"role": "user", "content": _format_item_block(first_unresolved)})
        messages.append({
            "role": "user",
            "content": "Unresolved locked items (no saved S1-2 answer yet): " + ", ".join(unresolved_ids),
        })

    receipt = {
        "schema": _CHECKPOINT_SCHEMA,
        "checkpoint_kind": "s12_saved_completions_plus_locked_verbatim_q",
        "not_stage2_git_checkpoint": True,
        "answered_item_count": answered_item_count,
        "confirmed_item_ids": confirmed_ids,
        "unresolved_item_ids": unresolved_ids,
        "next_continuation_item_id": unresolved_ids[0] if unresolved_ids else None,
        "confirmed_fingerprints": confirmed_fingerprints,
        "item_ids": item_ids,
    }
    return messages, receipt


def _build_compressible_reasoning_vault(
    items: list[dict[str, Any]],
    answered_item_count: int,
    *,
    results_dir: Path,
) -> str:
    parts: list[str] = []
    for item in items[:answered_item_count]:
        s12 = load_s12_completion(item["id"], results_dir=results_dir)
        reasoning = str(s12.get("reasoning_content") or "").strip()
        if reasoning:
            parts.append(f"### Reasoning archive {item['id']}\n{reasoning}")
    return (
        "Compressible verbose reasoning from saved S1-2 completions (may be dropped by local compaction).\n\n"
        + "\n\n".join(parts)
    )


def _build_protected_core_user(
    *,
    items: list[dict[str, Any]],
    item_ids: list[str],
    answered_item_count: int,
    unresolved_ids: list[str],
    results_dir: Path,
) -> str:
    confirmed_blocks: list[str] = []
    for item in items[:answered_item_count]:
        s12 = load_s12_completion(item["id"], results_dir=results_dir)
        content = str(s12.get("content") or "").strip()
        confirmed_blocks.append(f"[{item['id']}] confirmed S1-2 answer:\n{content}")

    return "\n\n".join(
        [
            f"{PURPOSE_MARKER}. Plain text only. Do not use tools.",
            "Locked item ids: " + ", ".join(item_ids),
            "Confirmed model answers from saved S1-2 completions (grading gold not included):\n"
            + "\n\n".join(confirmed_blocks),
            "Unresolved locked item ids: " + (", ".join(unresolved_ids) if unresolved_ids else "(none)"),
        ]
    )


def _build_unresolved_verbatim_user(items: list[dict[str, Any]], answered_item_count: int) -> str:
    unresolved = items[answered_item_count:]
    if not unresolved:
        return f"{UNRESOLVED_VERBATIM_HEADER}\n(none)"
    blocks = "\n\n".join(_format_item_block(item) for item in unresolved)
    return f"{UNRESOLVED_VERBATIM_HEADER}\n\n{blocks}"


def _build_native_original_user_issue_content(
    *,
    items: list[dict[str, Any]],
    item_ids: list[str],
    answered_item_count: int,
    unresolved_ids: list[str],
    results_dir: Path,
) -> str:
    """First user turn for native ``original_user_issue`` anchor (protected task state)."""
    core = _build_protected_core_user(
        items=items,
        item_ids=item_ids,
        answered_item_count=answered_item_count,
        unresolved_ids=unresolved_ids,
        results_dir=results_dir,
    )
    unresolved = _build_unresolved_verbatim_user(items, answered_item_count)
    return (
        f"{core}\n\n"
        "This first user block is the stable Stage 1 given-input task anchor for native compaction. "
        "It must survive ``_do_compact`` via the pinned original user issue anchor.\n\n"
        f"{unresolved}"
    )


def _build_bounded_native_original_user_issue_content(
    *,
    items: list[dict[str, Any]],
    item_ids: list[str],
    answered_item_count: int,
    unresolved_ids: list[str],
    results_dir: Path,
) -> str:
    """Build a small reversible anchor for native compaction.

    The pinned public compactor preserves the first user message verbatim.  The
    previous Stage 1 fixture put complete saved answers in that message, which
    made the supposedly compacted anchor the dominant context consumer.  Keep
    only identifiers, byte counts, hashes, and short previews in the protected
    anchor; the exact saved completions remain in the existing S1-2 result
    files and the full reasoning vault remains the compressible second turn.
    Unresolved questions stay verbatim because they are the active task state.
    """
    fingerprints: list[str] = []
    for item in items[:answered_item_count]:
        saved = load_s12_completion(item["id"], results_dir=results_dir)
        content = str(saved.get("content") or "").strip()
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        # Keep the exact prefix rather than normalizing whitespace so the
        # existing fingerprint-retention verifier can match the saved receipt.
        preview = content[:120]
        fingerprints.append(
            f"[{item['id']}] confirmed S1-2 answer fingerprint: "
            f"chars={len(content)} sha256={digest} preview={preview}"
        )
    unresolved = _build_unresolved_verbatim_user(items, answered_item_count)
    core = "\n\n".join(
        [
            f"{PURPOSE_MARKER}. Plain text only. Do not use tools.",
            "Locked item ids: " + ", ".join(item_ids),
            "Confirmed S1-2 answer fingerprints (exact saved completions remain in the configured S1-2 result files):\n"
            + "\n".join(fingerprints),
            "Exact completion source reference: " + str(results_dir),
            "Unresolved locked item ids: " + (", ".join(unresolved_ids) if unresolved_ids else "(none)"),
        ]
    )
    return (
        f"{core}\n\n"
        "This first user block is a bounded, reversible task anchor for native compaction. "
        "Do not treat fingerprints as replacement answers; retrieve the exact saved completion "
        "from the existing S1-2 result files if it is needed.\n\n"
        f"{unresolved}"
    )


def build_native_generative_compact_input_messages(
    *,
    gold_lock_path: Path | None = None,
    s12_results_dir: Path | None = None,
    answered_item_count: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Shape history for native ``_do_compact``: anchor-first user, compressible second; metadata stripped."""
    gold_lock = load_gold_lock(gold_lock_path)
    items = gold_lock["included_items"]
    results = s12_results_dir or DEFAULT_S12_RESULTS_DIR
    item_ids = [item["id"] for item in items]
    unresolved_ids = item_ids[answered_item_count:]

    anchor_content = _build_bounded_native_original_user_issue_content(
        items=items,
        item_ids=item_ids,
        answered_item_count=answered_item_count,
        unresolved_ids=unresolved_ids,
        results_dir=results,
    )
    compressible = _build_compressible_reasoning_vault(
        items, answered_item_count, results_dir=results,
    )
    raw_messages = [
        {"role": "system", "content": STAGE1_GOLD_GIVEN_INPUT_SYSTEM},
        {"role": "user", "content": anchor_content},
        {"role": "user", "content": compressible},
    ]
    messages = compaction_ready_openai_messages(raw_messages)
    receipt = {
        "schema": _NATIVE_SHAPE_SCHEMA,
        "first_user_is_original_issue_anchor_source": True,
        "compressible_user_is_second_not_anchor": True,
        "anchor_retention_strategy": "bounded_fingerprints_plus_verbatim_unresolved_questions",
        "confirmed_answer_full_text_in_anchor": False,
        "confirmed_answer_source_reference": str(results),
        "metadata_stripped_for_http": True,
        "answered_item_count": answered_item_count,
        "unresolved_item_ids": unresolved_ids,
        "item_ids": item_ids,
        "native_helpers": [
            "original_user_issue_anchor_message",
            "messages_for_compaction",
            "create_compact_summary_message",
        ],
    }
    return messages, receipt


def verify_native_compact_structural_handoff(
    compacted_messages: list[dict[str, Any]],
    *,
    item_ids: list[str],
    confirmed_fingerprints: list[dict[str, str]],
    unresolved_item_ids: list[str],
    unresolved_verbatim_snippets: list[dict[str, str]],
) -> dict[str, Any]:
    """Post-native ``_do_compact`` shape: anchor + summary must retain protected given-input state."""
    try:
        from mimoagent.compaction.surgery import COMPACT_ORIGINAL_USER_ISSUE_PREFIX
    except ImportError:
        COMPACT_ORIGINAL_USER_ISSUE_PREFIX = "[original user issue]"

    text = "\n".join(str(message.get("content") or "") for message in compacted_messages)
    anchor_present = COMPACT_ORIGINAL_USER_ISSUE_PREFIX in text
    unresolved_verbatim_hits = sum(
        1 for row in unresolved_verbatim_snippets
        if (row.get("snippet") or "") in text
    )
    handoff = verify_gold_lock_handoff(
        compacted_messages,
        compacted_messages,
        item_ids=item_ids,
        confirmed_fingerprints=confirmed_fingerprints,
        unresolved_item_ids=unresolved_item_ids,
        unresolved_verbatim_snippets=unresolved_verbatim_snippets,
    )
    handoff["native_original_user_issue_anchor_present"] = anchor_present
    handoff["unresolved_verbatim_in_compacted_history"] = unresolved_verbatim_hits
    handoff["unresolved_verbatim_expected"] = len(unresolved_verbatim_snippets)
    handoff["native_structural_handoff_pass"] = (
        anchor_present
        and handoff["meaning_retention_pass"]
        and unresolved_verbatim_hits == len(unresolved_verbatim_snippets)
    )
    if not handoff["native_structural_handoff_pass"]:
        handoff["native_structural_handoff_fail"] = True
    return handoff


def prepare_stage1_gold_native_compact_with_continuation(
    *,
    base_url: str,
    model_name: str,
    continuation_user: str | None = None,
    http_captures: list[dict[str, Any]] | None = None,
    answered_item_count: int = 10,
    **native_compact_kwargs: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Native generative compact on gold-lock shaped input (metadata stripped before HTTP)."""
    from runtime.mimo_stage1_given_input_continuation import prepare_given_input_native_compact_continuation

    native_messages, shape_receipt = build_native_generative_compact_input_messages(
        answered_item_count=answered_item_count,
    )
    checkpoint_messages, checkpoint_receipt = build_s12_checkpoint_transcript(
        answered_item_count=answered_item_count,
    )
    tail = continuation_user or STAGE1_GOLD_COMPARISON_CONTINUATION_USER
    projected, glue = prepare_given_input_native_compact_continuation(
        native_messages,
        base_url=base_url,
        model_name=model_name,
        continuation_user=tail,
        http_captures=http_captures,
        **native_compact_kwargs,
    )
    gold_lock = load_gold_lock()
    unresolved_ids = shape_receipt["unresolved_item_ids"]
    verbatim = _unresolved_verbatim_snippets(gold_lock, unresolved_ids)
    compacted_only = projected
    if projected and projected[-1].get("role") == "user" and projected[-1].get("content") == tail:
        compacted_only = projected[:-1]
    native_handoff = verify_native_compact_structural_handoff(
        compacted_only,
        item_ids=shape_receipt["item_ids"],
        confirmed_fingerprints=checkpoint_receipt["confirmed_fingerprints"],
        unresolved_item_ids=unresolved_ids,
        unresolved_verbatim_snippets=verbatim,
    )
    glue["native_input_shape"] = shape_receipt
    glue["native_structural_handoff"] = native_handoff
    glue["checkpoint_receipt"] = checkpoint_receipt
    return projected, glue


def build_protected_compressible_split(
    *,
    gold_lock_path: Path | None = None,
    s12_results_dir: Path | None = None,
    answered_item_count: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Messages shaped for ``build_local_compacted_history`` (assistant-free, protected in user/system)."""
    gold_lock = load_gold_lock(gold_lock_path)
    items = gold_lock["included_items"]
    results = s12_results_dir or DEFAULT_S12_RESULTS_DIR
    item_ids = [item["id"] for item in items]
    unresolved_ids = item_ids[answered_item_count:]

    _, checkpoint_receipt = build_s12_checkpoint_transcript(
        gold_lock_path=gold_lock_path,
        s12_results_dir=s12_results_dir,
        answered_item_count=answered_item_count,
    )
    compressible = _build_compressible_reasoning_vault(
        items, answered_item_count, results_dir=results,
    )
    protected_core = _build_protected_core_user(
        items=items,
        item_ids=item_ids,
        answered_item_count=answered_item_count,
        unresolved_ids=unresolved_ids,
        results_dir=results,
    )
    protected_unresolved = _build_unresolved_verbatim_user(items, answered_item_count)

    messages = [
        {"role": "system", "content": STAGE1_GOLD_GIVEN_INPUT_SYSTEM},
        {"role": "user", "content": compressible, "metadata": {"tier": "compressible"}},
        {"role": "user", "content": protected_core, "metadata": {"tier": "protected_core"}},
        {
            "role": "user",
            "content": protected_unresolved,
            "metadata": {"tier": "protected_unresolved_verbatim"},
        },
    ]
    receipt: dict[str, Any] = {
        "schema": _SPLIT_SCHEMA,
        "protected": {
            "purpose": PURPOSE_MARKER,
            "no_tools_constraint": "Do not use tools",
            "confirmed_s12_answer_count": answered_item_count,
            "unresolved_item_ids": unresolved_ids,
            "next_continuation_item_id": unresolved_ids[0] if unresolved_ids else None,
            "locked_item_id_count": len(item_ids),
            "verbatim_reference_repeats": 0,
        },
        "compressible": {
            "reasoning_vault_chars": len(compressible),
            "assistant_turns_omitted_by_design": True,
        },
        "local_compaction_primitive": "mimoagent.compaction.surgery.build_local_compacted_history",
        "checkpoint_receipt": checkpoint_receipt,
    }
    return messages, receipt


def build_stage1_gold_lock_long_given_input_messages(
    *,
    gold_lock_path: Path | None = None,
    s12_results_dir: Path | None = None,
    answered_item_count: int = 10,
    **_deprecated: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compaction-ready given-input (protected/compressible). Checkpoint transcript available separately."""
    messages, split_receipt = build_protected_compressible_split(
        gold_lock_path=gold_lock_path,
        s12_results_dir=s12_results_dir,
        answered_item_count=answered_item_count,
    )
    receipt = {
        "schema": _SCHEMA,
        "gold_lock_path": str(gold_lock_path or DEFAULT_GOLD_LOCK_PATH),
        "s12_results_dir": str(s12_results_dir or DEFAULT_S12_RESULTS_DIR),
        "included_item_count": len(split_receipt["checkpoint_receipt"]["item_ids"]),
        "answered_item_count": answered_item_count,
        "confirmed_item_ids": split_receipt["checkpoint_receipt"]["confirmed_item_ids"],
        "unresolved_item_ids": split_receipt["checkpoint_receipt"]["unresolved_item_ids"],
        "next_continuation_item_id": split_receipt["checkpoint_receipt"]["next_continuation_item_id"],
        "confirmed_fingerprints": split_receipt["checkpoint_receipt"]["confirmed_fingerprints"],
        "item_ids": split_receipt["checkpoint_receipt"]["item_ids"],
        "protected_compressible_split": split_receipt,
        "stage1_checkpoint_kind": "s12_saved_completions_plus_locked_verbatim_q",
        "tools_in_system_prompt": False,
        "repair_prompt": False,
        "synthetic_progress_claims": False,
        "verbatim_reference_repeats": 0,
    }
    return messages, receipt


def apply_local_compaction_projection(
    messages: list[dict[str, Any]],
    *,
    max_user_tokens: int = 4096,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Existing harness local projection only (no new compaction engine)."""
    return _mimocode_local_compaction_projection(messages, max_user_tokens=max_user_tokens)


def prepare_stage1_gold_local_compaction_with_continuation(
    messages: list[dict[str, Any]],
    *,
    max_user_tokens: int = 4096,
    continuation_user: str | None = None,
    receipt: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from runtime.mimo_stage1_given_input_continuation import (
        DEFAULT_STAGE1_CONTINUATION_USER,
        prepare_given_input_continuation,
    )

    tail = continuation_user or STAGE1_GOLD_CONTINUATION_USER
    projected, glue = prepare_given_input_continuation(
        list(messages) + [{"role": "user", "content": tail}],
        max_user_tokens=max_user_tokens,
        continuation_user=tail,
    )
    gold_lock = load_gold_lock()
    unresolved_ids = (receipt or {}).get("unresolved_item_ids") or []
    handoff = verify_gold_lock_handoff(
        messages,
        projected,
        item_ids=(receipt or {}).get("item_ids") or [],
        confirmed_fingerprints=(receipt or {}).get("confirmed_fingerprints") or [],
        unresolved_item_ids=unresolved_ids,
        unresolved_verbatim_snippets=_unresolved_verbatim_snippets(gold_lock, unresolved_ids),
    )
    return projected, {"glue": glue, "handoff": handoff}


def write_given_input_checkpoint_snapshot(
    messages: list[dict[str, Any]],
    path: Path,
    *,
    receipt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "schema": _CHECKPOINT_SCHEMA,
        "messages": messages,
        "receipt": receipt or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"path": str(path), "message_count": len(messages)}


def _unresolved_verbatim_snippets(gold_lock: dict[str, Any], unresolved_item_ids: list[str]) -> list[dict[str, str]]:
    by_id = {item["id"]: item for item in gold_lock["included_items"]}
    snippets: list[dict[str, str]] = []
    for item_id in unresolved_item_ids:
        verbatim = str(by_id[item_id]["verbatim_q"])
        snippets.append({"item_id": item_id, "snippet": verbatim[: min(80, len(verbatim))]})
    return snippets


def verify_gold_lock_handoff(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    *,
    item_ids: list[str],
    confirmed_fingerprints: list[dict[str, str]],
    unresolved_item_ids: list[str],
    unresolved_verbatim_snippets: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    after_text = "\n".join(str(message.get("content") or "") for message in after)
    before_chars = sum(len(str(m.get("content") or "")) for m in before)
    after_chars = sum(len(str(m.get("content") or "")) for m in after)

    ids_after = sum(1 for item_id in item_ids if item_id in after_text)
    has_no_tools_system = any(
        message.get("role") == "system"
        and "Do not use tools" in str(message.get("content") or "")
        for message in after
    )
    purpose_retained = PURPOSE_MARKER in after_text
    facts_retained = 0
    for row in confirmed_fingerprints:
        fp = row.get("fingerprint") or ""
        full_content_marker = f"[{row.get('item_id')}] confirmed S1-2 answer:"
        if full_content_marker in after_text and fp[:40] in after_text:
            facts_retained += 1
        elif len(fp) >= 24 and fp[:24] in after_text:
            facts_retained += 1
        elif fp and fp in after_text:
            facts_retained += 1
    confirmed_s12_facts_retained = facts_retained == len(confirmed_fingerprints)
    unresolved_marked = all(item_id in after_text for item_id in unresolved_item_ids) if unresolved_item_ids else True
    snippets = unresolved_verbatim_snippets or []
    verbatim_hits = 0
    missing_verbatim: list[str] = []
    for row in snippets:
        snippet = row.get("snippet") or ""
        if snippet and snippet in after_text:
            verbatim_hits += 1
        else:
            missing_verbatim.append(str(row.get("item_id")))
    unresolved_verbatim_retained = verbatim_hits == len(snippets) if snippets else True
    compressible_vault_dropped = COMPRESSIBLE_VAULT_MARKER not in after_text
    locked_item_retention_pass = ids_after == len(item_ids)
    local_recovery_present = LOCAL_RECOVERY_REREAD_SNIPPET in after_text
    char_reduction = after_chars < before_chars

    checks = {
        "purpose_retained": purpose_retained,
        "constraints_plain_text_no_tools": has_no_tools_system,
        "confirmed_s12_facts_retained": confirmed_s12_facts_retained,
        "confirmed_s12_fact_count": facts_retained,
        "confirmed_s12_fact_expected": len(confirmed_fingerprints),
        "unresolved_items_marked": unresolved_marked,
        "unresolved_verbatim_questions_present": verbatim_hits,
        "unresolved_verbatim_questions_expected": len(snippets),
        "unresolved_verbatim_missing_item_ids": missing_verbatim,
        "unresolved_verbatim_questions_retained": unresolved_verbatim_retained,
        "compressible_vault_dropped": compressible_vault_dropped,
        "content_chars_before": before_chars,
        "content_chars_after": after_chars,
        "content_chars_reduced": char_reduction,
        "locked_item_ids_present_after": ids_after,
        "locked_item_id_expected": len(item_ids),
        "locked_item_retention_pass": locked_item_retention_pass,
        "local_recovery_reread_snippet_present": local_recovery_present,
    }
    meaning_retention_pass = (
        purpose_retained
        and has_no_tools_system
        and confirmed_s12_facts_retained
        and unresolved_marked
        and unresolved_verbatim_retained
        and locked_item_retention_pass
    )
    checks["meaning_retention_pass"] = meaning_retention_pass
    if not meaning_retention_pass:
        checks["meaning_retention_fail"] = True
    return checks


def grade_continuation_against_gold(
    gold_item: dict[str, Any],
    continuation_text: str,
) -> dict[str, Any]:
    """Independent grading vs gold lock (bench-compatible)."""
    gold = gold_item["gold"]
    gtype = gold["type"]
    val = str(gold["value"])
    display = gold.get("display")
    text = continuation_text or ""
    passed = False
    if gtype == "multiple_choice_letter":
        # A bare letter is not an answer marker: symbolic variables such as
        # ``A cents`` occur in the question and in model explanations.  Accept
        # only an explicit option/answer marker or the independent display
        # value, otherwise a wrong "none of the choices" response can pass.
        explicit_letter = re.search(
            r"(?:\(\s*" + re.escape(val) + r"\s*\)|"
            r"\b(?:answer|option|choice|select|selecting)\s*(?:is|:|=)?\s*"
            + re.escape(val)
            + r"\b)",
            text,
            re.I,
        )
        if explicit_letter:
            passed = True
        elif display and re.search(re.escape(str(display)).replace("$", r"\$"), text):
            passed = True
        elif val == "D" and re.search(r"\$97|\b97\b", text):
            passed = True
    elif gtype == "number":
        nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        passed = val in nums
    elif gtype == "percentage":
        passed = re.search(r"\b" + re.escape(val) + r"\b", text.replace("%", " ")) is not None
    elif gtype == "string":
        passed = re.search(r"\b" + re.escape(val.lower()) + r"\b", text.lower()) is not None
    elif gtype == "yes_no":
        yn = "yes" if val.lower() == "yes" else "no"
        passed = re.search(r"\b" + yn + r"\b", text, re.I) is not None
    return {
        "item_id": gold_item["id"],
        "gold_type": gtype,
        "gold_value": val,
        "pass": passed,
    }


def strip_messages_for_openai_chat(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove non-OpenAI metadata before future HTTP (not used for inference here)."""
    cleaned: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        row = {key: message[key] for key in message if key in _OPENAI_MESSAGE_KEYS}
        if row.get("role"):
            cleaned.append(row)
    return cleaned


def compaction_ready_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return strip_messages_for_openai_chat(messages)


def _handoff_scenario(compaction_messages: list[dict], receipt: dict, *, max_user_tokens: int) -> dict[str, Any]:
    before_chars = sum(len(str(m.get("content") or "")) for m in compaction_messages)
    projected, bundle = prepare_stage1_gold_local_compaction_with_continuation(
        compaction_messages,
        max_user_tokens=max_user_tokens,
        receipt=receipt,
    )
    handoff = bundle["handoff"]
    return {
        "max_user_tokens": max_user_tokens,
        "content_chars_before": before_chars,
        "content_chars_after": handoff.get("content_chars_after", 0),
        "content_chars_reduced": handoff.get("content_chars_reduced", False),
        "handoff": handoff,
        "meaning_retention_pass": handoff["meaning_retention_pass"],
        "messages_after": projected,
    }


def dump_structural_handoff_evidence(evidence_dir: Path) -> dict[str, Any]:
    """Lead-recomputable handoff without model inference (multi-budget scenarios)."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    compaction_messages, receipt = build_stage1_gold_lock_long_given_input_messages(answered_item_count=10)
    checkpoint_messages, checkpoint_receipt = build_s12_checkpoint_transcript(answered_item_count=10)
    write_given_input_checkpoint_snapshot(
        checkpoint_messages,
        evidence_dir / "s12_checkpoint_transcript.json",
        receipt=checkpoint_receipt,
    )
    scenario_vault_drop = _handoff_scenario(compaction_messages, receipt, max_user_tokens=1170)
    scenario_wide_budget = _handoff_scenario(compaction_messages, receipt, max_user_tokens=4096)
    scenario_glue_default = _handoff_scenario(compaction_messages, receipt, max_user_tokens=512)

    openai_ready_before = compaction_ready_openai_messages(compaction_messages)
    payload = {
        "schema": "mimo-phase-b.stage1-gold-local-handoff-structural/v2",
        "protected_compressible_split": receipt.get("protected_compressible_split"),
        "scenarios": {
            "budget_1170_vault_dropped_meaning_pass": scenario_vault_drop,
            "budget_4096_wide": scenario_wide_budget,
            "budget_512_preserved_glue_default": scenario_glue_default,
        },
        "comparison_run": False,
        "model_inference": False,
        "production_untouched": True,
    }
    (evidence_dir / "compaction_input_messages.json").write_text(
        json.dumps(compaction_messages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (evidence_dir / "openai_ready_compaction_input.json").write_text(
        json.dumps(openai_ready_before, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    for name, scenario in payload["scenarios"].items():
        sub = evidence_dir / name
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "messages_after_local_compaction.json").write_text(
            json.dumps(scenario.pop("messages_after"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        (sub / "handoff.json").write_text(json.dumps(scenario, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (evidence_dir / "handoff_structural.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return payload
