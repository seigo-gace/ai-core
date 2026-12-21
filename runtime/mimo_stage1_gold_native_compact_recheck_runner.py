#!/usr/bin/env python3
"""Bounded native-only live recheck of fixed gold-lock native compact connection."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.mimo_stage1_gold_lock_given_input import (  # noqa: E402
    COMPRESSIBLE_VAULT_MARKER,
    PURPOSE_MARKER,
    STAGE1_GOLD_COMPARISON_CONTINUATION_USER,
    UNRESOLVED_VERBATIM_HEADER,
    _unresolved_verbatim_snippets,
    build_native_generative_compact_input_messages,
    build_s12_checkpoint_transcript,
    compaction_ready_openai_messages,
    grade_continuation_against_gold,
    load_gold_lock,
    prepare_stage1_gold_native_compact_with_continuation,
    verify_native_compact_structural_handoff,
    write_given_input_checkpoint_snapshot,
)
from runtime.mimo_stage1_given_input_continuation import (  # noqa: E402
    chat_completions_input_tokens_body,
    classify_stage1_continuation_usability,
)

GLUE_SHA256_EXPECTED = "fffa347df217bc99fc91a2999c66467e4fc006a3a4415dc7f7b3248e588a5efc"
CONTINUATION_MAX_TOKENS = int(os.environ.get("CONTINUATION_MAX_TOKENS", "1024"))
CONTINUATION_TEMPERATURE = float(os.environ.get("CONTINUATION_TEMPERATURE", "0.4"))
CONTINUATION_SEED = int(os.environ.get("CONTINUATION_SEED", "1"))
NATIVE_COMPACT_MAX_TOKENS = int(os.environ.get("NATIVE_COMPACT_MAX_TOKENS", "2048"))
ANSWERED_ITEM_COUNT = int(os.environ.get("ANSWERED_ITEM_COUNT", "10"))
CONTEXT_WINDOW = int(os.environ.get("MIMO_CONTEXT_WINDOW", "16384"))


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


def _write(path: Path, name: str, content) -> None:
    target = path / name
    if isinstance(content, (dict, list)):
        target.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        target.write_text(str(content), encoding="utf-8")


def _post_json(url: str, body: dict, timeout: float = 7200) -> tuple[int, dict, float]:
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


def _chat_body(model: str, messages: list[dict]) -> dict:
    return chat_completions_input_tokens_body(
        model=model,
        messages=messages,
        max_tokens=CONTINUATION_MAX_TOKENS,
        temperature=CONTINUATION_TEMPERATURE,
        seed=CONTINUATION_SEED,
        enable_thinking=True,
    )


def _glue_sha256() -> str:
    glue_path = ROOT / "runtime" / "mimo_stage1_given_input_continuation.py"
    return hashlib.sha256(glue_path.read_bytes()).hexdigest()


def _preflight_native_input(messages: list[dict], *, unresolved_expected: int) -> dict[str, Any]:
    users = [m for m in messages if m.get("role") == "user"]
    first_user = str(users[0].get("content") or "") if users else ""
    second_user = str(users[1].get("content") or "") if len(users) > 1 else ""
    metadata_present = any(
        key not in {"role", "content", "name", "tool_call_id", "tool_calls", "reasoning_content"}
        for m in messages
        for key in m
    ) or any("metadata" in m for m in messages)
    first_is_vault = first_user.startswith(COMPRESSIBLE_VAULT_MARKER) or (
        COMPRESSIBLE_VAULT_MARKER in first_user[:200] and PURPOSE_MARKER not in first_user[:400]
    )
    confirmed_markers = first_user.count("confirmed S1-2 answer fingerprint:")
    verbatim_blocks = 0
    if UNRESOLVED_VERBATIM_HEADER in first_user:
        tail = first_user.split(UNRESOLVED_VERBATIM_HEADER, 1)[1]
        verbatim_blocks = tail.count("\n[arxiv")
    checks = {
        "roles": [m.get("role") for m in messages],
        "metadata_present": metadata_present,
        "first_user_is_vault": first_is_vault,
        "first_user_has_purpose": PURPOSE_MARKER in first_user,
        "first_user_confirmed_s12_markers": confirmed_markers,
        "first_user_unresolved_verbatim_blocks": verbatim_blocks,
        "first_user_unresolved_verbatim_expected": unresolved_expected,
        "second_user_is_compressible_vault": COMPRESSIBLE_VAULT_MARKER in second_user,
        "preflight_pass": (
            not metadata_present
            and not first_is_vault
            and PURPOSE_MARKER in first_user
            and confirmed_markers == ANSWERED_ITEM_COUNT
            and verbatim_blocks == unresolved_expected
            and COMPRESSIBLE_VAULT_MARKER in second_user
        ),
    }
    if not checks["preflight_pass"]:
        checks["preflight_fail"] = True
        checks["abort_live_inference"] = True
    return checks


def _grade_all_unresolved(gold_lock: dict, unresolved_ids: list[str], text: str) -> list[dict]:
    by_id = {item["id"]: item for item in gold_lock["included_items"]}
    return [grade_continuation_against_gold(by_id[iid], text) for iid in unresolved_ids]


def main() -> int:
    evidence_dir = Path(os.environ["EVIDENCE_DIR"])
    base_url = os.environ.get("BASE_URL", "http://127.0.0.1:18433/v1").rstrip("/")
    model = os.environ.get("MODEL", "bench")
    evidence_dir.mkdir(parents=True, exist_ok=True)

    glue_sha = _glue_sha256()
    _write(evidence_dir, "glue_sha256_verification.json", {
        "expected": GLUE_SHA256_EXPECTED,
        "actual": glue_sha,
        "match": glue_sha == GLUE_SHA256_EXPECTED,
    })
    if glue_sha != GLUE_SHA256_EXPECTED:
        _write(evidence_dir, "abort_reason.json", {"reason": "glue_sha_mismatch"})
        return 3

    tail = STAGE1_GOLD_COMPARISON_CONTINUATION_USER
    native_messages, shape_receipt = build_native_generative_compact_input_messages(
        answered_item_count=ANSWERED_ITEM_COUNT,
    )
    _, checkpoint_receipt = build_s12_checkpoint_transcript(answered_item_count=ANSWERED_ITEM_COUNT)
    gold_lock = load_gold_lock()
    unresolved_ids = shape_receipt["unresolved_item_ids"]
    verbatim_snippets = _unresolved_verbatim_snippets(gold_lock, unresolved_ids)

    _write(evidence_dir, "messages_before_glue.json", native_messages)
    _write(evidence_dir, "native_input_shape_receipt.json", shape_receipt)

    preflight = _preflight_native_input(
        native_messages,
        unresolved_expected=len(unresolved_ids),
    )
    _write(evidence_dir, "preflight_native_input.json", preflight)

    structural_before = verify_native_compact_structural_handoff(
        native_messages,
        item_ids=shape_receipt["item_ids"],
        confirmed_fingerprints=checkpoint_receipt["confirmed_fingerprints"],
        unresolved_item_ids=unresolved_ids,
        unresolved_verbatim_snippets=verbatim_snippets,
    )
    structural_before["live_inference"] = False
    structural_before["phase"] = "pre_native_compact_messages_only"
    _write(evidence_dir, "structural_handoff_preflight.json", structural_before)

    write_given_input_checkpoint_snapshot(
        native_messages,
        evidence_dir / "given_input_checkpoint_snapshot.json",
        receipt=checkpoint_receipt,
    )

    _write(evidence_dir, "run_conditions.json", {
        "schema": "ai-core.stage1-gold-native-compact-recheck/v1",
        "image": "ghcr.io/ggml-org/llama.cpp:server-b13409",
        "image_digest": "sha256:bb30a85b3f1963cb1b731c0dc989a6762a5e9cfbb19005796aa0ee9cd8e01ba1",
        "model": "MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf",
        "host_bind": "127.0.0.1:18433",
        "cpuset": "0-7",
        "threads": 6,
        "ctx": CONTEXT_WINDOW,
        "kv": "q8_0",
        "fa": "on",
        "ub": 512,
        "continuation_max_tokens": CONTINUATION_MAX_TOKENS,
        "temperature": CONTINUATION_TEMPERATURE,
        "seed": CONTINUATION_SEED,
        "enable_thinking": True,
        "native_compact_max_tokens": NATIVE_COMPACT_MAX_TOKENS,
        "answered_item_count": ANSWERED_ITEM_COUNT,
        "unresolved_item_count": len(unresolved_ids),
        "glue_sha256": glue_sha,
        "repair_prompt_remeasured": False,
        "stage1_complete": False,
        "production_untouched": True,
    })

    if not preflight.get("preflight_pass"):
        _write(evidence_dir, "abort_reason.json", {
            "reason": "preflight_native_input_failed",
            "preflight": preflight,
        })
        return 4

    resources_before = _read_resources()
    _write(evidence_dir, "resources_before.json", resources_before)
    wall: dict[str, float] = {}
    run_started = time.monotonic()

    native_captures: list[dict] = []
    t_glue = time.monotonic()
    projected, glue_receipt = prepare_stage1_gold_native_compact_with_continuation(
        base_url=base_url,
        model_name=model,
        continuation_user=tail,
        http_captures=native_captures,
        max_tokens=NATIVE_COMPACT_MAX_TOKENS,
        answered_item_count=ANSWERED_ITEM_COUNT,
    )
    wall["native_glue_seconds"] = round(time.monotonic() - t_glue, 3)

    for cap in native_captures:
        if cap.get("direction") == "response" and cap.get("phase") == "native_compact_summary":
            wall["native_summary_inference_seconds"] = cap.get("wall_seconds") or wall.get(
                "native_summary_inference_seconds", 0.0,
            )

    _write(evidence_dir, "messages_after_glue.json", projected)
    _write(evidence_dir, "glue_receipt.json", glue_receipt)
    _write(evidence_dir, "native_compact_http_captures.json", native_captures)

    structural_handoff = glue_receipt.get("native_structural_handoff") or {}
    structural_handoff["live_inference"] = True
    structural_handoff["phase"] = "post_native_compact"
    _write(evidence_dir, "structural_handoff.json", structural_handoff)

    compacted_only = projected
    if projected and projected[-1].get("role") == "user" and projected[-1].get("content") == tail:
        compacted_only = projected[:-1]

    body_before = _chat_body(model, native_messages)
    st_b, resp_b, el_b = _post_json(f"{base_url}/chat/completions/input_tokens", body_before)
    _write(evidence_dir, "input_tokens_before_request.json", body_before)
    _write(evidence_dir, "input_tokens_before_response.json", resp_b)
    _write(evidence_dir, "input_tokens_before_http_status.txt", st_b)

    body_after = _chat_body(model, projected)
    st_a, resp_a, el_a = _post_json(f"{base_url}/chat/completions/input_tokens", body_after)
    _write(evidence_dir, "input_tokens_after_request.json", body_after)
    _write(evidence_dir, "input_tokens_after_response.json", resp_a)
    _write(evidence_dir, "input_tokens_after_http_status.txt", st_a)

    cont_body = _chat_body(model, projected)
    st_c, completion, el_c = _post_json(f"{base_url}/chat/completions", cont_body)
    _write(evidence_dir, "continuation_request.json", cont_body)
    _write(evidence_dir, "continuation_response.json", completion)
    _write(evidence_dir, "continuation_http_status.txt", st_c)

    resources_after = _read_resources()
    _write(evidence_dir, "resources_after.json", resources_after)

    choice = (completion.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    judged = classify_stage1_continuation_usability(content)
    usage = completion.get("usage") or {}
    grades = _grade_all_unresolved(gold_lock, unresolved_ids, content)
    gold_pass_count = sum(1 for row in grades if row.get("pass"))
    _write(evidence_dir, "gold_grades_unresolved_six.json", grades)

    summary_usage: dict[str, Any] = {}
    finish_reason_summary = None
    for cap in native_captures:
        if cap.get("direction") == "response" and cap.get("phase") == "native_compact_summary":
            summary_usage = cap.get("body") or {}
            if cap.get("wall_seconds") is not None:
                wall["native_summary_inference_seconds"] = round(float(cap["wall_seconds"]), 3)

    wall["input_tokens_preflight_before_s"] = round(el_b, 3)
    wall["input_tokens_preflight_after_s"] = round(el_a, 3)
    wall["continuation_s"] = round(el_c, 3)
    wall["recheck_total_s"] = round(time.monotonic() - run_started, 3)
    _write(evidence_dir, "wall_times.json", wall)

    native_structural_pass = bool(structural_handoff.get("native_structural_handoff_pass"))
    native_compact_applied = bool(
        (glue_receipt.get("native_compaction") or {}).get("native_compact_applied")
    )

    recheck_summary = {
        "schema": "ai-core.stage1-gold-native-compact-recheck-summary/v1",
        "evidence_dir": str(evidence_dir),
        "glue_sha256": glue_sha,
        "preflight_pass": preflight["preflight_pass"],
        "native_compact_applied": native_compact_applied,
        "structural_handoff": {
            "native_structural_handoff_pass": native_structural_pass,
            "meaning_retention_pass": structural_handoff.get("meaning_retention_pass"),
            "unresolved_verbatim_in_compacted_history": structural_handoff.get(
                "unresolved_verbatim_in_compacted_history",
            ),
        },
        "native_summary": {
            "input_tokens": summary_usage.get("input_tokens"),
            "output_tokens": summary_usage.get("output_tokens"),
            "content_nonempty": bool((summary_usage.get("content") or "").strip()),
        },
        "continuation": {
            "http_status": st_c,
            "finish_reason": choice.get("finish_reason"),
            "content_empty": not bool(content.strip()),
            "content_nonempty": judged["content_nonempty"],
            "tool_call_only": judged.get("tool_call_only", False),
            "usable_stage1_given_input_continuation": judged["usable_stage1_given_input_continuation"],
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
        },
        "gold_pass_count": gold_pass_count,
        "gold_expected": len(unresolved_ids),
        "gold_grades": grades,
        "input_tokens_before": resp_b.get("input_tokens", resp_b.get("tokens")),
        "input_tokens_after": resp_a.get("input_tokens", resp_a.get("tokens")),
        "wall_times": wall,
        "stage1_complete": False,
        "production_untouched": True,
    }
    _write(evidence_dir, "recheck_summary.json", recheck_summary)

    if not native_structural_pass:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
