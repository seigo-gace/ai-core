#!/usr/bin/env python3
"""Authorized bounded S1-2 gold-lock compaction comparison (repair prompt excluded)."""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.mimo_stage1_gold_lock_given_input import (  # noqa: E402
    STAGE1_GOLD_COMPARISON_CONTINUATION_USER,
    _unresolved_verbatim_snippets,
    build_stage1_gold_lock_long_given_input_messages,
    compaction_ready_openai_messages,
    grade_continuation_against_gold,
    load_gold_lock,
    verify_gold_lock_handoff,
    write_given_input_checkpoint_snapshot,
)
from runtime.mimo_stage1_given_input_continuation import (  # noqa: E402
    chat_completions_input_tokens_body,
    classify_stage1_continuation_usability,
    prepare_given_input_continuation,
)

CONTINUATION_MAX_TOKENS = int(os.environ.get("CONTINUATION_MAX_TOKENS", "1024"))
CONTINUATION_TEMPERATURE = float(os.environ.get("CONTINUATION_TEMPERATURE", "0.4"))
CONTINUATION_SEED = int(os.environ.get("CONTINUATION_SEED", "1"))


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


def _write(path: Path, name: str, content) -> None:
    target = path / name
    if isinstance(content, (dict, list)):
        target.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        target.write_text(str(content), encoding="utf-8")


def _input_token_count(payload: dict[str, Any]) -> Any:
    """Read either backend input-token response shape without eager fallback evaluation."""
    if "input_tokens" in payload:
        return payload["input_tokens"]
    return payload.get("tokens")


def _chat_body(model: str, messages: list[dict]) -> dict:
    wire = compaction_ready_openai_messages(messages)
    return chat_completions_input_tokens_body(
        model=model,
        messages=wire,
        max_tokens=CONTINUATION_MAX_TOKENS,
        temperature=CONTINUATION_TEMPERATURE,
        seed=CONTINUATION_SEED,
        enable_thinking=True,
    )


def _grade_all_unresolved(gold_lock: dict, unresolved_ids: list[str], text: str) -> list[dict]:
    by_id = {item["id"]: item for item in gold_lock["included_items"]}
    return [grade_continuation_against_gold(by_id[iid], text) for iid in unresolved_ids]


def _run_arm(
    arm_dir: Path,
    *,
    base_url: str,
    model: str,
    messages: list[dict],
    build_projected: Callable[[list[dict]], tuple[list[dict], dict]],
    http_captures_out: list | None = None,
    arm_label: str | None = None,
) -> dict[str, Any]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    _write(arm_dir, "messages_before.json", messages)
    resources_before = _read_resources()
    _write(arm_dir, "resources_before.json", resources_before)

    wall: dict[str, float] = {}
    t0 = time.monotonic()
    projected, glue_receipt = build_projected(messages)
    wall["glue_seconds"] = round(time.monotonic() - t0, 3)
    _write(arm_dir, "messages_after_glue.json", projected)
    _write(arm_dir, "glue_receipt.json", glue_receipt)
    if http_captures_out:
        _write(arm_dir, "native_compact_http_captures.json", http_captures_out)

    body_before = _chat_body(model, messages)
    st_b, resp_b, el_b = _post_json(f"{base_url}/chat/completions/input_tokens", body_before)
    _write(arm_dir, "input_tokens_before_request.json", body_before)
    _write(arm_dir, "input_tokens_before_response.json", resp_b)
    _write(arm_dir, "input_tokens_before_http_status.txt", st_b)

    body_after = _chat_body(model, projected)
    st_a, resp_a, el_a = _post_json(f"{base_url}/chat/completions/input_tokens", body_after)
    _write(arm_dir, "input_tokens_after_request.json", body_after)
    _write(arm_dir, "input_tokens_after_response.json", resp_a)
    _write(arm_dir, "input_tokens_after_http_status.txt", st_a)

    cont_body = _chat_body(model, projected)
    st_c, completion, el_c = _post_json(f"{base_url}/chat/completions", cont_body)
    _write(arm_dir, "continuation_request.json", cont_body)
    _write(arm_dir, "continuation_response.json", completion)
    _write(arm_dir, "continuation_http_status.txt", st_c)

    resources_after = _read_resources()
    _write(arm_dir, "resources_after.json", resources_after)

    choice = (completion.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    judged = classify_stage1_continuation_usability(content)
    usage = completion.get("usage") or {}
    wall["input_tokens_preflight_before_s"] = round(el_b, 3)
    wall["input_tokens_preflight_after_s"] = round(el_a, 3)
    wall["continuation_s"] = round(el_c, 3)
    wall["arm_total_s"] = round(time.monotonic() - t0 + el_b + el_a + el_c - wall["glue_seconds"], 3)

    summary_usage: dict[str, Any] = {}
    summary_wall_s = 0.0
    if http_captures_out:
        for cap in http_captures_out:
            if cap.get("direction") == "response":
                summary_usage = cap.get("body") or {}

    return {
        "arm_label": arm_label,
        "input_tokens_before": _input_token_count(resp_b),
        "input_tokens_after": _input_token_count(resp_a),
        "input_tokens_delta": (
            None
            if _input_token_count(resp_a) is None
            or _input_token_count(resp_b) is None
            else int(_input_token_count(resp_a)) - int(_input_token_count(resp_b))
        ),
        "glue_receipt": glue_receipt,
        "continuation": {
            "http_status": st_c,
            "finish_reason": choice.get("finish_reason"),
            "content": content,
            "judgment": judged,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        },
        "usable_stage1_given_input_continuation": judged["usable_stage1_given_input_continuation"],
        "tool_call_only": judged.get("tool_call_only", False),
        "wall_seconds": wall,
        "native_summary_inference": {
            "prompt_tokens": summary_usage.get("input_tokens"),
            "completion_tokens": summary_usage.get("output_tokens"),
            "wall_seconds": summary_wall_s,
        },
        "resources_before": resources_before,
        "resources_after": resources_after,
    }


def main() -> int:
    evidence_dir = Path(os.environ["EVIDENCE_DIR"])
    base_url = os.environ.get("BASE_URL", "http://127.0.0.1:18433/v1").rstrip("/")
    model = os.environ.get("MODEL", "bench")
    evidence_dir.mkdir(parents=True, exist_ok=True)

    tail = STAGE1_GOLD_COMPARISON_CONTINUATION_USER
    messages, build_receipt = build_stage1_gold_lock_long_given_input_messages(answered_item_count=10)
    gold_lock = load_gold_lock()
    item_ids = [item["id"] for item in gold_lock["included_items"]]
    unresolved_ids = build_receipt["unresolved_item_ids"]
    verbatim_snippets = _unresolved_verbatim_snippets(gold_lock, unresolved_ids)

    write_given_input_checkpoint_snapshot(
        messages,
        evidence_dir / "given_input_checkpoint_snapshot.json",
        receipt=build_receipt,
    )
    _write(evidence_dir, "build_receipt.json", build_receipt)
    _write(evidence_dir, "run_conditions.json", {
        "model": "MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf",
        "continuation_max_tokens": CONTINUATION_MAX_TOKENS,
        "temperature": CONTINUATION_TEMPERATURE,
        "seed": CONTINUATION_SEED,
        "enable_thinking": True,
        "repair_prompt_remeasured": False,
    })

    def baseline(msgs: list[dict]) -> tuple[list[dict], dict]:
        projected = compaction_ready_openai_messages(list(msgs) + [{"role": "user", "content": tail}])
        return projected, {
            "stage1_path": "gold_lock_uncompressed_plus_continuation",
            "continuation_tail_count": 1,
        }

    def local_4096(msgs: list[dict]) -> tuple[list[dict], dict]:
        return prepare_given_input_continuation(
            list(msgs) + [{"role": "user", "content": tail}],
            max_user_tokens=4096,
            continuation_user=tail,
        )

    def local_1170(msgs: list[dict]) -> tuple[list[dict], dict]:
        out, glue = prepare_given_input_continuation(
            list(msgs) + [{"role": "user", "content": tail}],
            max_user_tokens=1170,
            continuation_user=tail,
        )
        glue["not_adopted_stage1_default"] = True
        glue["fitted_budget_note"] = "Corpus-specific; first meaning PASS + vault drop budget is 1162; 1170 fitted."
        return out, glue

    native_captures: list[dict] = []

    def native_arm(msgs: list[dict]) -> tuple[list[dict], dict]:
        from runtime.mimo_stage1_gold_lock_given_input import (
            prepare_stage1_gold_native_compact_with_continuation,
        )

        return prepare_stage1_gold_native_compact_with_continuation(
            base_url=base_url,
            model_name=model,
            continuation_user=tail,
            http_captures=native_captures,
            max_tokens=2048,
            answered_item_count=10,
        )

    arm_specs: list[tuple[str, Callable, str | None]] = [
        ("arm_a_uncompressed_baseline", baseline, None),
        ("arm_b_local_compact_max_user_tokens_4096", local_4096, "harness_default_user_token_budget"),
        ("arm_c_native_generative_do_compact", native_arm, None),
        ("arm_d_local_compact_max_user_tokens_1170_NOT_ADOPTED_DEFAULT", local_1170, "NOT_ADOPTED_DEFAULT"),
    ]

    arms: dict[str, Any] = {}
    run_started = time.monotonic()
    for name, builder, label in arm_specs:
        cap_list: list[dict] | None = None
        if name == "arm_c_native_generative_do_compact":
            native_captures.clear()
            cap_list = native_captures
        result = _run_arm(
            evidence_dir / name,
            base_url=base_url,
            model=model,
            messages=messages,
            build_projected=builder,
            http_captures_out=cap_list,
            arm_label=label,
        )
        after_msgs = json.loads((evidence_dir / name / "messages_after_glue.json").read_text())
        handoff = verify_gold_lock_handoff(
            messages,
            after_msgs,
            item_ids=item_ids,
            confirmed_fingerprints=build_receipt["confirmed_fingerprints"],
            unresolved_item_ids=unresolved_ids,
            unresolved_verbatim_snippets=verbatim_snippets,
        )
        _write(evidence_dir / name, "handoff_check.json", handoff)
        grades = _grade_all_unresolved(gold_lock, unresolved_ids, result["continuation"]["content"])
        result["handoff"] = handoff
        result["meaning_retention_pass"] = handoff["meaning_retention_pass"]
        result["gold_grades_unresolved_six"] = grades
        result["gold_pass_count"] = sum(1 for row in grades if row.get("pass"))
        arms[name] = result

    summary = {
        "schema": "mimo-phase-b.stage1-s12-gold-compaction-comparison/v2",
        "evidence_dir": str(evidence_dir),
        "build_receipt": build_receipt,
        "arms": arms,
        "run_wall_seconds": round(time.monotonic() - run_started, 3),
        "stage1_complete": False,
        "production_untouched": True,
        "repair_prompt_remeasured": False,
        "comparison_authorized": "Master_2026-12-19_01:30_B",
    }
    _write(evidence_dir, "comparison_summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
