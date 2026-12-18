#!/usr/bin/env python3
"""Bounded disposable native _do_compact + one continuation turn (Stage 1 evidence)."""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.mimo_stage1_given_input_continuation import (  # noqa: E402
    chat_completions_input_tokens_body,
    classify_stage1_continuation_usability,
    native_generative_compact_availability,
    prepare_given_input_native_compact_continuation,
)

MESSAGES_BEFORE = Path(__file__).resolve().parents[1] / (
    "evidence/stage1_given_input_continuation_effect_20261219T011800Z/messages_before_compaction.json"
)


def _post_json(url: str, body: dict) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        payload = error.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            parsed = {"raw": payload}
        return error.code, parsed


def _write(path: Path, name: str, content: str | dict | list) -> None:
    target = path / name
    if isinstance(content, (dict, list)):
        target.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        target.write_text(content, encoding="utf-8")


def main() -> int:
    evidence_dir = Path(os.environ["EVIDENCE_DIR"])
    base_url = os.environ.get("BASE_URL", "http://127.0.0.1:18431/v1").rstrip("/")
    model = os.environ.get("MODEL", "bench")
    max_continuation_tokens = int(os.environ.get("CONTINUATION_MAX_TOKENS", "768"))
    evidence_dir.mkdir(parents=True, exist_ok=True)

    availability = native_generative_compact_availability()
    _write(evidence_dir, "native_compact_availability.json", availability)
    if availability.get("blocked"):
        _write(evidence_dir, "effect_record.json", {
            "schema": "mimo-phase-b.stage1-native-compact-given-input-effect/v1",
            "blocked_code": availability.get("blocked_code") or "BLOCKED_NATIVE_COMPACT_NEEDS_TOOL_LOOP",
            "stage1_complete": False,
            "production_untouched": True,
        })
        return 2

    messages = json.loads(MESSAGES_BEFORE.read_text(encoding="utf-8"))
    _write(evidence_dir, "messages_before_native_compact.json", messages)

    http_captures: list[dict] = []
    projected, glue_receipt = prepare_given_input_native_compact_continuation(
        messages,
        base_url=base_url,
        model_name=model,
        http_captures=http_captures,
    )
    _write(evidence_dir, "glue_receipt.json", glue_receipt)
    _write(evidence_dir, "native_compact_http_captures.json", http_captures)
    compacted_only = projected[:-1] if projected and projected[-1].get("role") == "user" else projected
    _write(evidence_dir, "messages_after_native_compact.json", list(compacted_only))
    _write(evidence_dir, "messages_after_with_continuation.json", projected)

    for label, payload_messages in (
        ("before", messages),
        ("after", projected),
    ):
        body = chat_completions_input_tokens_body(model=model, messages=payload_messages, max_tokens=max_continuation_tokens)
        status, response = _post_json(f"{base_url}/chat/completions/input_tokens", body)
        _write(evidence_dir, f"input_tokens_{label}_request.json", body)
        _write(evidence_dir, f"input_tokens_{label}_response.json", response)
        _write(evidence_dir, f"input_tokens_{label}_http_status.txt", str(status))

    continuation_body = chat_completions_input_tokens_body(
        model=model, messages=projected, max_tokens=max_continuation_tokens,
    )
    status, completion = _post_json(f"{base_url}/chat/completions", continuation_body)
    _write(evidence_dir, "continuation_completion_request.json", continuation_body)
    _write(evidence_dir, "continuation_completion_response.json", completion)
    _write(evidence_dir, "continuation_completion_http_status.txt", str(status))

    choice = (completion.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    judged = classify_stage1_continuation_usability(content)
    usage = completion.get("usage") or {}
    tokens_before = json.loads((evidence_dir / "input_tokens_before_response.json").read_text()) if (evidence_dir / "input_tokens_before_response.json").is_file() else {}
    tokens_after = json.loads((evidence_dir / "input_tokens_after_response.json").read_text()) if (evidence_dir / "input_tokens_after_response.json").is_file() else {}

    effect = {
        "schema": "mimo-phase-b.stage1-native-compact-given-input-effect/v1",
        "stage1_path": glue_receipt.get("stage1_path"),
        "native_compact_applied": glue_receipt.get("native_compaction", {}).get("native_compact_applied"),
        "input_tokens_before": tokens_before.get("tokens"),
        "input_tokens_after": tokens_after.get("tokens"),
        "glue_receipt": {
            "continuation_tail_count": glue_receipt.get("continuation_tail_count"),
            "message_count_after": glue_receipt.get("message_count_after"),
        },
        "continuation": {
            "http_status": status,
            "finish_reason": choice.get("finish_reason"),
            "content": content,
            "judgment": judged,
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
        },
        "usable_stage1_given_input_continuation": judged["usable_stage1_given_input_continuation"],
        "stage1_complete": False,
        "production_untouched": True,
    }
    if judged["tool_call_only"]:
        effect["continuation"]["content_class"] = "tool_call_only"
    elif judged["usable_stage1_given_input_continuation"]:
        effect["continuation"]["content_class"] = "prose_continuation"
    else:
        effect["continuation"]["content_class"] = "empty_or_non_continuation"
    _write(evidence_dir, "effect_record.json", effect)
    return 0 if glue_receipt.get("native_compaction", {}).get("native_compact_applied") else 1


if __name__ == "__main__":
    raise SystemExit(main())