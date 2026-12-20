"""Evidence-only parser for llama.cpp b13409 reasoning-budget trace lines.

This is a direct reuse of the recovered Stage 1 observer asset. It never
controls inference and never infers an applied budget from generated text.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any


PATTERNS = (
    ("reactivated", re.compile(r"re-activated on new start tag, budget=(\d+) tokens")),
    ("activated", re.compile(r"activated, budget=(\d+) tokens")),
    ("natural_end", re.compile(r"deactivated \(natural end\)")),
    ("budget_zero", re.compile(r"budget=0, forcing immediately")),
    ("budget_exhausted", re.compile(r"budget exhausted, forcing end sequence")),
    ("waiting_utf8", re.compile(r"budget exhausted, waiting for UTF-8 completion")),
    ("utf8_complete", re.compile(r"UTF-8 complete, now forcing end sequence")),
    ("forced_complete", re.compile(r"forced sequence complete, done")),
    ("manual_force", re.compile(r"forced into forcing state \(manual transition\)")),
)


def extract_reasoning_trace_events(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Extract known COM_TRC events without retaining raw logs or secrets."""
    events: list[dict[str, Any]] = []
    for line in lines:
        text = str(line)
        for event, pattern in PATTERNS:
            match = pattern.search(text)
            if match:
                item: dict[str, Any] = {"event": event}
                if match.groups():
                    item["budget"] = int(match.group(1))
                events.append(item)
                break
    return events


def build_reasoning_observation(
    lines: Iterable[str],
    *,
    request_identity: Mapping[str, Any] | None = None,
    single_request_container: bool = False,
    requested_budget_tokens: int | None = None,
) -> dict[str, Any]:
    """Build bounded supplementary evidence for one disposable request."""
    events = extract_reasoning_trace_events(lines)
    activated_budgets = [
        int(event["budget"])
        for event in events
        if event["event"] in {"activated", "reactivated"} and "budget" in event
    ]
    expected_probe_count = 1
    if request_identity is not None:
        raw_probe_count = request_identity.get("generate_call_count", request_identity.get("probe_count", 1))
        if type(raw_probe_count) is int and raw_probe_count > 0:
            expected_probe_count = raw_probe_count
    budget_match = (
        requested_budget_tokens is not None
        and len(activated_budgets) == expected_probe_count
        and all(budget == requested_budget_tokens for budget in activated_budgets)
    )
    attributed = bool(single_request_container and request_identity)
    forced_budget_events = {
        "budget_exhausted",
        "waiting_utf8",
        "utf8_complete",
        "forced_complete",
    }
    terminal_event_count = sum(
        1
        for event in events
        if event["event"] in forced_budget_events or event["event"] == "natural_end"
    )
    forced_budget_end_observed = bool(
        attributed
        and budget_match
        and terminal_event_count >= expected_probe_count
        and any(event["event"] in forced_budget_events for event in events)
    )
    natural_end_observed = bool(
        attributed
        and budget_match
        and terminal_event_count >= expected_probe_count
        and any(event["event"] == "natural_end" for event in events)
    )
    if forced_budget_end_observed:
        application_status = "budget_forced_end_observed"
    elif natural_end_observed:
        application_status = "natural_end_observed"
    elif events:
        application_status = "trace_observed_application_unverified"
    else:
        application_status = "trace_not_observed"
    return {
        "schema": "ai-core.mimo.reasoning-observation/v1",
        "events": events,
        "event_count": len(events),
        "source": "llama.cpp_b13409_COM_TRC",
        "remaining_tokens": None,
        "thinking_tokens": None,
        "requested_budget_tokens": requested_budget_tokens,
        "activated_budget_tokens": activated_budgets,
        "trace_budget_matches_request": budget_match,
        "request_identity": dict(request_identity) if request_identity else None,
        "request_attribution_verified": attributed,
        "control_effect_observed": forced_budget_end_observed or natural_end_observed,
        "terminal_effect": (
            "budget_forced_end"
            if forced_budget_end_observed
            else "natural_end"
            if natural_end_observed
            else None
        ),
        "claimed_applied": False,
        "application_status": application_status,
    }
