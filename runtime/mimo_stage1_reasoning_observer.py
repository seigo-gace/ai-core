"""Evidence-only parser for llama.cpp b13409 reasoning-budget trace lines.

This is a direct reuse of the recovered Stage 1 observer asset. It never
controls inference and never infers an applied budget from generated text.
"""
from __future__ import annotations

import re
import hashlib
import json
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


def _complete_trace_blocks(events):
    """Ordered state transitions from pinned common/reasoning-budget.cpp.

    Exhaustion/UTF-8 waiting alone is not terminal. Multiple blocks re-arm
    separate budgets; no overall generated token ceiling is inferred.
    """
    blocks = []
    active = None
    for index, item in enumerate(events):
        event = item['event']
        if event in ('activated','reactivated'):
            if active is not None or (event == 'reactivated' and not blocks):
                return None
            active = {'budget':item['budget'],'state':'counting','activation':index}
            continue
        if active is None:
            return None
        state = active['state']
        if event == 'budget_zero' and state == 'counting' and active['budget'] == 0:
            active['state'] = 'forcing'
        elif event == 'budget_exhausted' and state == 'counting' and active['budget'] > 0:
            active['state'] = 'forcing'
        elif event == 'waiting_utf8' and state == 'counting' and active['budget'] > 0:
            active['state'] = 'waiting'
        elif event == 'utf8_complete' and state == 'waiting':
            active['state'] = 'forcing'
        elif ((event == 'natural_end' and state in ('counting','waiting'))
                or (event == 'forced_complete' and state == 'forcing')):
            blocks.append({'budget':active['budget'],'activation':active['activation'],
                'terminal':index,'effect':'natural_end' if event=='natural_end' else 'budget_forced_end'})
            active = None
        else:
            return None
    return blocks if active is None else None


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
    attributed = bool(single_request_container is True and request_identity and expected_probe_count == 1)
    blocks = _complete_trace_blocks(events)
    completed = bool(attributed and budget_match and blocks is not None
                     and len(blocks) == expected_probe_count)
    forced_budget_end_observed = bool(completed and all(b['effect']=='budget_forced_end' for b in blocks))
    natural_end_observed = bool(completed and all(b['effect']=='natural_end' for b in blocks))
    if forced_budget_end_observed:
        application_status = "budget_forced_end_trace_observed_conditional"
    elif natural_end_observed:
        application_status = "natural_end_trace_observed_conditional"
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
        # Legacy aggregate trace lacks native request ID and DEBUG prefill
        # boundaries; a caller assertion alone cannot verify generation.
        "request_attribution_verified": False,
        "request_attribution_conditional": attributed,
        "trace_terminal_observed_conditional": forced_budget_end_observed or natural_end_observed,
        "control_effect_observed": False,
        "generated_stage_verified": False,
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


# Strict owner-disposable diagnostics only. b13409 actual COM_* prefix is
# "cmn  %12.*s:" (common/common.h L41-42), DEBUG=5 (common/log.h L24-25).
# Source usage_json_oaicompat (server-task.cpp L367-373) has NO reasoning count.
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_PREFIX = r"(?:[0-9]+\.[0-9]{2}\.[0-9]{3}\.[0-9]{3}\s+)?(?:[IDWE]\s+)?"
_TRACE = re.compile(_PREFIX+r"cmn\s+common_reaso:\s+(.+)")
_SCHEMA = re.compile(_PREFIX+r"srv\s+eval_llama_c:\s+reasoning budget: tokens=(-?[0-9]{1,10}), generation_prompt=.*")
_PREFILL = re.compile(_PREFIX+r"common_sampler_init: reasoning-budget accepted prefill token \([0-9]+\)")
_HASH = re.compile(r"[a-f0-9]{64}")
_MAX_LOG_BYTES = 2*1024*1024


def _trace_delta(before,after):
    # Docker stdout/stderr are separate. Never invent interstream ordering,
    # accept rotating/truncated prefix, or retain trace content in the receipt.
    if not isinstance(before,tuple) or not isinstance(after,tuple) or len(before)!=2 or len(after)!=2:
        return None
    out=[]
    for old,new in zip(before,after):
        if (not isinstance(old,str) or not isinstance(new,str)
                or len(new.encode('utf-8',errors='replace'))>_MAX_LOG_BYTES
                or not new.startswith(old) or old and not old.endswith('\n')
                or new and not new.endswith('\n')):
            return None
        out.append(new[len(old):].splitlines())
    return out


def build_request_reasoning_diagnostic(*, body, response, status, container_id, before, after,
                                       idle_before, idle_after, default_http_transport):
    """Bounded source-supported observation; never equates text to tokens.

    Only the existing owner disposable request is observed. Snapshot ordering
    and one schema/sampler chain support conditional attribution, not an
    independently authenticated native request ID or sole-client proof.
    """
    requested=body.get('reasoning_budget_tokens') if isinstance(body,dict) else None
    result={'schema':'ai-core.mimo.reasoning-request-diagnostic/v1',
        'provider_build_source':'b13409-e2dd959de','requested_budget_tokens':requested,
        'request_body_sha256':None,'request_wire_serialization_verified':False,
        'provider_completion_id_sha256':None,'container_id':None,
        'request_attribution_verified':False,'request_attribution_status':'UNVERIFIED',
        'trace_budget_matches_request':False,'generated_stage_trace_effect':None,
        'trace_block_count':None,'thinking_tokens':None,'remaining_tokens':None,
        'provider_reported_reasoning_tokens':None,'claimed_applied':False,
        'formal_acceptance_claimed':False,'application_status':'UNVERIFIED'}
    if (not isinstance(body,dict) or type(requested) is not int or requested<0
            or 'thinking_budget_tokens' in body or 'reasoning_budget' in body
            or body.get('stream') is not False or not isinstance(response,dict)):
        return result
    try:result['request_body_sha256']=hashlib.sha256(json.dumps(body).encode('utf-8')).hexdigest()
    except (ValueError,TypeError,UnicodeError):return result
    result['request_wire_serialization_verified']=default_http_transport is True
    if isinstance(container_id,str) and _HASH.fullmatch(container_id):result['container_id']=container_id
    cid=response.get('id')
    if isinstance(cid,str) and re.fullmatch(r'chatcmpl-[A-Za-z0-9_-]{1,128}',cid):
        result['provider_completion_id_sha256']=hashlib.sha256(cid.encode()).hexdigest()
    if status!=200:return result
    # Provider counters only; the pinned source does not emit reasoning_tokens.
    try:
        from .model_gate import observed_provider_metrics
    except ImportError:
        from model_gate import observed_provider_metrics
    result['provider_reported_reasoning_tokens']=observed_provider_metrics(response).get('reasoning_tokens')
    choices=response.get('choices')
    if (not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict)
            or choices[0].get('finish_reason') not in ('stop','length')
            or result['container_id'] is None or result['provider_completion_id_sha256'] is None
            or idle_before is not True or idle_after is not True or default_http_transport is not True):return result
    delta=_trace_delta(before,after)
    if delta is None:return result
    streams=[]
    for stream_index,lines in enumerate(delta):
        events=[]; schema=[]; prefill=[]; positions=[]
        for i,line in enumerate(lines):
            line=_ANSI.sub('',line).strip()
            sm=_SCHEMA.fullmatch(line)
            if sm:schema.append((i,int(sm.group(1))))
            if _PREFILL.fullmatch(line):prefill.append(i)
            tm=_TRACE.fullmatch(line)
            if tm:
                matched=extract_reasoning_trace_events([tm.group(1)])
                if len(matched)!=1:return result
                # Source patterns must match the complete event, not a raw
                # prompt/log substring. COM_TRC's line origin is explicit.
                if not any(pattern.fullmatch(tm.group(1)) for _,pattern in PATTERNS):return result
                events.extend(matched);positions.append(i)
        if events or schema or prefill:
            if not before[stream_index]:return result
            streams.append((events,schema,prefill,positions))
    if len(streams)!=1:return result
    events,schema,prefill,positions=streams[0]
    blocks=_complete_trace_blocks(events)
    if (len(schema)!=1 or schema[0][1]!=requested or not prefill or not events
            or schema[0][0]>=positions[0] or blocks is None or not blocks
            or not all(b['budget']==requested for b in blocks)):return result
    result['trace_budget_matches_request']=True;result['trace_block_count']=len(blocks)
    if len(blocks)!=1:
        result['application_status']='MULTIPLE_BLOCKS_TRACE_NOT_TOTAL_BUDGET'
        return result
    if positions[blocks[0]['terminal']]<=max(prefill):return result
    # The exact sampler terminal occurred after the last DEBUG5 prefill
    # acceptance. Without native trace/request IDs this remains conditional.
    result['request_attribution_status']='OWNER_DISPOSABLE_WINDOW_CONDITIONAL'
    result['generated_stage_trace_effect']=blocks[0]['effect']
    result['application_status']='GENERATED_STAGE_TRACE_CONSISTENT_CONDITIONAL'
    return result
