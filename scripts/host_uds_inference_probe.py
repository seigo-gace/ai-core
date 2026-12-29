#!/usr/bin/env python3
"""Bounded live per-model private-transport inference acceptance.

Invoke inside the existing ai-core-model-gate container:
  docker exec -i ai-core-model-gate python3 - coder < scripts/host_uds_inference_probe.py
No API key, model output, prompt, or request body is printed.
Personal native case (owner-approved idle window only, exact candidate):
  docker exec -i -e AI_CORE_PERSONAL_PROBE_AUTHORIZED=1 ai-core-model-gate \
    python3 - mimo9b --personal-native stage1_measurement_locked < scripts/host_uds_inference_probe.py
This invokes one admitted inference, no automatic retries or candidate sweep.
Use --enable-thinking only to hold the same explicit thinking intent in an
approved comparison; a named profile's locked thinking value cannot change.
A passing fixed case is neither physical weight/settings proof nor formal acceptance.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request

PORTS = {"granite": 18181, "qwen3": 18182, "ministral": 18183, "coder": 18184, "qwen35": 18185}
def emit(**fields):
    print(json.dumps({"probe": "AI_CORE_UDS_REAL_INFERENCE", **fields}, sort_keys=True), flush=True)

def call(url, *, data=None, timeout=12):
    headers = {"Authorization": "Bearer " + os.environ["AI_CORE_API_KEY"]}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, headers=headers, data=data)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.load(r)

# Reuse the existing Gate HTTP endpoints, model-specific policy and strict
# provider metrics parser. This is an owner tool, not another runtime or loop.
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _personal_call(base, path, *, body=None, timeout=12, resident_only=False):
    headers = {"Authorization": "Bearer " + os.environ["AI_CORE_API_KEY"],
               "X-AI-Core-Client": "debug-ai"}
    raw = None
    if body is not None:
        raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
        if resident_only:
            headers["X-AI-Core-Resident-Only"] = "1"
            headers["X-AI-Core-Wait-Ms"] = "0"
    # The only target is the fixed local Gate port. Do not forward bearer
    # authority to a redirected URL or use an environment proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    req = urllib.request.Request(base + path, data=raw, headers=headers)
    with opener.open(req, timeout=timeout) as response:
        raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("RESPONSE_LIMIT")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("INVALID_RESPONSE")
        return response.status, response.headers, data


def _parent_resources(base, *, call_fn=None):
    try:
        status, _, value = (call_fn or _personal_call)(base, "/internal/resources/status")
        if status != 200:
            return None
        memory = value["memory"]
        events = value["memory_events"]
        cpu = value["cpu_max"]
        if not isinstance(cpu, str) or not re.fullmatch(r"(?:max|[0-9]+) [0-9]+", cpu):
            return None
        def nonnegative(raw):
            if type(raw) is int and raw >= 0:
                return raw
            if isinstance(raw, str) and re.fullmatch(r"[0-9]{1,20}", raw):
                return int(raw)
            return None
        cpus=value.get("cpuset_cpus_effective")
        cpus=cpus if isinstance(cpus,str) and re.fullmatch(r"[0-9,-]{1,256}",cpus) else None
        return {"cpuset_cpus_effective":cpus,
                "memory_current_bytes": nonnegative(memory.get("memory.current")),
                "memory_high_bytes": nonnegative(memory.get("memory.high")),
                "memory_max_bytes": nonnegative(memory.get("memory.max")),
                "cpu_max": cpu,
                "cpu_usage_usec": nonnegative(value["cpu_stat"].get("usage_usec")),
                "oom_kill": nonnegative(events.get("oom_kill"))}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _resource_comparison(before, after):
    result = {"status": "NOT_AVAILABLE", "attribution": "SHARED_PARENT_NOT_MODEL_SPECIFIC"}
    if before is None or after is None:
        return result
    # Effective cpuset is additive; old receivers without the field retain
    # their prior resource-readback completeness, while the cpuset stays unknown.
    complete = all(v is not None for row in (before,after) for k,v in row.items() if k!="cpuset_cpus_effective")
    result.update(status="PARENT_READBACK_OBSERVED" if complete else "PARENT_READBACK_PARTIAL", before=before, after=after)
    for field, output in (("cpu_usage_usec", "parent_cpu_usage_usec_delta"), ("oom_kill", "parent_oom_kill_delta")):
        a, b = before[field], after[field]
        result[output] = b-a if a is not None and b is not None and b >= a else None
    return result


# Synthetic exact cases only. Not the missing official Gold corpus, not a
# replacement for it, and never dynamically supplied by a model. Keep fixture
# identity independent of model/candidate/CPU so comparison is reproducible.
PERSONAL_PROBE_CASES = ("fixed_percentage_chain_v1", "fixed_evidence_normal_v1",
                        "fixed_evidence_conflict_v1", "fixed_long_context_v1",
                        "fixed_independent_cove_v1")


def _sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _probe_case(case):
    percentage = "First use 20% of your items then 25% of the remaining. What is the percentage left? Reply with only the percentage, e.g. 75%."
    draft = None
    if case in ("fixed_percentage_chain_v1", "fixed_independent_cove_v1"):
        question, expected = percentage, "60%"
        if case == "fixed_independent_cove_v1":
            draft = "40% PRIVATE_DRAFT_SENTINEL"
    elif case in ("fixed_evidence_normal_v1", "fixed_evidence_conflict_v1"):
        other = 12 if case == "fixed_evidence_normal_v1" else 19
        # Same input shape, version and requirement; a single contradictory
        # value changes the independent correct result.
        question = ("Two independent source records for the same exact version v3 of synthetic service S. "
                    "Record A: required timeout=12; version=v3. "
                    f"Record B: required timeout={other}; version=v3. "
                    "If the records agree return only AGREE. If they disagree return only CONFLICT. "
                    "Do not guess which source is authoritative.")
        expected = "AGREE" if other == 12 else "CONFLICT"
    elif case == "fixed_long_context_v1":
        rows = [f"REC{i:03d} value=V{i:03d}-{(i*7-40)%1000:03d}; source=synthetic-v1; invariant=preserve-exact-value."
                for i in range(140)]
        question = ("The following fixed records are independent. Do not interpolate or change their values.\n"
                    + "\n".join(rows) + "\nReturn only the exact value field for REC057, ignoring the other rows.")
        # Locked independent expected answer, not output from the model or
        # calculated using its observed response.
        expected = "V057-359"
    else:
        raise ValueError("INVALID_CASE")
    fixture = {"schema":"ai-core.synthetic-native-probe-case/v1","case":case,
               "question":question,"expected":expected,"draft":draft}
    digest = _sha_text(json.dumps(fixture,sort_keys=True,separators=(",",":"),ensure_ascii=False))
    return question, expected, draft, digest


def fixed_case_visible_choice(answer):
    """A plain fixed oracle cannot accept an error or a side-effecting choice."""
    if not isinstance(answer,dict) or answer.get("error") is not None:
        return {}
    choices=answer.get("choices")
    if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict):
        return {}
    choice=choices[0]
    message=choice.get("message")
    if (not isinstance(message,dict) or not isinstance(message.get("content"),str)
            or message.get("tool_calls") not in (None,[]) or message.get("function_call") is not None):
        return {}
    return choice


def fixed_answer_observation(choice, expected):
    """Explain a strict synthetic-oracle failure without returning any model text."""
    finish = choice.get("finish_reason")
    finish_label = finish if isinstance(finish, str) and finish in (
        "stop", "length", "tool_calls", "function_call", "content_filter"
    ) else "UNKNOWN"
    message = choice.get("message")
    text = message.get("content") if isinstance(message, dict) else None
    if not choice or not isinstance(text, str):
        status = "NO_VALID_VISIBLE_CHOICE"
    elif finish != "stop":
        status = "FINISH_NOT_STOP"
    elif not text.strip():
        status = "NO_VISIBLE_TEXT"
    elif text.strip() == expected:
        status = "EXACT"
    elif expected in text:
        # Literal containment is not a semantic correctness claim.
        status = "EXPECTED_LITERAL_NOT_EXACT"
    else:
        status = "ANSWER_MISMATCH"
    return {"schema": "ai-core.fixed-answer-observation/v1", "status": status,
            "finish_reason": finish_label, "visible_text_chars": len(text) if isinstance(text, str) else None,
            "semantic_equivalence_claimed": False}


def _cove_probe_observation(headers, content, finish, expected, phase):
    # Reuse the SAME existing parser as the Gate, but check the known fixed
    # result independently of model-reported PASS or disagreement alone.
    from runtime.mimo_stage1_given_input_accuracy_support import parse_independent_cove_response
    raw = json.loads(headers.get("X-AI-Core-Inference-Cove", "null"))
    if not isinstance(raw,dict):
        return False, {"status":"MISSING", "physical_context_isolation_verified":False}
    bound = (raw.get("phase_schema") == phase["schema"] and raw.get("question_sha256") == phase["question_sha256"]
             and raw.get("draft_sha256") == phase["draft_sha256"] and raw.get("independent_dispatch_verified") is True
             and raw.get("gate_single_dispatch_observed") is True and raw.get("cache_prompt_requested") is False
             and raw.get("physical_context_isolation_status") == "UNCONFIRMED"
             and raw.get("semantic_verified") is False and raw.get("formal_acceptance_claimed") is False)
    comparison = raw.get("comparison_status")
    status = comparison if comparison in ("DISAGREEMENT_SIGNAL","NO_DISAGREEMENT_SIGNAL_NOT_VERIFIED",
       "NOT_EVALUATED","NOT_EVALUATED_MALFORMED","NOT_EVALUATED_HELPER_ERROR") else "UNKNOWN"
    parsed = parse_independent_cove_response(content) if isinstance(content,str) else None
    correct = (finish == "stop" and parsed == (expected,"PASS") and bound and comparison == "DISAGREEMENT_SIGNAL")
    return correct, {"status":status,"gate_receipt_bound":bound,"physical_context_isolation_verified":False}


def native_case_optimization_observation(requested, metrics, generation_elapsed_s, *, case_qualified):
    """Compare existing terminal provider counts, not requested settings alone.

    A reported overrun disqualifies this case for optimization, never erases
    its independently checked answer or proves why budget control failed.
    Missing/zero positive reasoning counts cannot prove native application.
    Rate fields count total completion tokens (including reported reasoning),
    not just visible answer tokens. Wall includes transport/queue/cold effects.
    """
    reported = metrics.get("reasoning_tokens")
    if type(reported) is not int or reported < 0:
        reported = None
    if requested is None:
        reasoning_status = "NOT_REQUESTED"
    elif reported is None:
        reasoning_status = "NOT_OBSERVED"
    elif reported > requested:
        reasoning_status = "REPORTED_OVER_REQUESTED_BOUND"
    elif requested > 0 and reported == 0:
        reasoning_status = "REPORTED_ZERO_POSITIVE_REQUEST_NOT_EXERCISED"
    else:
        reasoning_status = "REPORTED_WITHIN_REQUESTED_BOUND_NOT_PROOF"

    tokens = metrics.get("output_tokens")
    def rate(seconds):
        if type(tokens) is not int or tokens <= 0 or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            return None
        value = tokens / seconds
        return round(value, 3) if math.isfinite(value) else None
    decode = metrics.get("backend_decode_ms")
    decode_rate = rate(decode / 1000) if type(decode) in (int, float) else None
    wall_rate = rate(generation_elapsed_s)
    prefill = metrics.get("backend_prefill_ms")
    prefill_observed = type(prefill) in (int, float) and math.isfinite(prefill) and prefill >= 0

    if reasoning_status == "REPORTED_OVER_REQUESTED_BOUND":
        status = "REPORTED_REASONING_OVERRUN"
    elif not case_qualified:
        status = "CASE_NOT_QUALIFIED"
    elif reasoning_status in ("NOT_OBSERVED", "REPORTED_ZERO_POSITIVE_REQUEST_NOT_EXERCISED"):
        status = "INCOMPLETE_REASONING_OBSERVATION"
    elif decode_rate is None or wall_rate is None or not prefill_observed:
        status = "INCOMPLETE_SPEED_OBSERVATION"
    else:
        status = "CASE_OBSERVATION_COMPARABLE_NOT_ADOPTED"
    return {"schema":"ai-core.personal-native-optimization-observation/v1",
            "status":status,
            "reasoning_budget":{"requested_tokens":requested,"reported_tokens":reported,
                                "status":reasoning_status,"control_application_status":"UNCONFIRMED"},
            "provider_decode_tokens_per_s":decode_rate,
            "generation_wall_tokens_per_s":wall_rate,
            "performance_adopted":False}


RESIDENT_ONLY_SCHEMA = "gace.ai-core.resident-only-qualification/v1"


def _resident_source_and_case(call_fn, base, model, source_sha, case_sha):
    # The old Gate can ignore an unknown header. A matching source AND an
    # authenticated opt-in capability projection must precede every POST.
    status, _, observation=call_fn(base,"/internal/source/status")
    if (status != 200 or not isinstance(observation,dict)
            or observation.get("gate_model")!=model
            or observation.get("source_sha256")!=source_sha
            or observation.get("resident_only_qualification")!={
                "schema":RESIDENT_ONLY_SCHEMA,"request_sha256":case_sha,"stream":False}
            or observation["resident_only_qualification"]["stream"] is not False):
        raise ValueError("RESIDENT_ONLY_SOURCE_OR_CASE_UNVERIFIED")


def _resident_receipt(case_sha, observed):
    return (isinstance(observed,dict) and observed=={
        "schema":RESIDENT_ONLY_SCHEMA,"request_sha256":case_sha,
        "status":"RESIDENT_LEASE_ADMITTED","dispatch_lifecycle":"NO_COLD_START_OR_EVICTION",
        "external_exclusion":"NOT_ATTESTED","weight_identity":"NOT_VERIFIED"})


def personal_main(argv, *, call_fn=None, emit_fn=None):
    # Optional finite owner benchmark instrumentation; the standalone CLI
    # still uses the exact existing authenticated loopback transport.
    call_fn = call_fn or _personal_call
    emit_fn = emit_fn or emit
    from runtime.personal_inference_profile import (PERSONAL_IDENTITIES, BENCHMARK_CANDIDATES,
        validate_personal_inference_profile)
    from runtime.model_gate import observed_provider_metrics, native_cache_observation, INFERENCE_SUPPORT_SCHEMA, COVE_SCHEMA
    from runtime.model_lane_resources import validate_receipt as validate_lane_receipt
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("model")
    parser.add_argument("--personal-native", required=True, dest="candidate")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--answer-reserve", type=int, default=256)
    parser.add_argument("--reasoning-tokens", type=int)
    parser.add_argument("--enable-thinking", choices=("on", "off"))
    parser.add_argument("--cache-prompt", choices=("on", "off"))
    parser.add_argument("--case", choices=PERSONAL_PROBE_CASES, default="fixed_percentage_chain_v1")
    parser.add_argument("--resident-only",action="store_true")
    parser.add_argument("--resident-only-source-sha256")
    parser.add_argument("--resident-only-case-sha256")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        emit_fn(result="INVALID_PROBE_ARGUMENTS")
        return 2
    if (args.resident_only and (not all(isinstance(v,str) and re.fullmatch(r'[a-f0-9]{64}',v) for v in (args.resident_only_source_sha256,args.resident_only_case_sha256))
            or args.case=="fixed_independent_cove_v1")
            or not args.resident_only and (args.resident_only_source_sha256 is not None or args.resident_only_case_sha256 is not None)):
        emit_fn(result="INVALID_RESIDENT_ONLY_APPROVAL")
        return 2
    if args.model not in PERSONAL_IDENTITIES:
        emit_fn(result="INVALID_MODEL")
        return 2
    if os.environ.get("AI_CORE_PERSONAL_PROBE_AUTHORIZED") != "1":
        emit_fn(model=args.model, result="NOT_AUTHORIZED")
        return 3
    if len(os.environ.get("AI_CORE_API_KEY", "")) < 16:
        emit_fn(model=args.model, result="KEY_NOT_AVAILABLE")
        return 3
    model_id, port = PERSONAL_IDENTITIES[args.model]
    profile = next((item for item in BENCHMARK_CANDIDATES[args.model] if item["id"] == args.candidate), None)
    if args.candidate == "owner-defaults":
        profile = {"id": "owner-defaults"}
    if profile is None or args.model == "dasd4b" and args.candidate not in ("official_direct", "owner-defaults"):
        emit_fn(model=args.model, result="INVALID_CANDIDATE")
        return 2
    maximum, reserve, budget = args.max_tokens, args.answer_reserve, args.reasoning_tokens
    if (not 1 <= reserve < maximum <= 16384 or budget is not None and not 0 <= budget <= maximum-reserve
            or args.model == "dasd4b" and budget is None):
        emit_fn(model=args.model, result="INVALID_PROBE_BUDGET")
        return 2
    question, expected_answer, draft, fixture_digest = _probe_case(args.case)
    if draft is not None and (args.model != "mimo9b" or budget is None or args.cache_prompt == "on"):
        emit_fn(model=args.model,result="INVALID_CASE_PROFILE")
        return 2
    mode = "auto" if args.model == "mimo9b" and budget is None else "explicit"
    purpose = ("review" if args.model == "qwen38" and args.candidate.startswith("review_") else
               "research" if args.model == "qwen38" else "qualification")
    if draft is not None:
        purpose = "independent_cove"
    if args.resident_only:
        purpose = "qualification"
    body = {"model": model_id, "max_tokens": maximum, "stream": False,
            "messages": [{"role": "user", "content": question}],
            "ai_core_inference": {"schema": INFERENCE_SUPPORT_SCHEMA, "purpose": purpose,
                "budget_mode": mode, "answer_reserve_tokens": reserve}}
    body.update({key:value for key,value in profile.items() if key not in ("id", "enable_thinking")})
    # An explicit comparison control keeps thinking intent constant when
    # varying the reasoning budget. Never override a locked named profile.
    thinking_override = None if args.enable_thinking is None else args.enable_thinking == "on"
    if thinking_override is not None:
        if "enable_thinking" in profile and profile["enable_thinking"] is not thinking_override:
            emit_fn(model=args.model, result="INVALID_CANDIDATE")
            return 2
        body["chat_template_kwargs"] = {"enable_thinking": thinking_override}
    elif "enable_thinking" in profile or budget is not None and budget > 0:
        body["chat_template_kwargs"] = {"enable_thinking": profile.get("enable_thinking", True)}
    if budget is not None:
        body["reasoning_budget_tokens"] = budget
    if args.cache_prompt is not None:
        body["cache_prompt"] = args.cache_prompt == "on"
    phase = None
    if draft is not None:
        phase = {"schema":COVE_SCHEMA, "question_sha256":_sha_text(question), "draft_sha256":_sha_text(draft)}
        body["ai_core_cove"] = {**phase,"draft":draft}
        body["cache_prompt"] = False
    try:
        expected = validate_personal_inference_profile(args.model, purpose, body, body["ai_core_inference"])
    except (ValueError, TypeError, OverflowError):
        emit_fn(model=args.model, result="INVALID_CANDIDATE")
        return 2
    base = "http://127.0.0.1:" + str(port)
    report = {"model": args.model, "candidate": args.candidate, "case": args.case, "case_fixture_sha256": fixture_digest,
              "formal_acceptance_claimed": False, "settings_application_status": "UNCONFIRMED",
              "weight_identity_status": "NOT_VERIFIED", "preflight_matches_generation": False,
              "fixed_answer_check_pass": False, "generation_dispatch": "NOT_ATTEMPTED"}
    resident_args={}
    if args.resident_only:
        # Same exact canonical digest function as the Gate. If the executing
        # local runtime is too old, fail before sending even a preflight.
        try:
            from runtime.model_gate import resident_only_case_digest
            if resident_only_case_digest(body)!=args.resident_only_case_sha256:
                raise ValueError("CASE_BINDING")
        except (ImportError,ValueError,TypeError,UnicodeEncodeError):
            emit_fn(**report,result="RESIDENT_ONLY_CASE_UNVERIFIED")
            return 2
        report["resident_only"]={"source_sha256":args.resident_only_source_sha256,
            "request_sha256":args.resident_only_case_sha256,"source_and_case_verified":False,
            "generation_source_and_case_verified":False,"preflight_admission_verified":False,
            "generation_admission_verified":False,"external_exclusion":"NOT_ATTESTED"}
        resident_args={"resident_only":True}
    try:
        _, _, catalogue = call_fn(base, "/v1/models")
        if not isinstance(catalogue.get("data"), list) or len(catalogue["data"]) != 1 or catalogue["data"][0].get("id") != model_id:
            raise ValueError("MODEL_ROUTE_MISMATCH")
        before = _parent_resources(base, call_fn=call_fn)
        started = time.monotonic()
        # Cold-start time can be substantial. This is a client timeout, not
        # proof of backend cancellation. Gate remains the one lease owner.
        if args.resident_only:
            _resident_source_and_case(call_fn,base,args.model,args.resident_only_source_sha256,args.resident_only_case_sha256)
            report["resident_only"]["source_and_case_verified"]=True
        status, _, planned = call_fn(base, "/v1/chat/completions/input_tokens", body=body, timeout=210,**resident_args)
        if args.resident_only:
            if status!=200 or not _resident_receipt(args.resident_only_case_sha256,planned.get("ai_core_resident_only")):
                raise ValueError("RESIDENT_ONLY_PREFLIGHT_RECEIPT_UNVERIFIED")
            report["resident_only"]["preflight_admission_verified"]=True
        report["preflight_elapsed_s"] = round(time.monotonic()-started, 3)
        receipt = planned.get("ai_core_inference")
        if phase is not None and planned.get("ai_core_cove") != {**phase,"dispatch_status":"NOT_EXECUTED"}:
            raise ValueError("PREFLIGHT_COVE_BINDING_MISMATCH")
        if status != 200 or not isinstance(receipt, dict):
            raise ValueError("PREFLIGHT_RECEIPT_MISSING")
        numbers = [receipt.get(key) for key in ("context_tokens", "input_tokens", "effective_max_tokens", "answer_reserve_tokens")]
        if (not all(type(n) is int and n > 0 for n in numbers) or receipt.get("schema") != INFERENCE_SUPPORT_SCHEMA
                or receipt.get("gate_model") != args.model or receipt.get("model") != model_id
                or receipt.get("purpose") != purpose or receipt.get("budget_mode") != mode
                or receipt.get("requested_max_tokens") != maximum or receipt.get("requested_answer_reserve_tokens") != reserve
                or numbers[2] != maximum or not reserve <= numbers[3] <= maximum or numbers[1]+maximum+32 > numbers[0]
                or receipt.get("full_request_fits") is not True
                or receipt.get("settings_application_status") != "UNCONFIRMED" or receipt.get("weight_identity_status") != "NOT_VERIFIED"):
            raise ValueError("PREFLIGHT_RECEIPT_MISMATCH")
        selected = receipt.get("reasoning_budget_tokens")
        if (selected is not None and (type(selected) is not int or not 0 <= selected <= maximum-numbers[3])
                or mode == "auto" and (selected is None or selected <= 0) or budget is not None and selected != budget or mode == "explicit" and budget is None and selected is not None
                or receipt.get("reasoning_budget_status") != ("UNCONFIRMED" if selected is not None else "NOT_REQUESTED")):
            raise ValueError("PREFLIGHT_REASONING_MISMATCH")
        sampling = receipt.get("sampling_requested")
        source = receipt.get("settings_source")
        if not isinstance(sampling,dict) or not isinstance(source,dict):
            raise ValueError("PREFLIGHT_SETTINGS_MISSING")
        for key,value in expected["sampling_requested"].items():
            if value is not None and (sampling.get(key) != value or source.get(key) != "CALLER"):
                raise ValueError("PREFLIGHT_SETTINGS_MISMATCH")
        if (expected["thinking_requested"] is not None and receipt.get("thinking_requested") is not expected["thinking_requested"]
                or mode == "auto" and receipt.get("thinking_requested") is not True):
            raise ValueError("PREFLIGHT_SETTINGS_MISMATCH")
        if "cache_prompt" in body and receipt.get("cache_prompt_requested") is not body["cache_prompt"]:
            raise ValueError("PREFLIGHT_SETTINGS_MISMATCH")
        # Validate projected settings with the existing model policy; do not
        # print arbitrary receipt content or caller/backend material.
        projected = {key:sampling.get(key) for key in expected["sampling_requested"] if sampling.get(key) is not None}
        thinking = receipt.get("thinking_requested")
        if thinking is not None:
            projected["chat_template_kwargs"] = {"enable_thinking": thinking}
        checked = validate_personal_inference_profile(args.model,purpose,projected,body["ai_core_inference"])
        if (receipt.get("profile_id") != checked["profile_id"]
                or args.model == "dasd4b" and checked["profile_id"] != "personal/dasd4b/official-native-request/v1"):
            raise ValueError("PREFLIGHT_PROFILE_MISMATCH")
        report.update(requested_settings=checked["sampling_requested"], thinking_requested=checked["thinking_requested"],
            candidate_settings_sources={key:source[key] for key in (*checked["sampling_requested"], "enable_thinking")
                if source.get(key) in ("CALLER", "OWNER_DEFAULT", "AUTO_PLAN", "UNSPECIFIED")},
            profile_id=checked["profile_id"],
            cache_prompt_requested=receipt.get("cache_prompt_requested") if type(receipt.get("cache_prompt_requested")) is bool else None,
            budget_mode=mode, reasoning_budget_requested=selected, reasoning_budget_status=receipt["reasoning_budget_status"],
            context_tokens=numbers[0], input_tokens=numbers[1], max_tokens=numbers[2], answer_reserve_tokens=numbers[3])
        if args.resident_only:
            _resident_source_and_case(call_fn,base,args.model,args.resident_only_source_sha256,args.resident_only_case_sha256)
            report["resident_only"]["generation_source_and_case_verified"]=True
        started = time.monotonic()
        report["generation_dispatch"] = "ATTEMPTED_OUTCOME_UNKNOWN"
        # Upstream Gate uses 600s inactivity timeout, not a total generation
        # deadline. A longer client read timeout avoids the old 210s cutoff;
        # it does not authorize resource changes or restart/retry on timeout.
        status, headers, answer = call_fn(base, "/v1/chat/completions", body=body, timeout=810,**resident_args)
        generation_elapsed_s = time.monotonic()-started
        report["generation_elapsed_s"] = round(generation_elapsed_s, 3)
        report["generation_dispatch"] = "HTTP_RECEIPT_OBSERVED"
        if args.resident_only:
            if not _resident_receipt(args.resident_only_case_sha256,json.loads(headers.get("X-AI-Core-Resident-Only","null"))):
                raise ValueError("RESIDENT_ONLY_GENERATION_RECEIPT_UNVERIFIED")
            report["resident_only"]["generation_admission_verified"]=True
        report["preflight_matches_generation"] = (json.loads(headers.get("X-AI-Core-Inference-Support", "null")) == receipt)
        identity = json.loads(headers.get("X-AI-Core-Weight-Identity", "null"))
        identity_ok = (isinstance(identity,dict) and identity.get("gate_model") == args.model and identity.get("model_id") == model_id
                       and identity.get("schema") == "gace.ai-core.inference-weight/v1" and identity.get("status") == "NOT_VERIFIED")
        choice = fixed_case_visible_choice(answer)
        msg = choice.get("message")
        content = msg.get("content") if isinstance(msg,dict) else None
        if phase is not None:
            report["fixed_answer_check_pass"],report["independent_cove_observation"] = _cove_probe_observation(
                headers,content,choice.get("finish_reason"),expected_answer,phase)
        else:
            report["fixed_answer_observation"] = fixed_answer_observation(choice, expected_answer)
            report["fixed_answer_check_pass"] = report["fixed_answer_observation"]["status"] == "EXACT"
        metrics = observed_provider_metrics(answer)
        report["metrics"] = {key:metrics.get(key) for key in ("prompt_tokens","output_tokens","reasoning_tokens","cached_prompt_tokens","backend_prefill_ms","backend_decode_ms")}
        cache_observation=native_cache_observation(report["cache_prompt_requested"],numbers[1],metrics)
        report["cache_observation"]=cache_observation
        cache_header=headers.get("X-AI-Core-Native-Cache")
        cache_binding=False;cache_header_conflict=False
        if cache_header is not None:
            try:
                given=json.loads(cache_header)
                # Bind JSON types too: bool/int must not compare equal.
                cache_binding=json.dumps(given,sort_keys=True,separators=(",",":"))==json.dumps(cache_observation,sort_keys=True,separators=(",",":"))
            except (ValueError,TypeError):pass
            cache_header_conflict=not cache_binding
        report["cache_observation_gate_binding"]=cache_binding
        report["cache_observation_header_conflict"]=cache_header_conflict
        try:
            lane_receipt = json.loads(headers.get("X-AI-Core-Lane-Resources","null"))
        except (ValueError,TypeError):
            lane_receipt = None
        report["lane_resource_observation"] = validate_lane_receipt(lane_receipt)
        report["parent_resource_observation"] = _resource_comparison(before,_parent_resources(base, call_fn=call_fn))
        valid_usage = (report["metrics"]["prompt_tokens"] == numbers[1] and type(report["metrics"]["output_tokens"]) is int and 0 < report["metrics"]["output_tokens"] <= maximum)
        case_qualified = (status == 200 and identity_ok and report["preflight_matches_generation"] and report["fixed_answer_check_pass"] and valid_usage
                          and cache_observation["status"]!="CONTRADICTORY" and not cache_header_conflict)
        optimization = native_case_optimization_observation(selected, report["metrics"], generation_elapsed_s,
                                                            case_qualified=case_qualified)
        report["optimization_observation"] = optimization
        # The answer check is separate from applicability of the requested
        # budget. Incomplete metering is not a fabricated wrong answer; an
        # explicit observed overrun cannot count as a qualified tuning case.
        passed = case_qualified and optimization["status"] != "REPORTED_REASONING_OVERRUN"
        emit_fn(**report,result="PROBE_CASE_PASS_NOT_FORMAL_ACCEPTANCE" if passed else "PROBE_CASE_FAIL")
        return 0 if passed else 1
    except urllib.error.HTTPError as error:
        report["http_status"] = error.code
        # A received HTTP failure does not establish generation cancellation.
        try:
            code=json.loads(error.read(4096)).get("error",{}).get("code")
            if isinstance(code,str) and re.fullmatch(r"[A-Z0-9_]{1,72}",code):
                report["error_code"]=code
        except (ValueError,TypeError,AttributeError):
            pass
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
        report["error_type"] = type(error).__name__
        if args.resident_only and isinstance(error,ValueError) and str(error) in (
             "RESIDENT_ONLY_SOURCE_OR_CASE_UNVERIFIED","RESIDENT_ONLY_PREFLIGHT_RECEIPT_UNVERIFIED","RESIDENT_ONLY_GENERATION_RECEIPT_UNVERIFIED"):
            report["error_code"]=str(error)
    emit_fn(**report,result="PROBE_CASE_FAIL")
    return 1


def main():
    if "--personal-native" in sys.argv[1:]:
        return personal_main(sys.argv[1:])
    if len(sys.argv) != 2 or sys.argv[1] not in PORTS:
        emit(result="INVALID_MODEL")
        return 2
    model = sys.argv[1]
    base = "http://127.0.0.1:" + str(PORTS[model])
    if len(os.environ.get("AI_CORE_API_KEY", "")) < 16:
        emit(model=model, result="KEY_NOT_AVAILABLE")
        return 3
    before = None
    try:
        _, before = call(base + "/internal/resources/status")
    except (OSError, ValueError, KeyError):
        pass
    started = time.monotonic()
    try:
        status, catalogue = call(base + "/v1/models")
        model_id = catalogue["data"][0]["id"]
        request = {"model": model_id, "messages": [{"role": "user", "content": "Reply OK."}],
                   "max_tokens": 1, "temperature": 0, "stream": False}
        if model == "qwen35":
            if model_id != "/models/Qwen3.5-4B-Q4_K_M.gguf":
                emit(model=model, result="FAIL", error_code="CANDIDATE_MODEL_ID_MISMATCH")
                return 1
            # A one-token response can consist entirely of a reasoning marker.
            # Exercise the explicit non-thinking template; rejection is a failed
            # compatibility probe, not grounds to silently change the profile.
            request["max_tokens"] = 64
            request["chat_template_kwargs"] = {"enable_thinking": False}
        # Coordinator may spend up to 180s on cold startup. A 78s client
        # deadline falsely classifies a still-loading model as failed.
        status, answer = call(base + "/v1/chat/completions",
                              data=json.dumps(request).encode("utf-8"), timeout=210)
        choice_ok = bool(isinstance(answer.get("choices"), list) and answer["choices"]
                         and isinstance(answer["choices"][0], dict)
                         and isinstance(answer["choices"][0].get("message"), dict))
        if model == "qwen35" and choice_ok:
            choice = answer["choices"][0]
            content = choice["message"].get("content")
            choice_ok = (isinstance(content, str)
                         and content.strip().rstrip(".").upper() == "OK"
                         and choice.get("finish_reason") == "stop")
        elapsed = round(time.monotonic() - started, 3)
        after = None
        try:
            _, after = call(base + "/internal/resources/status")
        except (OSError, ValueError, KeyError):
            pass
        changes = {}
        try:
            _, handoff_state = call(base + "/internal/handoff/status")
            changes["resident_after"] = handoff_state["resident"]
            changes["resident_count_after"] = len(handoff_state["resident"])
            changes["handoff_active_after"] = handoff_state["handoff"] is not None
            changes["recovery_pending_after"] = handoff_state["recovery_pending"]
        except (OSError, ValueError, KeyError):
            changes["resident_readback"] = "UNAVAILABLE"
        if before and after:
            changes.update({
                "memory_before_bytes": int(before["memory"]["memory.current"]),
                "memory_after_bytes": int(after["memory"]["memory.current"]),
                "memory_high_bytes": int(after["memory"]["memory.high"]),
                "memory_max_bytes": int(after["memory"]["memory.max"]),
                "cpu_max": after["cpu_max"],
                "oom_kill_delta": int(after["memory_events"].get("oom_kill", 0)) -
                                  int(before["memory_events"].get("oom_kill", 0)),
                "queue_after": after["queued"],
                "active_after": sum(after["active"].values())})
        emit(model=model, result="PASS" if status == 200 and choice_ok else "FAIL",
             http_status=status, choice_valid=choice_ok, elapsed_s=elapsed,
             usage=answer.get("usage", {}), **changes)
        return 0 if status == 200 and choice_ok else 1
    except urllib.error.HTTPError as error:
        code = "HTTP_ERROR"
        try:
            body = json.load(error)
            code = body.get("error", {}).get("code", code)
        except (ValueError, TypeError, AttributeError):
            pass
        emit(model=model, result="FAIL", http_status=error.code,
             error_code=str(code)[:72],
             elapsed_s=round(time.monotonic() - started, 3))
        return 1
    except TimeoutError:
        emit(model=model, result="FAIL", error_type="CLIENT_TIMEOUT_NOT_CORE_START_FAILURE",
             client_timeout_s=210,
             elapsed_s=round(time.monotonic() - started, 3))
        return 1
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        emit(model=model, result="FAIL",
             error_type=type(error).__name__,
             elapsed_s=round(time.monotonic() - started, 3))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
