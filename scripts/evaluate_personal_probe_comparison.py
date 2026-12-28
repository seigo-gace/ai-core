#!/usr/bin/env python3
"""Offline comparison of existing content-free case/cohort receipts.

No dispatch, credentials, model output, external lookup, owner verification
or adoption. Optional binding data must be supplied from independently
verified existing owner receipts; equality is conditional, not authentication.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from scripts import host_uds_inference_probe as probe
from scripts import host_small_concurrency_probe as cohort_probe
from runtime.personal_inference_profile import PERSONAL_IDENTITIES, BENCHMARK_CANDIDATES, validate_personal_inference_profile
from runtime.model_gate import native_cache_observation

SCHEMA = "gace.ai-core.personal-probe-comparison/v1"
BINDING_SCHEMA = "gace.ai-core.owner-physical-comparison-binding/v1"
HEX = re.compile(r"[a-f0-9]{64}\Z")
GIB = 1024**3
MAX_BYTES = 4 * 1024 * 1024
HISTORICAL_MIMO_SOURCE = "6968dcd1c8c522bb1dac47f94a99b637c31210f0d2409556efcbb8fa25769537"
RUNTIME_FIELDS = ("weight_sha256", "backend_image_sha256", "effective_settings_sha256",
                  "template_sha256", "execution_settings_sha256")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def valid_hash(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def integer(value, *, positive=False):
    return value if type(value) is int and value >= int(positive) else None


def duration(value):
    return value if type(value) in (int,float) and math.isfinite(value) and value > 0 else None


def rate(n, seconds):
    if n is None or duration(seconds) is None:return None
    try:value=n/seconds
    except OverflowError:return None
    return value if math.isfinite(value) and value>=0 else None


def fixed_case(case, sha):
    if case not in probe.PERSONAL_PROBE_CASES:
        return False
    return sha == probe._probe_case(case)[3]


def _cache_evidence(raw, *, legacy, p, c, cached):
    """Recompute report arithmetic, not proof of independent owner identity."""
    request=raw.get("cache_prompt_requested") if not legacy else None
    off_positive=request is False and cached is not None and cached>0
    result={"cache_accounting_status":"NOT_REPORTED","cache_intent_status":"UNKNOWN",
            "prefill_processed_tokens":None,"cache_observation_gate_binding":False,
            "cache_accounting_contradictory":off_positive}
    observed=raw.get("cache_observation") if not legacy else None
    if observed is None:
        if off_positive:result.update(cache_accounting_status="CONTRADICTORY",cache_intent_status="OFF_POSITIVE_REPORTED")
        return result
    if not isinstance(observed,dict):
        result["cache_accounting_contradictory"]=True;return result
    # Do not trust a producer's positive status/boolean alone. Recreate the
    # content-free observation from raw provider counters and request bound.
    rebuilt=native_cache_observation(request,raw.get("input_tokens"),{
        "prompt_tokens":p,"output_tokens":c,
        "_provider_usage_cache_n":observed.get("provider_usage_cached_tokens"),
        "_provider_cache_n":observed.get("provider_timing_cached_tokens"),
        "_provider_prompt_n":observed.get("provider_prefill_processed_tokens"),
        "_provider_predicted_n":observed.get("provider_timing_output_tokens")})
    try:exact=digest(observed)==digest(rebuilt)
    except (TypeError,ValueError,OverflowError):exact=False
    counter_match=(rebuilt["matched_cached_tokens"]==cached if rebuilt["status"]=="CONSISTENT_REPORTED" else True)
    gate_binding=(exact and counter_match and raw.get("cache_observation_gate_binding") is True
                  and raw.get("cache_observation_header_conflict") is False)
    result.update(cache_accounting_status=rebuilt["status"] if exact and counter_match else "CONTRADICTORY",
        cache_intent_status=rebuilt["cache_intent_status"] if exact else "UNKNOWN",
        prefill_processed_tokens=rebuilt["provider_prefill_processed_tokens"] if gate_binding and rebuilt["status"]=="CONSISTENT_REPORTED" else None,
        cache_observation_gate_binding=gate_binding,
        cache_accounting_contradictory=(off_positive or not exact or not counter_match
            or rebuilt["status"]=="CONTRADICTORY" or raw.get("cache_observation_header_conflict") is True))
    return result


def _metrics(raw, *, legacy=False):
    source = raw if legacy else raw.get("metrics")
    source = source if isinstance(source,dict) else {}
    p,c = integer(source.get("prompt_tokens"),positive=True),integer(source.get("output_tokens"),positive=True)
    reasoning=integer(source.get("reasoning_tokens"))
    cached=integer(source.get("cached_prompt_tokens"))
    inconsistent=((reasoning is not None and c is not None and reasoning>c)
                  or (cached is not None and p is not None and cached>p))
    if c is None or reasoning is not None and reasoning>c: reasoning=None
    if p is None or cached is not None and cached>p: cached=None
    cache_evidence=_cache_evidence(raw,legacy=legacy,p=p,c=c,cached=cached)
    inconsistent=inconsistent or cache_evidence["cache_accounting_contradictory"]
    pref,dec=duration(source.get("backend_prefill_ms")),duration(source.get("backend_decode_ms"))
    cache_evidence["prefill_processed_tokens_per_s"]=rate(cache_evidence["prefill_processed_tokens"],pref/1000 if pref is not None else None)
    wall=duration(raw.get("elapsed_s") if legacy else raw.get("generation_elapsed_s"))
    preflight_wall=duration(raw.get("preflight_elapsed_s")) if not legacy else None
    budget=integer(raw.get("fixed_profile_reasoning_budget_requested") if legacy else raw.get("reasoning_budget_requested"))
    reasoning_status=("NOT_REQUESTED" if budget is None else "NOT_OBSERVED" if reasoning is None
        else "REPORTED_OVER_REQUESTED_BOUND" if reasoning>budget
        else "REPORTED_ZERO_POSITIVE_REQUEST_NOT_EXERCISED" if budget>0 and reasoning==0
        else "REPORTED_WITHIN_REQUESTED_BOUND_NOT_PROOF")
    addition=raw.get("optimization_observation")
    # A report with explicit overrun is never promoted even if a previous
    # boolean/result was accidentally retained. Unknown is not zero.
    status=addition.get("status") if isinstance(addition,dict) else None
    valid_statuses=("CASE_OBSERVATION_COMPARABLE_NOT_ADOPTED","REPORTED_REASONING_OVERRUN",
        "INCOMPLETE_REASONING_OBSERVATION","INCOMPLETE_SPEED_OBSERVATION","CASE_NOT_QUALIFIED")
    evidence_overrun=(status=="REPORTED_REASONING_OVERRUN")
    return {"prompt_tokens":p,"output_tokens":c,"reasoning_tokens":reasoning,
            "cached_prompt_tokens":cached,"backend_prefill_ms":pref,"backend_decode_ms":dec,
            "generation_wall_s":wall,"preflight_wall_s":preflight_wall,
            "preflight_plus_generation_wall_s":preflight_wall+wall if preflight_wall is not None and wall is not None else None,
            "decode_tokens_per_s":rate(c,dec/1000 if dec is not None else None),
            "generation_wall_tokens_per_s":rate(c,wall),"reasoning_budget_requested":budget,
            "reasoning_observation_status":"REPORTED_OVER_REQUESTED_BOUND" if evidence_overrun else reasoning_status,
            "reasoning_application_verified":False,
            "optimization_observation_status":status if status in valid_statuses else "NOT_REPORTED",
            "provider_counter_inconsistent":inconsistent,**cache_evidence,"physical_kv_bytes":None,"ttft_ms":None}


def _requested(raw, model, *, legacy=False):
    # Bind every actual requested profile field supplied by the probe, not
    # arbitrary prompt/answer text or a user-controlled case label.
    if legacy:
        return {"model":model,"case":"fixed_percentage_chain_v1",
            "case_fixture_sha256":raw.get("case_fixture_sha256"),"profile":"legacy_ordinary_gate",
            "max_tokens":raw.get("fixed_profile_max_tokens"),
            "reasoning_budget_requested":raw.get("fixed_profile_reasoning_budget_requested")}
    fields=("candidate","case","case_fixture_sha256","profile_id","requested_settings",
            "thinking_requested","candidate_settings_sources","cache_prompt_requested","budget_mode",
            "reasoning_budget_requested","context_tokens","input_tokens","max_tokens","answer_reserve_tokens")
    return {"model":model,**{k:raw.get(k) for k in fields}}


def _request_complete(request, legacy):
    if legacy:return (integer(request.get("max_tokens"),positive=True) is not None
                      and integer(request.get("reasoning_budget_requested")) is not None)
    sampling=request.get("requested_settings"); sources=request.get("candidate_settings_sources")
    numeric=("temperature","top_p","min_p","top_k","seed","presence_penalty","frequency_penalty","repeat_penalty")
    if not isinstance(sampling,dict) or set(numeric)!=set(sampling) or not isinstance(sources,dict):return False
    if any(v is not None and (type(v) not in (int,float) or not math.isfinite(v)) for v in sampling.values()):return False
    if not all(isinstance(request.get(k),str) and request[k] for k in ("candidate","profile_id")):return False
    # The existing native probe produces a complete request/source map.
    # Equal malformed maps are not independent evidence of the same policy.
    if set(sources)!=set(numeric)|{"enable_thinking"}:return False
    selected={**sampling,"enable_thinking":request.get("thinking_requested")}
    for key,value in selected.items():
        source=sources[key]
        if source not in ("CALLER","OWNER_DEFAULT","AUTO_PLAN","UNSPECIFIED"):return False
        if (source=="UNSPECIFIED") != (value is None):return False
        if source=="AUTO_PLAN" and (key!="enable_thinking" or request.get("budget_mode")!="auto" or value is not True):return False
    model=request.get("model");candidate=request["candidate"]
    if not isinstance(model,str) or model not in PERSONAL_IDENTITIES:return False
    profile=next((p for p in BENCHMARK_CANDIDATES.get(model,()) if p["id"]==candidate),None)
    if candidate=="owner-defaults":profile={"id":"owner-defaults"}
    if profile is None or model=="dasd4b" and candidate not in ("official_direct","owner-defaults"):return False
    for key,value in profile.items():
        if key!="id" and (selected.get(key)!=value or sources.get(key)!="CALLER"):return False
    if request.get("thinking_requested") is not None and type(request["thinking_requested"]) is not bool:return False
    if request.get("cache_prompt_requested") is not None and type(request["cache_prompt_requested"]) is not bool:return False
    if request.get("budget_mode") not in ("auto","explicit"):return False
    ctx,inp,cap,reserve=(integer(request.get(k),positive=True) for k in ("context_tokens","input_tokens","max_tokens","answer_reserve_tokens"))
    if None in (ctx,inp,cap,reserve) or inp+cap+32>ctx or reserve>cap:return False
    budget=request.get("reasoning_budget_requested")
    if not ((budget is None and request["budget_mode"]=="explicit")
            or (type(budget) is int and 0<=budget<=cap-reserve)):return False
    # Reuse the same official request validator as the original producer;
    # do not treat a malformed but equal settings digest as equivalent.
    payload={k:v for k,v in sampling.items() if v is not None}
    if request["thinking_requested"] is not None:
        payload["chat_template_kwargs"]={"enable_thinking":request["thinking_requested"]}
    if request["cache_prompt_requested"] is not None:payload["cache_prompt"]=request["cache_prompt_requested"]
    if budget is not None:payload["reasoning_budget_tokens"]=budget
    # Preserve the producer's existing Qwen research/review roles. The
    # profile is a requested role label, not proof the backend applied it.
    purpose=("review" if model=="qwen38" and candidate.startswith("review_") else
             "research" if model=="qwen38" else "qualification")
    try:
        checked=validate_personal_inference_profile(model,purpose,payload,{"budget_mode":request["budget_mode"]})
    except (ValueError,TypeError,OverflowError):return False
    if request["profile_id"]!=checked["profile_id"]:return False
    if model=="dasd4b" and checked["profile_id"]!="personal/dasd4b/official-native-request/v1":return False
    return True


def _job(raw, model, job_id, *, legacy=False, exit_code=None):
    observed=_metrics(raw,legacy=legacy)
    request=_requested(raw,model,legacy=legacy)
    case=request["case"]
    # Reuse the exact existing fixed oracle/fixture hash; receipt quality is
    # not replaced by an assumed "HTTP200 means correct" or arbitrary rating.
    request_complete=_request_complete(request,legacy)
    oracle=(request_complete and fixed_case(case,request.get("case_fixture_sha256")) and
            raw.get("fixed_answer_check_pass") is True and not observed["provider_counter_inconsistent"]
            and observed["reasoning_observation_status"]!="REPORTED_OVER_REQUESTED_BOUND")
    if legacy:
        quality=(oracle and raw.get("probe")=="OLD_GATE_BASELINE"
            and raw.get("http_status")==200 and raw.get("generation_dispatch")=="HTTP_RESPONSE_RECEIVED"
            and raw.get("budget_not_clamped_observed") is True
            and raw.get("result")=="FIXED_CASE_PASS_OBSERVED_NOT_ISOLATED")
    else:
        p=integer(raw.get("input_tokens"),positive=True)
        cap=integer(raw.get("max_tokens"),positive=True)
        c=observed["output_tokens"]
        quality=(oracle and model in PERSONAL_IDENTITIES and raw.get("model")==model
            and (exit_code is None or type(exit_code) is int and exit_code==0)
            and raw.get("result")=="PROBE_CASE_PASS_NOT_FORMAL_ACCEPTANCE"
            and raw.get("generation_dispatch")=="HTTP_RECEIPT_OBSERVED"
            and raw.get("preflight_matches_generation") is True
            and p is not None and p==observed["prompt_tokens"]
            and cap is not None and c is not None and c<=cap)
    return {"job_id":job_id,"model":model,"requested_binding_sha256":digest(request),
            "weight_identity_status":"NOT_VERIFIED_BY_EVALUATOR","settings_application_status":"UNCONFIRMED_BY_EVALUATOR",
            "case_fixture_sha256":request.get("case_fixture_sha256"),
            "requested_binding_complete":request_complete,
            "quality_case_pass":bool(quality),"observed":observed}


def cpuset_observation(parent):
    # Live kernel evidence wins over asserted external resource metadata.
    # Missing historical fields are UNKNOWN, never invented or treated as
    # a contradictory physical observation.
    if not isinstance(parent,dict):return "CPUSET_UNKNOWN_NEEDS_OWNER_READBACK"
    values=[]
    for row in (parent.get("before"),parent.get("after")):
        value=row.get("cpuset_cpus_effective") if isinstance(row,dict) else None
        if value is not None and value!="0-7":return "CPUSET_READBACK_CONTRADICTS_FORMAL"
        values.append(value)
    return ("CPUSET_0_7_READBACK_NOT_OWNER_VERIFIED" if values==["0-7","0-7"]
        else "CPUSET_UNKNOWN_NEEDS_OWNER_READBACK")


def native_cpu_observation(raw):
    parent=raw.get("parent_resource_observation")
    if cpuset_observation(parent)=="CPUSET_READBACK_CONTRADICTS_FORMAL":
        return "NATIVE_CPU_READBACK_CONTRADICTS_FORMAL"
    if not isinstance(parent,dict):return "CPU_UNKNOWN_NEEDS_OWNER_READBACK"
    rows=[parent.get("before"),parent.get("after")]
    quotas=[]
    for row in rows:
        if not isinstance(row,dict) or row.get("cpu_max") is None:
            quotas.append(None);continue
        value=row["cpu_max"]
        parts=value.split() if isinstance(value,str) else []
        if len(parts)!=2 or any(not re.fullmatch(r"[0-9]{1,19}",part) for part in parts) or int(parts[1])<=0:
            return "NATIVE_CPU_READBACK_CONTRADICTS_FORMAL"
        quotas.append(int(parts[0])==8*int(parts[1]))
    if False in quotas:return "NATIVE_CPU_READBACK_CONTRADICTS_FORMAL"
    if quotas==[True,True]:return "NATIVE_CPU800_READBACK_NOT_OWNER_VERIFIED"
    return "CPU_UNKNOWN_NEEDS_OWNER_READBACK"


def _cpu(raw, kind):
    if kind=="LEGACY_ORDINARY":
        n=integer(raw.get("actual_parent_cpu_percent"),positive=True)
        return "LEGACY_CPU600_NOT_FORMAL" if n==600 else "LEGACY_REPORTED_CPU_NOT_FORMAL"
    if kind=="SMALL_COHORT" and raw.get("schema")==cohort_probe.SCHEMA:
        # Existing producer validates quota800; explicit contradictory live
        # CPU set evidence must not be overridden by an external binding.
        if cpuset_observation(raw.get("parent_observation"))=="CPUSET_READBACK_CONTRADICTS_FORMAL":
            return "COHORT_CPUSET_READBACK_CONTRADICTS_FORMAL"
        return "CPU800_COHORT_PROBE_ASSERTION_NOT_OWNER_VERIFIED"
    return native_cpu_observation(raw)


def _parent_delta(parent, published_field):
    if not isinstance(parent,dict):return None
    before,after=parent.get("before"),parent.get("after")
    if not isinstance(before,dict) or not isinstance(after,dict):return None
    first,last=integer(before.get("cpu_usage_usec")),integer(after.get("cpu_usage_usec"))
    reported=integer(parent.get(published_field))
    return reported if None not in (first,last,reported) and last>=first and reported==last-first else None


def _cohort_resource_readback(owner):
    if not isinstance(owner,dict) or cpuset_observation(owner)=="CPUSET_READBACK_CONTRADICTS_FORMAL":return False
    before,after=owner.get("before"),owner.get("after")
    for row in (before,after):
        if not isinstance(row,dict):return False
        active=row.get("active")
        if (not isinstance(active,dict) or set(active)!=set(PERSONAL_IDENTITIES)
                or any(type(v) is not int or v!=0 for v in active.values())
                or any(type(row.get(k)) is not int or row[k]!=0 for k in ("queued","inflight","swap_current"))
                or row.get("transitioning")!=[] or row.get("recovery_pending")!=[]
                or row.get("memory_high")!=34*GIB or row.get("memory_max")!=36*GIB
                or integer(row.get("memory_current")) is None or row["memory_current"]>=34*GIB
                or integer(row.get("oom_kill")) is None or integer(row.get("oom")) is None):
            return False
    return before["oom"]==after["oom"] and before["oom_kill"]==after["oom_kill"]


def summarize(raw):
    if not isinstance(raw,dict):raise ValueError("INVALID_PROBE_REPORT")
    if raw.get("schema")==cohort_probe.SCHEMA:
        kind="SMALL_COHORT"
        workload=raw.get("workload"); rows=raw.get("results")
        if not isinstance(workload,list) or not isinstance(rows,list) or len(workload)!=4:
            raise ValueError("INVALID_COHORT_WORKLOAD")
        expected=[(x.get("id"),x.get("model")) for x in workload if isinstance(x,dict)]
        if (len(expected)!=4 or any(not isinstance(a,str) or b not in cohort_probe.SMALL for a,b in expected)
                or len({a for a,b in expected})!=4 or {b for a,b in expected}!=set(cohort_probe.SMALL)
                or raw.get("duplicate_model") not in cohort_probe.SMALL
                or [b for a,b in expected].count(raw["duplicate_model"])!=2):
            raise ValueError("INVALID_COHORT_WORKLOAD")
        by_id={}
        for row in rows:
            if not isinstance(row,dict) or (row.get("job_id"),row.get("model")) not in expected or row["job_id"] in by_id:
                raise ValueError("INVALID_COHORT_RESULT_BINDING")
            if not isinstance(row.get("report"),dict):raise ValueError("INVALID_COHORT_RESULT_BINDING")
            by_id[row["job_id"]]=_job(row["report"],row["model"],row["job_id"],exit_code=row.get("exit_code"))
        # Ensure every job's actual case equals the producer's declared case.
        case=raw.get("case")
        if case not in cohort_probe.CASES:raise ValueError("INVALID_COHORT_CASE")
        case_sha=probe._probe_case(case)[3]
        jobs=[by_id[a] for a,b in expected if a in by_id]
        wall=duration(raw.get("batch_elapsed_s"))
        count=integer(raw.get("cohort"),positive=True)
        complete=(count in (1,2,3,4) and len(jobs)==4 and all(j["quality_case_pass"] and j["case_fixture_sha256"]==case_sha for j in jobs)
             and raw.get("quality_pass_count")==4 and raw.get("undispatched_job_ids")==[]
             and raw.get("violations")==[] and raw.get("result")=="COMPLETE_CASE_COMPARISON_NOT_FORMAL_ACCEPTANCE"
             and integer(raw.get("sample_count"),positive=True) is not None)
        expected_source=raw.get("expected_gate_source_sha256")
        residency=raw.get("resident_before")
        residency=sorted(residency) if isinstance(residency,list) and all(x in PERSONAL_IDENTITIES for x in residency) and len(residency)==len(set(residency)) else None
        fence=raw.get("owner_fence_receipt_sha256")
        owner=raw.get("parent_observation")
        resource_observed=_cohort_resource_readback(owner)
        complete=complete and resource_observed
        parent_cpu=_parent_delta(owner,"cpu_usage_usec_delta")
        # Amount is a shared-parent observation, not request attribution.
    elif raw.get("probe")=="OLD_GATE_BASELINE":
        kind="LEGACY_ORDINARY";count=1
        # Historical first MiMo ordinary probe omitted the role. Newer
        # ordinary probes provide explicit model_role; never relabel them MiMo.
        role=raw.get("model_role")
        if "model_role" not in raw:
            if (raw.get("source_sha256")!=HISTORICAL_MIMO_SOURCE
                    or "fixed_profile_max_tokens" not in raw or "fixed_profile_reasoning_budget_requested" not in raw):
                raise ValueError("UNKNOWN_LEGACY_MODEL_ROLE")
            role="mimo9b"
        if not isinstance(role,str) or role not in PERSONAL_IDENTITIES:
            raise ValueError("UNKNOWN_LEGACY_MODEL_ROLE")
        jobs=[_job(raw,role,"case-1",legacy=True)]
        jobs[0]["legacy_role_binding_status"]="EXPLICIT_MODEL_ROLE" if "model_role" in raw else "KNOWN_HISTORICAL_MIMO_PROBE_SOURCE"
        wall=duration(raw.get("elapsed_s"));complete=jobs[0]["quality_case_pass"]
        expected_source=raw.get("source_sha256");residency=fence=None
        resource_observed=False # prior ordinary observations cannot establish exclusive owner
        parent_cpu=_parent_delta(raw,"parent_cpu_usage_usec_delta")
    elif raw.get("model") in PERSONAL_IDENTITIES:
        kind="NATIVE_CASE";count=1
        jobs=[_job(raw,raw["model"],"case-1")]
        wall=jobs[0]["observed"]["generation_wall_s"];complete=jobs[0]["quality_case_pass"]
        expected_source=raw.get("source_sha256");residency=fence=None
        resource_observed=False # native report parent snapshots alone are not owner exclusion
        parent=raw.get("parent_resource_observation")
        parent_cpu=_parent_delta(parent,"parent_cpu_usage_usec_delta")
    else:
        raise ValueError("UNKNOWN_PROBE_REPORT")
    outputs=[j["observed"]["output_tokens"] for j in jobs]
    output=sum(outputs) if jobs and all(n is not None for n in outputs) else None
    if kind=="SMALL_COHORT" and raw.get("successful_output_tokens")!=output:complete=False
    return {"kind":kind,"cohort":count,"jobs":jobs,"quality_complete":bool(complete),
        "cpu_observation":_cpu(raw,kind),"cpuset_observation":cpuset_observation(raw.get("parent_observation") if kind=="SMALL_COHORT" else raw.get("parent_resource_observation")),"gate_source_sha256":expected_source if valid_hash(expected_source) else None,
        "owner_fence_receipt_sha256":fence if valid_hash(fence) else None,"resident_before":residency,
        "cohort_resource_readback_consistent":resource_observed,
        "observed_wall_s":wall,
        "wall_scope":"BATCH_INCLUDING_PREFLIGHT_ADMISSION" if kind=="SMALL_COHORT" else "GENERATION_HTTP_REQUEST_ONLY",
        "observed_output_tokens":output,"quality_gated_jobs_per_s":rate(len(jobs),wall) if complete else None,
        "quality_gated_output_tokens_per_s":rate(output,wall) if complete else None,
        "parent_cpu_usage_usec_delta":parent_cpu,"parent_cpu_attribution":"SHARED_PARENT_NOT_MODEL_SPECIFIC",
        "physical_kv_bytes":None,"formal_acceptance_claimed":False}


def owner_binding(binding, report_sha, summary):
    # Data equality only. A supplied sha/value is NOT independent verification;
    # actual receipt access/authority and verification occur outside this tool.
    if not isinstance(binding,dict) or binding.get("schema")!=BINDING_SCHEMA or binding.get("report_sha256")!=report_sha:
        return False
    if (not valid_hash(binding.get("owner_receipt_sha256")) or not valid_hash(binding.get("gate_source_sha256"))
            or not valid_hash(binding.get("initial_state_sha256")) or binding.get("owner_traffic_exclusion_verified") is not True):
        return False
    if summary["gate_source_sha256"] is not None and binding["gate_source_sha256"]!=summary["gate_source_sha256"]:return False
    if summary["kind"]=="SMALL_COHORT" and (not summary["cohort_resource_readback_consistent"]
            or not valid_hash(summary["owner_fence_receipt_sha256"])
            or binding.get("owner_fence_receipt_sha256")!=summary["owner_fence_receipt_sha256"]):return False
    if (summary["kind"]=="LEGACY_ORDINARY" or summary["cpu_observation"]=="NATIVE_CPU_READBACK_CONTRADICTS_FORMAL"
            or summary.get("cpuset_observation")=="CPUSET_READBACK_CONTRADICTS_FORMAL"):return False
    # Actual CPU600 ordinary/native contradiction is never overridden by
    # an asserted external CPU800 owner binding.
    resources=binding.get("resource")
    if not isinstance(resources,dict) or set(resources)!={"parent_cpu_percent","cpu_set","mimo_cpu_percent","memory_high","memory_max","zero_oom_kill_swap_verified"}:return False
    for k,want in (("parent_cpu_percent",800),("mimo_cpu_percent",600),("memory_high",34*GIB),("memory_max",36*GIB)):
        if type(resources[k]) is not int or resources[k]!=want:return False
    if resources["cpu_set"]!="0-7" or resources["zero_oom_kill_swap_verified"] is not True:return False
    models=binding.get("models")
    if not isinstance(models,dict) or set(models)!={j["model"] for j in summary["jobs"]}:return False
    return all(isinstance(row,dict) and set(row)==set(RUNTIME_FIELDS) and all(valid_hash(row[k]) for k in RUNTIME_FIELDS) for row in models.values())


def evaluate(left,right,*,left_binding=None,right_binding=None,left_report_sha=None,right_report_sha=None):
    a,b=summarize(left),summarize(right)
    sha_a=left_report_sha or digest(left);sha_b=right_report_sha or digest(right)
    requests_match=(a["kind"]==b["kind"] and len(a["jobs"])==len(b["jobs"]) and
       bool(a["jobs"]) and all(j["requested_binding_complete"] for j in a["jobs"]+b["jobs"])
       and [(j["job_id"],j["requested_binding_sha256"]) for j in a["jobs"]]==
       [(j["job_id"],j["requested_binding_sha256"]) for j in b["jobs"]])
    reasons=[]
    if sha_a==sha_b:reasons.append("SAME_REPORT_NOT_INDEPENDENT_OBSERVATIONS")
    if not requests_match:reasons.append("REQUESTED_FIXTURE_MODEL_OR_SETTINGS_MISMATCH")
    if not a["quality_complete"] or not b["quality_complete"]:reasons.append("FIXED_CASE_QUALITY_OR_COMPLETION_UNQUALIFIED")
    if a["kind"]=="SMALL_COHORT" and b["kind"]=="SMALL_COHORT":
        if (a["gate_source_sha256"] is None or a["gate_source_sha256"]!=b["gate_source_sha256"]
                or a["resident_before"] is None or a["resident_before"]!=b["resident_before"]):
            reasons.append("COHORT_SOURCE_OR_INITIAL_RESIDENCY_MISMATCH")
    if a["kind"]=="LEGACY_ORDINARY" or b["kind"]=="LEGACY_ORDINARY":reasons.append("LEGACY_ORDINARY_NOT_FORMAL_CPU800_EXCLUSIVE")
    if not owner_binding(left_binding,sha_a,a) or not owner_binding(right_binding,sha_b,b):
        reasons.append("INDEPENDENT_OWNER_BINDINGS_REQUIRED")
    else:
        # Native single-case reports may not embed the Gate source. The
        # independently bound owner sources must still agree for an ordinary
        # repeat comparison; revision changes belong to the declared
        # gate_source ablation, not an implicit same-condition ratio.
        if a["kind"]==b["kind"]=="NATIVE_CASE" and left_binding["gate_source_sha256"]!=right_binding["gate_source_sha256"]:
            reasons.append("GATE_SOURCE_MISMATCH_REQUIRES_DECLARED_ABLATION")
        if (left_binding["models"]!=right_binding["models"] or left_binding["resource"]!=right_binding["resource"]
              or left_binding["initial_state_sha256"]!=right_binding["initial_state_sha256"]):
            reasons.append("WEIGHT_BUILD_TEMPLATE_EFFECTIVE_SETTINGS_OR_INITIAL_STATE_MISMATCH")
    if a["quality_gated_jobs_per_s"] is None or b["quality_gated_jobs_per_s"] is None:reasons.append("COMPLETE_QUALITY_WALL_TIME_REQUIRED")
    comparable=not reasons
    def ratio(key):
        x,y=a[key],b[key]
        return rate(y,x) if comparable and duration(x) is not None and duration(y) is not None else None
    return {"schema":SCHEMA,"left_report_sha256":sha_a,"right_report_sha256":sha_b,
            "requested_workload_match":bool(requests_match),"left":a,"right":b,
            "comparison":{"status":"CONDITIONAL_OWNER_BINDINGS_MATCHED" if comparable else "NOT_COMPARABLE",
                          "reasons":reasons,"jobs_per_s_ratio":ratio("quality_gated_jobs_per_s"),
                          "output_tokens_per_s_ratio":ratio("quality_gated_output_tokens_per_s"),
                          "ratio_direction":"RIGHT_OVER_LEFT","performance_adopted":False,
                          "reasoning_application_verified":False,
                          "axis":("SMALL_COHORT_LIMIT" if a["cohort"]!=b["cohort"] else "REPEAT_SAME_COHORT")
                                 if a["kind"]==b["kind"]=="SMALL_COHORT" else "NATIVE_CASE_RUN"},
            "physical_evidence_independently_verified":False,"formal_acceptance_claimed":False}


def load_json(path):
    with Path(path).open("rb") as f:raw=f.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES:raise ValueError("REPORT_TOO_LARGE")
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left");parser.add_argument("right")
    parser.add_argument("--left-owner-binding");parser.add_argument("--right-owner-binding")
    args=parser.parse_args()
    try:
        left,ls=load_json(args.left);right,rs=load_json(args.right)
        lb=load_json(args.left_owner_binding)[0] if args.left_owner_binding else None
        rb=load_json(args.right_owner_binding)[0] if args.right_owner_binding else None
        value=evaluate(left,right,left_binding=lb,right_binding=rb,left_report_sha=ls,right_report_sha=rs)
    except (OSError,ValueError,KeyError,TypeError,OverflowError):
        print(json.dumps({"schema":SCHEMA,"result":"INVALID_REPORT_OR_BINDING","formal_acceptance_claimed":False}))
        return 2
    print(json.dumps(value,sort_keys=True,allow_nan=False));return 0


if __name__=="__main__":raise SystemExit(main())
