#!/usr/bin/env python3
"""Explicit single-native-case controlled comparison of one declared factor.

Separate from same-condition mode; does not authenticate external owner data,
dispatch, configure models, select winners or substitute for formal tests.
"""
import argparse
import copy
import json
import math
import re
from scripts import evaluate_personal_probe_comparison as same
from runtime.personal_inference_profile import BENCHMARK_CANDIDATES, validate_personal_inference_profile

SCHEMA="gace.ai-core.personal-probe-ablation/v1"
OWNER_SCHEMA="gace.ai-core.owner-physical-ablation-evidence/v1"
SAMPLING=("temperature","top_p","min_p","top_k","seed","presence_penalty","frequency_penalty","repeat_penalty")
# A factor enumerates permitted (requested, effective, execution) fields. A
# pair is ONE declared joint factor, not evidence of each member's causal effect.
FACTORS={
    "budget_pair":(("max_tokens","reasoning_budget_requested"),("max_tokens","reasoning_budget_tokens"),()),
    "output_budget":(("max_tokens",),("max_tokens",),()),
    "reasoning_budget":(("reasoning_budget_requested",),("reasoning_budget_tokens",),()),
    "cache_prompt":(("cache_prompt_requested",),("cache_prompt",),()),
    "context_tokens":(("context_tokens",),(),("context_tokens",)),
    "threads":((),(),("threads",)),
    "threads_pair":((),(),("threads","threads_batch")),
    "kv_cache_types":((),(),("cache_type_k","cache_type_v")),
    "cache_ram_mib":((),(),("cache_ram_mib",)),
    "gate_source":((),(),()),
    **{"sampling."+k:(("requested_settings."+k,),("sampling."+k,),()) for k in SAMPLING},
}
EFFECTIVE_FIELDS={"max_tokens","reasoning_budget_tokens","answer_reserve_tokens","cache_prompt",
                  "thinking_enabled","sampling","other_effective_settings_sha256"}
EXECUTION_FIELDS={"context_tokens","threads","threads_batch","cache_type_k","cache_type_v",
                  "cache_ram_mib","parallel_slots","other_execution_settings_sha256"}


def number(v):
    return type(v) in (int,float) and math.isfinite(v)


def exact(a,b):
    # JSON types, as well as values, are bound; bool/int and float/int
    # cannot silently compare equal at a control/identity boundary.
    return same.digest(a)==same.digest(b)


def value(obj,path):
    for key in path.split("."):
        if not isinstance(obj,dict) or key not in obj:raise ValueError("ABLATION_FIELD_MISSING")
        obj=obj[key]
    return obj


def projection(obj,paths):
    vals=[value(obj,p) for p in paths]
    return vals[0] if len(vals)==1 else vals


def without(obj,paths):
    result=copy.deepcopy(obj)
    for field in paths:
        parts=field.split(".");target=result
        for key in parts[:-1]:target=target[key]
        del target[parts[-1]]
    return result


def _declaration_value(factor, v):
    if factor=="gate_source":return same.valid_hash(v)
    if factor=="cache_prompt":return type(v) is bool
    if factor=="kv_cache_types":
        return isinstance(v,list) and len(v)==2 and all(isinstance(x,str) and re.fullmatch(r"[a-z0-9_]{1,16}",x) for x in v)
    if factor in ("budget_pair","threads_pair"):
        return isinstance(v,list) and len(v)==2 and all(same.integer(x,positive=True) is not None for x in v)
    if factor=="cache_ram_mib":return same.integer(v) is not None
    if factor in ("output_budget","reasoning_budget","context_tokens","threads"):return same.integer(v,positive=True) is not None
    if factor in ("sampling.seed","sampling.top_k"):return type(v) is int
    return factor.startswith("sampling.") and number(v)


def _effective_matches(request,effective,execution):
    if not isinstance(effective,dict) or set(effective)!=EFFECTIVE_FIELDS:return False
    if not isinstance(execution,dict) or set(execution)!=EXECUTION_FIELDS:return False
    if not same.valid_hash(effective["other_effective_settings_sha256"]) or not same.valid_hash(execution["other_execution_settings_sha256"]):return False
    sampling=effective["sampling"]
    if not isinstance(sampling,dict) or set(sampling)!=set(SAMPLING) or not all(number(v) for v in sampling.values()):return False
    if type(sampling["seed"]) is not int or type(sampling["top_k"]) is not int:return False
    for name in ("max_tokens","answer_reserve_tokens"):
        if type(effective[name]) is not int or not exact(effective[name],request[name]):return False
    budget=effective["reasoning_budget_tokens"]
    requested=request["reasoning_budget_requested"]
    if requested is not None:
        if type(budget) is not int or budget!=requested:return False
    elif budget!="NOT_REQUESTED":return False
    for rk,ek in (("cache_prompt_requested","cache_prompt"),("thinking_requested","thinking_enabled")):
        if type(effective[ek]) is not bool or request[rk] is not None and not exact(effective[ek],request[rk]):return False
    for key,requested in request["requested_settings"].items():
        if requested is not None and not exact(sampling[key],requested):return False
    if (type(execution["context_tokens"]) is not int or execution["context_tokens"]!=request["context_tokens"]
        or any(same.integer(execution[k],positive=True) is None for k in ("threads","threads_batch"))
        or same.integer(execution["cache_ram_mib"]) is None or type(execution["parallel_slots"]) is not int
        or execution["parallel_slots"]!=1):return False
    if not all(isinstance(execution[k],str) and re.fullmatch(r"[a-z0-9_]{1,16}",execution[k]) for k in ("cache_type_k","cache_type_v")):return False
    # Same existing model-profile bound checks for the independently
    # observed values, including defaults the request left unspecified.
    payload={**sampling,"cache_prompt":effective["cache_prompt"],
             "chat_template_kwargs":{"enable_thinking":effective["thinking_enabled"]}}
    if type(budget) is int:payload["reasoning_budget_tokens"]=budget
    try:validate_personal_inference_profile(request["model"],"qualification",payload,{"budget_mode":"explicit"})
    except (ValueError,TypeError,OverflowError):return False
    return True


def _owner_maps(evidence,sha,summary,request,factor):
    if not isinstance(evidence,dict) or evidence.get("schema")!=OWNER_SCHEMA:return None
    if (evidence.get("factor")!=factor or evidence.get("externally_observed_factor_application") is not True
            or not same.valid_hash(evidence.get("parameter_receipt_sha256"))):return None
    owner=evidence.get("owner")
    if not same.owner_binding(owner,sha,summary):return None
    effective,execution=evidence.get("effective_settings"),evidence.get("execution_settings")
    if not _effective_matches(request,effective,execution):return None
    model=request["model"];bound=owner["models"][model]
    if bound["effective_settings_sha256"]!=same.digest(effective) or bound["execution_settings_sha256"]!=same.digest(execution):return None
    return owner,effective,execution


def _formal_parent(raw):
    # The report must itself contain noncontradictory formal CPU800
    # snapshots; owner binding cannot override a known CPU600 ordinary run.
    if same.native_cpu_observation(raw)!="NATIVE_CPU800_READBACK_NOT_OWNER_VERIFIED":return False
    parent=raw.get("parent_resource_observation")
    first,last=parent["before"],parent["after"]
    for row in (first,last):
        if (row.get("memory_high_bytes")!=34*same.GIB or row.get("memory_max_bytes")!=36*same.GIB
            or same.integer(row.get("memory_current_bytes")) is None or row["memory_current_bytes"]>=34*same.GIB
            or same.integer(row.get("oom_kill")) is None):return False
    return first["oom_kill"]==last["oom_kill"]


def _factor_observation(factor,summary):
    obs=summary["jobs"][0]["observed"]
    if factor in ("budget_pair","reasoning_budget"):
        requested=obs["reasoning_budget_requested"];reported=obs["reasoning_tokens"]
        return (type(requested) is int and requested>0 and type(reported) is int and
                0<reported<=requested and obs["reasoning_observation_status"]=="REPORTED_WITHIN_REQUESTED_BOUND_NOT_PROOF")
    if factor in ("cache_prompt","cache_ram_mib"):
        return (obs["cache_observation_gate_binding"] is True and obs["cache_accounting_status"]=="CONSISTENT_REPORTED"
                and type(obs["prefill_processed_tokens"]) is int and obs["prefill_processed_tokens"]>0
                and obs["cached_prompt_tokens"] is not None)
    if factor=="kv_cache_types":return obs["decode_tokens_per_s"] is not None
    return True


def evaluate(left,right,*,factor,left_values,right_values,left_evidence=None,right_evidence=None,
             left_report_sha=None,right_report_sha=None):
    a,b=same.summarize(left),same.summarize(right)
    sha_a=left_report_sha or same.digest(left);sha_b=right_report_sha or same.digest(right)
    reasons=[]
    request_match=False; owner_match=False
    axis_observed=False
    declared=(factor in FACTORS and _declaration_value(factor,left_values) and _declaration_value(factor,right_values))
    if factor not in FACTORS:
        reasons.append("UNSUPPORTED_FACTOR_FORMAL_CPU_CONTRACT_UNCHANGED")
    elif not declared:reasons.append("DECLARED_FACTOR_VALUES_INVALID")
    if a["kind"]!="NATIVE_CASE" or b["kind"]!="NATIVE_CASE":
        reasons.append("NATIVE_SINGLE_CASE_REQUIRED_LEGACY_OR_COHORT_NOT_ACCEPTED")
    if sha_a==sha_b:reasons.append("SAME_REPORT_NOT_INDEPENDENT_OBSERVATIONS")
    if not a["quality_complete"] or not b["quality_complete"]:reasons.append("FIXED_CASE_QUALITY_OR_COMPLETION_UNQUALIFIED")
    if a["quality_gated_jobs_per_s"] is None or b["quality_gated_jobs_per_s"] is None:reasons.append("COMPLETE_QUALITY_WALL_TIME_REQUIRED")
    if a["kind"]=="NATIVE_CASE" and b["kind"]=="NATIVE_CASE":
        if not _formal_parent(left) or not _formal_parent(right):
            reasons.append("FORMAL_CPU800_PARENT_READBACK_REQUIRED")
    if declared and a["kind"]==b["kind"]=="NATIVE_CASE":
        q,r=(same._requested(raw,raw["model"]) for raw in (left,right))
        rq,ef,ex=FACTORS[factor]
        if exact(left_values,right_values):
            reasons.append("DECLARED_FACTOR_MUST_CHANGE")
        try:
            # Preset labels may vary only for a real single sampling knob
            # change, both known preset IDs for the same model and same role
            # profile. All other request and settings-source data match.
            rq_compare=rq
            if factor.startswith("sampling.") and q["candidate"]!=r["candidate"]:
                known={x["id"] for x in BENCHMARK_CANDIDATES.get(q["model"],())}|{"owner-defaults"}
                if q["candidate"] in known and r["candidate"] in known:rq_compare=(*rq,"candidate")
            request_match=(same._request_complete(q,False) and same._request_complete(r,False)
                and exact(without(q,rq_compare),without(r,rq_compare))
                and (not rq or exact(projection(q,rq),left_values) and exact(projection(r,rq),right_values)))
            if not request_match:reasons.append("UNDECLARED_REQUEST_OR_FIXTURE_CHANGE")
            if factor in ("budget_pair","output_budget","reasoning_budget") and (q["budget_mode"]!="explicit" or r["budget_mode"]!="explicit"):
                reasons.append("EXPLICIT_BUDGET_FACTOR_REQUIRED")
            if factor in ("budget_pair","threads_pair") and any(exact(x,y) for x,y in zip(left_values,right_values)):
                reasons.append("PAIRED_FACTOR_REQUIRES_BOTH_DECLARED_VALUES_CHANGED")
            x=_owner_maps(left_evidence,sha_a,a,q,factor);y=_owner_maps(right_evidence,sha_b,b,r,factor)
            if x is None or y is None:
                reasons.append("INDEPENDENT_STRUCTURED_OWNER_FACTOR_EVIDENCE_REQUIRED")
            else:
                ox,fx,exx=x;oy,fy,exy=y
                mx=ox["models"][q["model"]];my=oy["models"][r["model"]]
                immutable=("weight_sha256","backend_image_sha256","template_sha256")
                owner_match=(q["model"]==r["model"] and all(exact(mx[k],my[k]) for k in immutable)
                    and exact(ox["resource"],oy["resource"]) and exact(ox["initial_state_sha256"],oy["initial_state_sha256"])
                    and (factor=="gate_source" or exact(ox["gate_source_sha256"],oy["gate_source_sha256"]))
                    and exact(without(fx,ef),without(fy,ef)) and exact(without(exx,ex),without(exy,ex)))
                if not owner_match:reasons.append("UNDECLARED_OWNER_WEIGHT_RUNTIME_SETTINGS_OR_STATE_CHANGE")
                if factor=="gate_source":
                    observed=(ox["gate_source_sha256"],oy["gate_source_sha256"])
                elif ef:observed=(projection(fx,ef),projection(fy,ef))
                else:observed=(projection(exx,ex),projection(exy,ex))
                axis_observed=(exact(observed[0],left_values) and exact(observed[1],right_values) and not exact(*observed))
                if not axis_observed:reasons.append("DECLARED_FACTOR_NOT_MATCHED_BY_OBSERVED_OWNER_VALUES")
            if not _factor_observation(factor,a) or not _factor_observation(factor,b):
                reasons.append("FACTOR_RELEVANT_PROVIDER_OBSERVATION_REQUIRED")
            if factor=="cache_prompt":
                # Both arms must actually exercise the stated cache control
                # under matched input counts; cold ON=0 is not a cache win.
                off,on=(a,b) if left_values is False else (b,a)
                off_obs,on_obs=off["jobs"][0]["observed"],on["jobs"][0]["observed"]
                if not (off_obs["cache_intent_status"]=="OFF_ZERO_REPORTED" and off_obs["cached_prompt_tokens"]==0
                    and on_obs["cache_intent_status"]=="ON_REUSE_REPORTED" and type(on_obs["cached_prompt_tokens"]) is int
                    and on_obs["cached_prompt_tokens"]>0):
                    reasons.append("CACHE_OFF_ZERO_AND_ON_POSITIVE_OBSERVATION_REQUIRED")
            if factor=="cache_ram_mib" and not any((j["observed"]["cached_prompt_tokens"] or 0)>0 for j in a["jobs"]+b["jobs"]):
                reasons.append("FACTOR_RELEVANT_PROVIDER_OBSERVATION_REQUIRED")
        except (TypeError,ValueError,KeyError,OverflowError):
            reasons.append("ABLATION_INPUT_OR_BINDING_INVALID")
    comparable=not reasons
    def ratio(key):
        x,y=a[key],b[key]
        return same.rate(y,x) if comparable and same.duration(x) is not None and same.duration(y) is not None else None
    # Whole-source factor compares revision only, not causal effect of a
    # particular internal subfeature. Pair factors no member-wise attribution.
    decode_a=a["jobs"][0]["observed"]["decode_tokens_per_s"] if len(a["jobs"])==1 else None
    decode_b=b["jobs"][0]["observed"]["decode_tokens_per_s"] if len(b["jobs"])==1 else None
    decode_ratio=same.rate(decode_b,decode_a) if comparable and same.duration(decode_a) and same.duration(decode_b) else None
    obs_a=a["jobs"][0]["observed"] if len(a["jobs"])==1 else {}
    obs_b=b["jobs"][0]["observed"] if len(b["jobs"])==1 else {}
    proc_a,proc_b=obs_a.get("prefill_processed_tokens"),obs_b.get("prefill_processed_tokens")
    pre_a,pre_b=obs_a.get("backend_prefill_ms"),obs_b.get("backend_prefill_ms")
    prefill_bound=comparable and type(proc_a) is int and type(proc_b) is int
    prefill_time_ratio=same.rate(pre_b,pre_a) if prefill_bound and same.duration(pre_a) is not None and same.duration(pre_b) is not None else None
    total_a,total_b=obs_a.get("preflight_plus_generation_wall_s"),obs_b.get("preflight_plus_generation_wall_s")
    total_time_ratio=same.rate(total_b,total_a) if comparable and same.duration(total_a) is not None and same.duration(total_b) is not None else None
    return {"schema":SCHEMA,"factor":factor if factor in FACTORS else "UNSUPPORTED",
        "declared_left_values":left_values if declared else None,"declared_right_values":right_values if declared else None,
        "left_report_sha256":sha_a,"right_report_sha256":sha_b,"left":a,"right":b,
        "nonvaried_requested_binding_match":request_match,"nonvaried_owner_binding_match":owner_match,
        "external_factor_values_match":axis_observed,
        "comparison":{"status":"CONDITIONAL_OWNER_ABLATION_BINDINGS_MATCHED" if comparable else "NOT_COMPARABLE",
            "reasons":reasons,"jobs_per_s_ratio":ratio("quality_gated_jobs_per_s"),
            "output_tokens_per_s_ratio":ratio("quality_gated_output_tokens_per_s"),
            "provider_decode_tokens_per_s_ratio":decode_ratio,
            "provider_prefill_time_ratio":prefill_time_ratio,
            "preflight_plus_generation_time_ratio":total_time_ratio,
            "prefill_processed_tokens_delta_right_minus_left":proc_b-proc_a if prefill_bound else None,
            "ratio_direction":"RIGHT_OVER_LEFT","performance_adopted":False,
            "reasoning_application_verified":False,"causal_effect_of_individual_change_proven":False},
        "physical_evidence_independently_verified":False,"formal_acceptance_claimed":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("left");p.add_argument("right");p.add_argument("--factor",required=True,choices=tuple(FACTORS))
    p.add_argument("--left-values",required=True,help="JSON scalar, or ordered JSON pair for paired factor")
    p.add_argument("--right-values",required=True)
    p.add_argument("--left-owner-evidence");p.add_argument("--right-owner-evidence")
    args=p.parse_args()
    try:
        l,ls=same.load_json(args.left);r,rs=same.load_json(args.right)
        le=same.load_json(args.left_owner_evidence)[0] if args.left_owner_evidence else None
        re=same.load_json(args.right_owner_evidence)[0] if args.right_owner_evidence else None
        result=evaluate(l,r,factor=args.factor,left_values=json.loads(args.left_values),right_values=json.loads(args.right_values),
            left_evidence=le,right_evidence=re,left_report_sha=ls,right_report_sha=rs)
    except (OSError,ValueError,KeyError,TypeError,OverflowError):
        print(json.dumps({"schema":SCHEMA,"result":"INVALID_REPORT_OR_BINDING","formal_acceptance_claimed":False}));return 2
    print(json.dumps(result,sort_keys=True,allow_nan=False));return 0


if __name__=="__main__":raise SystemExit(main())
