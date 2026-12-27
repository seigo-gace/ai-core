#!/usr/bin/env python3
"""Finite, owner-authorized small-model comparison, not a production scheduler.

Uses the existing authenticated Gate case probe. No model launch, configuration
change, retry, new listener, credential output, or result-content logging.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import threading
import time

from scripts import host_uds_inference_probe as probe
from runtime.personal_inference_profile import PERSONAL_IDENTITIES

SMALL = ("qwen38", "deepseek4b", "dasd4b")
PROFILES = {"qwen38":"research_candidate", "deepseek4b":"design_candidate_low", "dasd4b":"official_direct"}
CASES = tuple(c for c in probe.PERSONAL_PROBE_CASES if c != "fixed_independent_cove_v1")
SCHEMA = "gace.ai-core.small-concurrency-probe/v1"
AUTH = "AI_CORE_SMALL_CONCURRENCY_PROBE_AUTHORIZED"
HEX = re.compile("[0-9a-f]{64}\\Z")
GEN = "/v1/chat/completions"
PRE = GEN + "/input_tokens"


def _num(value):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,19}", value):
        return int(value)
    return None


def _finite(value):
    return type(value) in (float,int) and value >= 0 and value < float("inf")


def _bounded_counter_delta(a, b):
    return b-a if type(a) is int and type(b) is int and 0 <= a <= b else None


def _base(model):
    return "http://127.0.0.1:" + str(PERSONAL_IDENTITIES[model][1])


def _get(call, model, path):
    status, _, obj = call(_base(model), path, timeout=8)
    if status != 200 or not isinstance(obj,dict):
        raise ValueError("OWNER_READBACK_UNAVAILABLE")
    return obj


def resource_sample(obj):
    active = obj.get("active")
    if (not isinstance(active,dict) or set(active) != set(PERSONAL_IDENTITIES)
            or not all(type(v) is int and 0 <= v <= 1 for v in active.values())):
        raise ValueError("OWNER_ACTIVE_UNVERIFIED")
    mem, events, cpu = obj.get("memory"), obj.get("memory_events"), obj.get("cpu_stat")
    if not all(isinstance(x,dict) for x in (mem,events,cpu)):
        raise ValueError("OWNER_RESOURCES_UNVERIFIED")
    transition, orphan = obj.get("transitioning"), obj.get("recovery_pending")
    queued, inflight = obj.get("queued"), obj.get("admission_inflight")
    if (not isinstance(transition,list) or not isinstance(orphan,list)
            or not set(transition+orphan) <= set(PERSONAL_IDENTITIES)
            or type(queued) is not int or queued < 0 or type(inflight) is not int or inflight < 0):
        raise ValueError("OWNER_QUEUE_UNVERIFIED")
    values = dict(active=active.copy(), queued=queued, inflight=inflight,
                  cpuset_cpus_effective=obj.get("cpuset_cpus_effective"),
                  transitioning=transition.copy(), recovery_pending=orphan.copy(),
                  memory_current=_num(mem.get("memory.current")),
                  memory_high=_num(mem.get("memory.high")), memory_max=_num(mem.get("memory.max")),
                  swap_current=_num(mem.get("memory.swap.current")), oom_kill=_num(events.get("oom_kill")),
                  oom=_num(events.get("oom")), memory_max_events=_num(events.get("max")),
                  memory_high_events=_num(events.get("high")),
                  cpu_usage_usec=_num(cpu.get("usage_usec")),
                  cpu_throttled_usec=_num(cpu.get("throttled_usec")),
                  cpu_nr_throttled=_num(cpu.get("nr_throttled")))
    return values


def _resources_valid(obj, cohort):
    sample = resource_sample(obj)
    cpu = obj.get("cpu_max")
    parts = cpu.split() if isinstance(cpu,str) else []
    if (len(parts) != 2 or not all(p.isdecimal() for p in parts) or int(parts[1]) <= 0
            or int(parts[0]) != 8*int(parts[1])
            or obj.get("cpuset_cpus_effective") != "0-7"
            or obj.get("shared_parent_profile") != "contabo-personal-8c-v1"
            or obj.get("personal_model_resource_profile") is not True
            or obj.get("parent_cpu_shared") is not True
            or type(obj.get("max_active")) is not int or obj["max_active"] != cohort
            or type(obj.get("small_model_benchmark_max_requests")) is not int
            or obj["small_model_benchmark_max_requests"] != cohort
            or obj.get("small_model_distinct_active_ceiling") != min(3,cohort)
            or sample["memory_high"] != 34*1024**3 or sample["memory_max"] != 36*1024**3
            or sample["memory_current"] is None or sample["memory_current"] >= sample["memory_high"]
            or sample["swap_current"] != 0 or sample["oom_kill"] is None or sample["oom"] is None):
        raise ValueError("OWNER_CPU8_BENCHMARK_POLICY_UNVERIFIED")
    return sample


def _idle(sample):
    return not (any(sample["active"].values()) or sample["queued"] or sample["inflight"]
                or sample["transitioning"] or sample["recovery_pending"])


def _admit_snapshot(call, cohort, expected_sha):
    for model in PERSONAL_IDENTITIES:
        obj = _get(call, model, "/internal/source/status")
        if obj.get("source_sha256") != expected_sha or obj.get("gate_model") != model:
            raise ValueError("GATE_SOURCE_MISMATCH")
    obj = _get(call, SMALL[0], "/internal/resources/status")
    sample = _resources_valid(obj,cohort)
    handoff = _get(call,SMALL[0],"/internal/handoff/status")
    if not _idle(sample) or handoff.get("handoff") is not None or handoff.get("recovery_pending") != []:
        raise ValueError("OWNER_NOT_IDLE")
    if handoff.get("active") != sample["active"]:
        raise ValueError("OWNER_STATE_CHANGED")
    if not isinstance(handoff.get("resident"),list) or not set(handoff["resident"]) <= set(PERSONAL_IDENTITIES):
        raise ValueError("OWNER_RESIDENCY_UNVERIFIED")
    return sample, sorted(handoff["resident"])


def _worker_report(job, case, call, spans, lock, barrier):
    model = job["model"]
    result = {}
    def record(**fields):
        result.update(fields)
    def transport(base,path,*,body=None,timeout=12):
        if path not in (PRE,GEN):
            return call(base,path,body=body,timeout=timeout)
        now=time.monotonic_ns()
        with lock:
            event = {"job":job["id"],"model":model,"kind":path,"start_ns":now,"end_ns":None}
            spans.append(event)
        try:
            return call(base,path,body=body,timeout=timeout)
        finally:
            with lock:
                event["end_ns"]=time.monotonic_ns()
    barrier.wait(timeout=10)
    start=time.monotonic_ns()
    code=probe.personal_main([model,"--personal-native",PROFILES[model],"--case",case,
        "--max-tokens","1536","--answer-reserve","320","--reasoning-tokens","640","--cache-prompt","off"],
        call_fn=transport,emit_fn=record)
    end=time.monotonic_ns()
    metrics=result.get("metrics",{})
    tokens=metrics.get("output_tokens")
    decode=metrics.get("backend_decode_ms")
    speed=tokens*1000/decode if type(tokens) is int and tokens>0 and _finite(decode) and decode>0 else None
    # Existing probe's report is already bounded and content-free.
    # Shared parent snapshots per job overlap; do not sum them.
    result.pop("parent_resource_observation",None)
    return {"job_id":job["id"],"model":model,"elapsed_s":(end-start)/1e9,
            "exit_code":code,"decode_tokens_per_s":speed,"report":result}


def overlap_observation(samples, spans):
    max_active=0
    max_attributed=0
    admitted=set()
    ambiguity=False
    for sample in samples:
        active=sample["sample"]["active"]
        max_active=max(max_active,sum(active[m] for m in SMALL))
        matched=[]
        for model in SMALL:
            if not active[model]:
                continue
            candidates=[x for x in spans if x["model"]==model
                        and x["start_ns"] <= sample["end_ns"]
                        and (x["end_ns"] is None or x["end_ns"] >= sample["start_ns"])]
            # A GET snapshot lies somewhere between request start/end. Only
            # attribute a single generation whose full observed interval
            # encloses this sample, no overlapping preflight or duplicate.
            if len(candidates)==1:
                x=candidates[0]
                if x["kind"]==GEN and x["start_ns"]<=sample["start_ns"] and x["end_ns"] is not None and x["end_ns"]>=sample["end_ns"]:
                    matched.append(x["job"])
                    admitted.add(x["job"])
            elif len(candidates)>1:
                ambiguity=True
        max_attributed=max(max_attributed,len(matched))
    return {"observed_owner_active_max":max_active if samples else None,
            "observed_unambiguous_generation_overlap_max":max_attributed if samples else None,
            "observed_generation_job_ids":sorted(admitted),
            "same_model_or_phase_ambiguity":ambiguity,
            "four_distinct_physical_models":False,"four_model_physical_overlap_claimed":False,
            "attribution":"SAMPLED_OWNER_ACTIVE_AND_ENCLOSING_UNAMBIGUOUS_GENERATION_HTTP_INTERVALS_NOT_EXCLUSIVE_PROOF"}


def run_cohort(cohort, case, duplicate, expected_source_sha, owner_fence_receipt_sha,
               *, call_fn=None, poll_s=0.25, sample_limit=4096):
    if (type(cohort) is not int or not 1<=cohort<=4 or case not in CASES or duplicate not in SMALL
            or not isinstance(expected_source_sha,str) or not HEX.fullmatch(expected_source_sha)
            or not isinstance(owner_fence_receipt_sha,str) or not HEX.fullmatch(owner_fence_receipt_sha)
            or not _finite(poll_s) or not 0.01<=poll_s<=2
            or type(sample_limit) is not int or not 1<=sample_limit<=4096):
        raise ValueError("INVALID_COHORT")
    if os.environ.get(AUTH)!="1" or os.environ.get("AI_CORE_PERSONAL_PROBE_AUTHORIZED")!="1":
        raise ValueError("OWNER_BENCHMARK_NOT_AUTHORIZED")
    call=call_fn or probe._personal_call
    before,resident_before=_admit_snapshot(call,cohort,expected_source_sha)
    jobs=[{"id":f"case-{i+1}","model":model} for i,model in enumerate((*SMALL,duplicate))]
    spans=[]; samples=[]; results=[]; violations=[]; lock=threading.Lock()
    stop=threading.Event()
    def monitor():
        while not stop.is_set() and len(samples)<sample_limit:
            t0=time.monotonic_ns()
            try:
                row=_resources_valid(_get(call,SMALL[0],"/internal/resources/status"),cohort)
                t1=time.monotonic_ns()
                samples.append({"start_ns":t0,"end_ns":t1,"sample":row})
                if (row["active"]["mimo9b"] or "mimo9b" in row["transitioning"] or row["recovery_pending"]
                    or row["oom"]!=before["oom"] or row["oom_kill"]!=before["oom_kill"]
                    or sum(row["active"].values())>min(cohort,3)):
                    violations.append("OWNER_RESOURCE_OR_EXCLUSIVE_BOUNDARY_CHANGED")
                    break
            except (OSError,ValueError,TypeError,KeyError):
                violations.append("OWNER_MONITOR_UNVERIFIED")
                break
            stop.wait(poll_s)
        if len(samples)>=sample_limit and not stop.is_set():
            violations.append("OWNER_MONITOR_LIMIT")
    thread=threading.Thread(target=monitor,daemon=True)
    batch_start=time.monotonic_ns()
    thread.start()
    after=None
    resident_after=None
    try:
        for start in range(0,len(jobs),cohort):
            if violations:
                break
            # Admission is checked before each bounded wave. No retry and no
            # redispatch after ambiguous effect, even for a different job.
            try:
                state=_resources_valid(_get(call,SMALL[0],"/internal/resources/status"),cohort)
            except (OSError,ValueError,TypeError,KeyError):
                violations.append("OWNER_PRE_WAVE_READBACK_UNVERIFIED");break
            if not _idle(state) or state["oom"]!=before["oom"] or state["oom_kill"]!=before["oom_kill"]:
                violations.append("OWNER_NOT_IDLE_BEFORE_WAVE"); break
            wave=jobs[start:start+cohort]
            barrier=threading.Barrier(len(wave))
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave)) as pool:
                futures=[pool.submit(_worker_report,j,case,call,spans,lock,barrier) for j in wave]
                for job,future in zip(wave,futures):
                    try:
                        results.append(future.result())
                    except (OSError,ValueError,TypeError,KeyError,RuntimeError):
                        results.append({"job_id":job["id"],"model":job["model"],"exit_code":1,
                                        "report":{"generation_dispatch":"ATTEMPTED_OUTCOME_UNKNOWN",
                                                  "result":"WORKER_BOUNDARY_UNKNOWN"}})
            if any(r["report"].get("generation_dispatch")=="ATTEMPTED_OUTCOME_UNKNOWN" for r in results):
                violations.append("GENERATION_OUTCOME_UNKNOWN"); break
    finally:
        stop.set()
        thread.join(timeout=10)
    batch_wall=(time.monotonic_ns()-batch_start)/1e9
    if thread.is_alive():
        violations.append("OWNER_MONITOR_NOT_TERMINAL")
    try:
        after,resident_after=_admit_snapshot(call,cohort,expected_source_sha)
    except (OSError,ValueError,TypeError,KeyError):
        violations.append("OWNER_FINAL_READBACK_UNVERIFIED")
    if after is not None and (after["oom"]!=before["oom"] or after["oom_kill"]!=before["oom_kill"]):
        violations.append("OWNER_OOM_DELTA")
    overlap=overlap_observation(samples,spans)
    # HTTP observed terminal is not equivalent to model quality.
    passed=[r for r in results if r["exit_code"]==0 and r["report"].get("fixed_answer_check_pass") is True]
    outputs=[r["report"].get("metrics",{}).get("output_tokens") for r in passed]
    all_complete=len(passed)==len(jobs) and all(type(n) is int and n>0 for n in outputs)
    valid=all_complete and not violations and after is not None and bool(samples)
    offered=min(cohort,len(jobs))
    payload={"schema":SCHEMA,"formal_acceptance_claimed":False,"performance_adopted":False,
             "cohort":cohort,"offered_wave_limit":offered,"workload":jobs,"case":case,"duplicate_model":duplicate,
             "owner_fence_receipt_sha256":owner_fence_receipt_sha,
             "fence_status":"OWNER_ASSERTED_NOT_INDEPENDENTLY_VERIFIED_BY_PROBE",
             "expected_gate_source_sha256":expected_source_sha,
             "resident_before":resident_before,"resident_after":resident_after,
             "results":results,"undispatched_job_ids":[j["id"] for j in jobs if j["id"] not in {r["job_id"] for r in results}],
             "batch_elapsed_s":batch_wall,"quality_pass_count":len(passed),"observed_overlap":overlap,
             "successful_output_tokens":sum(outputs) if all(type(n) is int and n>0 for n in outputs) else None,
             "comparable_complete_output_tokens_per_s":sum(outputs)/batch_wall if valid and batch_wall>0 else None,
             "comparable_complete_jobs_per_s":len(jobs)/batch_wall if valid and batch_wall>0 else None,
             "sample_count":len(samples),"violations":violations,
             "parent_memory_current_sampled_max_bytes":max((s["sample"]["memory_current"] for s in samples),default=None),
             "parent_observation": {"before":before,"after":after,
                 "cpu_usage_usec_delta":_bounded_counter_delta(before["cpu_usage_usec"],after["cpu_usage_usec"]) if after else None,
                 "cpu_throttled_usec_delta":_bounded_counter_delta(before["cpu_throttled_usec"],after["cpu_throttled_usec"]) if after else None,
                 "memory_high_events_delta":_bounded_counter_delta(before["memory_high_events"],after["memory_high_events"]) if after else None,
                 "memory_max_events_delta":_bounded_counter_delta(before["memory_max_events"],after["memory_max_events"]) if after else None,
                 "attribution":"SHARED_PARENT_NOT_MODEL_SPECIFIC"},
             "kv_physical_usage":"UNKNOWN_NOT_MEASURED_BY_EXISTING_GATE","ttft":"UNKNOWN_NONSTREAM_PROBE",
             "result":"COMPLETE_CASE_COMPARISON_NOT_FORMAL_ACCEPTANCE" if valid else "PARTIAL_OR_UNQUALIFIED"}
    return payload


def disposable_slot_observation(props, slots, expected_slots, expected_slot_context):
    """Evidence-only helper for separately approved pinned b13409 disposable topology.

    e2dd959de server-context.cpp props uses meta.slot_n_ctx and params.n_parallel;
    server-task.cpp slot JSON has n_ctx. Do not divide guessed total context.
    The existing production Gate deliberately admits only one slot per backend.
    """
    if (type(expected_slots) is not int or not 1<=expected_slots<=4
            or type(expected_slot_context) is not int or expected_slot_context<1
            or not isinstance(props,dict) or not isinstance(slots,list)):
        raise ValueError("DISPOSABLE_SLOT_LAYOUT_UNVERIFIED")
    settings=props.get("default_generation_settings")
    if (not isinstance(settings,dict) or type(props.get("total_slots")) is not int or props.get("total_slots")!=expected_slots
            or settings.get("n_ctx")!=expected_slot_context or len(slots)!=expected_slots):
        raise ValueError("DISPOSABLE_SLOT_LAYOUT_UNVERIFIED")
    if any(not isinstance(row,dict) or type(row.get("id")) is not int
           or row.get("n_ctx")!=expected_slot_context or type(row.get("is_processing")) is not bool for row in slots):
        raise ValueError("DISPOSABLE_SLOT_LAYOUT_UNVERIFIED")
    if {row["id"] for row in slots}!=set(range(expected_slots)):
        raise ValueError("DISPOSABLE_SLOT_LAYOUT_UNVERIFIED")
    return {"observed_native_slots":expected_slots,"observed_context_per_slot":expected_slot_context,
            "observed_processing_slots":sum(row["is_processing"] for row in slots),
            "four_distinct_models_claimed":False,"production_gate_acceptance_claimed":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort",type=int,required=True,choices=(1,2,3,4))
    parser.add_argument("--case",required=True,choices=CASES)
    parser.add_argument("--duplicate",required=True,choices=SMALL)
    parser.add_argument("--expected-gate-source-sha256",required=True)
    parser.add_argument("--owner-fence-receipt-sha256",required=True)
    args=parser.parse_args()
    try:
        result=run_cohort(args.cohort,args.case,args.duplicate,args.expected_gate_source_sha256,args.owner_fence_receipt_sha256)
    except (OSError,ValueError,TypeError,KeyError) as exc:
        code=str(exc)
        print(json.dumps({"schema":SCHEMA,"result":"OWNER_PROBE_REFUSED_OR_UNQUALIFIED","error_code":code if re.fullmatch(r"[A-Z0-9_]{1,72}",code) else type(exc).__name__,"formal_acceptance_claimed":False}))
        return 2
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    return 0 if result["result"]=="COMPLETE_CASE_COMPARISON_NOT_FORMAL_ACCEPTANCE" else 1


if __name__=="__main__":
    raise SystemExit(main())
