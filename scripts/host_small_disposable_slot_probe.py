#!/usr/bin/env python3
"""Explicit test-only llama.cpp b13409 slot comparison; cannot launch a backend.

The existing owner must have separately started/fenced the known isolated
Stage1 disposable loopback port. This is not the production Gate or E09 proof.
"""
import argparse
import concurrent.futures
import json
import os
import threading
import time
import urllib.request

from scripts import host_uds_inference_probe as probe
from scripts.host_small_concurrency_probe import CASES, SMALL, HEX, _finite, disposable_slot_observation
from runtime.mimo_stage1_measurement_http import build_measurement_http_request_body
from runtime.mimo_stage1_given_input_disposable_wire import STAGE1_LOCKED_DISPOSABLE_BASELINE
from runtime.model_gate import native_cache_observation, observed_provider_metrics

AUTH = "AI_CORE_SMALL_DISPOSABLE_SLOT_PROBE_AUTHORIZED"
ROOT = "http://127.0.0.1:18710"
SCHEMA = "gace.ai-core.small-disposable-slot-probe/v1"


def call(path, body=None, timeout=15):
    if path not in ("/props","/slots","/v1/models","/v1/chat/completions/input_tokens","/v1/chat/completions"):
        raise ValueError("DISPOSABLE_PATH_NOT_ADMITTED")
    req=urllib.request.Request(ROOT+path, data=None if body is None else json.dumps(body).encode(),
                               headers={"Content-Type":"application/json"})
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),probe._NoRedirect())
    with opener.open(req,timeout=timeout) as response:
        raw=response.read(1024*1024+1)
        if response.status!=200 or len(raw)>1024*1024:
            raise ValueError("DISPOSABLE_RESPONSE_UNVERIFIED")
        return json.loads(raw)


def run_slots(n, case, model, context, owner_fence_sha, physical_identity_sha, *, call_fn=None, poll_s=.25):
    if (type(n) is not int or not 1<=n<=4 or case not in CASES or model not in SMALL
            or type(context) is not int or not 2048<=context<=16384
            or not isinstance(owner_fence_sha,str) or not HEX.fullmatch(owner_fence_sha)
            or not isinstance(physical_identity_sha,str) or not HEX.fullmatch(physical_identity_sha)
            or not _finite(poll_s) or not .01<=poll_s<=2):
        raise ValueError("DISPOSABLE_PROBE_INVALID")
    if os.environ.get(AUTH)!="1":
        raise ValueError("DISPOSABLE_PROBE_NOT_AUTHORIZED")
    send=call_fn or call
    question,expected,draft,fixture_sha=probe._probe_case(case)
    assert draft is None
    catalogue=send("/v1/models")
    if not isinstance(catalogue,dict) or not isinstance(catalogue.get("data"),list) or len(catalogue["data"])!=1 or catalogue["data"][0].get("id")!="bench":
        raise ValueError("DISPOSABLE_BENCH_ALIAS_NOT_VERIFIED")
    def slots():
        return disposable_slot_observation(send("/props"),send("/slots"),n,context)
    before=slots()
    if before["observed_processing_slots"]!=0:
        raise ValueError("DISPOSABLE_SLOTS_NOT_IDLE")
    body=build_measurement_http_request_body(verbatim_question=question,enable_thinking=True)
    body["cache_prompt"]=False
    body["reasoning_budget_tokens"]=640
    # Four identical fixed jobs from the same verified 4B weight; this is a
    # slot-topology control, not the heterogeneous three-model comparison.
    # Preflight exact full request; no model-generation on insufficient fit.
    native=send("/v1/chat/completions/input_tokens",body)
    input_count=native.get("input_tokens") if isinstance(native,dict) else None
    if type(input_count) is not int or input_count<1 or input_count+body["max_tokens"]+32>context:
        raise ValueError("DISPOSABLE_SLOT_CAPACITY_UNVERIFIED")
    samples=[]; failures=[]; stop=threading.Event()
    def monitor():
        while not stop.is_set() and len(samples)<4096:
            try:
                samples.append(slots()["observed_processing_slots"])
            except (OSError,ValueError,TypeError,KeyError):
                failures.append("DISPOSABLE_SLOT_MONITOR_UNVERIFIED");break
            stop.wait(poll_s)
        if len(samples)>=4096 and not stop.is_set():
            failures.append("DISPOSABLE_SLOT_MONITOR_LIMIT")
    monitor_thread=threading.Thread(target=monitor,daemon=True)
    monitor_thread.start()
    trial_start=time.monotonic()
    results=[]
    def one(job_id,barrier):
        barrier.wait(timeout=10)
        started=time.monotonic()
        try:
            response=send("/v1/chat/completions",body,timeout=810)
            choice=probe.fixed_case_visible_choice(response)
            msg=choice.get("message")
            match=(choice.get("finish_reason")=="stop" and isinstance(msg,dict)
                   and isinstance(msg.get("content"),str) and msg["content"].strip()==expected)
            metrics=observed_provider_metrics(response)
            cache_observation=native_cache_observation(body["cache_prompt"],input_count,metrics)
            output=metrics.get("output_tokens")
            valid_usage=(type(output) is int and 0<output<=body["max_tokens"] and metrics.get("prompt_tokens")==input_count)
            decode=metrics.get("backend_decode_ms")
            elapsed=time.monotonic()-started
            case_qualified=match and valid_usage and cache_observation["status"]!="CONTRADICTORY"
            optimization=probe.native_case_optimization_observation(
                body["reasoning_budget_tokens"],metrics,elapsed,case_qualified=case_qualified)
            # The same fixed-case quality/optimization contract as the Gate
            # cohort: a reported overrun is not proof of internal application,
            # but it cannot qualify a comparison under the requested bound.
            passed=case_qualified and optimization["status"]!="REPORTED_REASONING_OVERRUN"
            return {"job_id":job_id,"elapsed_s":elapsed,
                    "result":"PASS" if passed else "FAIL",
                    "native_cache_observation":cache_observation,
                    "optimization_observation":optimization,
                    "quality_pass":match,"metrics":{k:metrics.get(k) for k in ("prompt_tokens","output_tokens","reasoning_tokens","cached_prompt_tokens","backend_prefill_ms","backend_decode_ms")},
                    "decode_tokens_per_s":output*1000/decode if type(output) is int and output>0 and _finite(decode) and decode>0 else None,
                    "dispatch_terminal":"HTTP_RECEIPT_OBSERVED"}
        except (OSError,ValueError,TypeError,KeyError,AttributeError):
            return {"job_id":job_id,"elapsed_s":time.monotonic()-started,"result":"UNKNOWN","dispatch_terminal":"ATTEMPTED_OUTCOME_UNKNOWN"}
    try:
        for start in range(0,4,n):
            if failures or any(r["dispatch_terminal"]=="ATTEMPTED_OUTCOME_UNKNOWN" for r in results):
                break
            try:
                ready=slots()
            except (OSError,ValueError,TypeError,KeyError):
                failures.append("DISPOSABLE_PRE_WAVE_READBACK_UNVERIFIED");break
            if ready["observed_processing_slots"]!=0:
                failures.append("DISPOSABLE_SLOTS_NOT_IDLE");break
            ids=list(range(start,min(start+n,4)))
            barrier=threading.Barrier(len(ids))
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
                futures=[pool.submit(one,i,barrier) for i in ids]
                for i,future in zip(ids,futures):
                    try:
                        results.append(future.result())
                    except (OSError,ValueError,TypeError,KeyError,RuntimeError):
                        results.append({"job_id":i,"result":"UNKNOWN","dispatch_terminal":"ATTEMPTED_OUTCOME_UNKNOWN"})
    finally:
        stop.set()
        monitor_thread.join(timeout=10)
    elapsed=time.monotonic()-trial_start
    try:
        after=slots()
        if after["observed_processing_slots"]!=0:failures.append("DISPOSABLE_SLOTS_NOT_TERMINAL")
    except (OSError,ValueError,TypeError,KeyError):
        failures.append("DISPOSABLE_FINAL_READBACK_UNVERIFIED")
    if monitor_thread.is_alive():failures.append("DISPOSABLE_MONITOR_NOT_TERMINAL")
    passes=[r for r in results if r["result"]=="PASS"]
    comparable=len(passes)==4 and not failures and bool(samples)
    return {"schema":SCHEMA,"result":"COMPLETE_SLOT_COMPARISON_NOT_FORMAL_ACCEPTANCE" if comparable else "PARTIAL_OR_UNQUALIFIED",
            "model_owner_label":model,"physical_identity_receipt_sha256":physical_identity_sha,
            "owner_fence_receipt_sha256":owner_fence_sha,"identity_and_fence_status":"OWNER_ASSERTED_NOT_PROVEN_BY_PROBE",
            "pinned_expected_image_digest":STAGE1_LOCKED_DISPOSABLE_BASELINE["image_digest"],
            "case":case,"case_fixture_sha256":fixture_sha,"same_weight_jobs":4,
            "requested_slots":n,"context_per_slot_observed":context,
            "observed_processing_slots_max":max(samples) if samples else None,"sample_count":len(samples),
            "elapsed_seconds":elapsed,"results":results,"failures":failures,
            "comparable_complete_output_tokens_per_s":sum(r["metrics"]["output_tokens"] for r in passes)/elapsed if comparable and elapsed>0 else None,
            "cpu_ram_kv_physical":"UNKNOWN_REQUIRES_OWNER_CGROUP_AND_SLOT_RESOURCE_EVIDENCE",
            "four_distinct_models_claimed":False,"production_gate_acceptance_claimed":False,"formal_acceptance_claimed":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots",required=True,type=int,choices=(1,2,3,4))
    parser.add_argument("--case",required=True,choices=CASES)
    parser.add_argument("--model",required=True,choices=SMALL)
    parser.add_argument("--context-per-slot",required=True,type=int)
    parser.add_argument("--owner-fence-receipt-sha256",required=True)
    parser.add_argument("--physical-identity-receipt-sha256",required=True)
    args=parser.parse_args()
    try:
        result=run_slots(args.slots,args.case,args.model,args.context_per_slot,args.owner_fence_receipt_sha256,args.physical_identity_receipt_sha256)
    except (OSError,ValueError,TypeError,KeyError) as exc:
        print(json.dumps({"schema":SCHEMA,"result":"REFUSED_OR_UNQUALIFIED","error_type":type(exc).__name__,"formal_acceptance_claimed":False}))
        return 2
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    return 0 if result["result"]=="COMPLETE_SLOT_COMPARISON_NOT_FORMAL_ACCEPTANCE" else 1


if __name__=="__main__":
    raise SystemExit(main())
