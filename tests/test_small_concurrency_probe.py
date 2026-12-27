"""Actual loopback Gate + backend fixtures; no physical inference or Host operations."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from scripts import host_small_concurrency_probe as batch
from scripts import host_uds_inference_probe as probe
from runtime.model_gate import Coordinator, make_handler
from runtime.personal_inference_profile import PERSONAL_IDENTITIES
from test_model_gate import FakeDriver


class SmallConcurrencyProbeTests(unittest.TestCase):
    def run_fixture(self, cohort, *, bad=False, omit_metrics=False, authorized=True, message_extra=None, cpuset="0-7"):
        observations = {"processing":0,"peak":0,"calls":0}
        lock=threading.Lock()
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def reply(self,value):
                raw=json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            def do_GET(self):
                self.reply({"default_generation_settings":{"n_ctx":8192},"total_slots":1})
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == batch.PRE:
                    self.reply({"input_tokens":3000})
                elif self.path == "/apply-template":
                    self.reply({"prompt":"fixture"})
                elif self.path == "/tokenize":
                    self.reply({"tokens":[1]*3000})
                else:
                    with lock:
                        observations["calls"]+=1
                        observations["processing"]+=1
                        observations["peak"]=max(observations["peak"],observations["processing"])
                    try:
                        time.sleep(.13)
                        value={"choices":[{"finish_reason":"stop","message":{"content":"40%" if bad else "60%",**(message_extra or {})}}],
                               "usage":{"prompt_tokens":3000,"completion_tokens":20}}
                        if not omit_metrics:
                            value["timings"]={"prompt_ms":10,"predicted_ms":100}
                        self.reply(value)
                    finally:
                        with lock:
                            observations["processing"]-=1
        backend=ThreadingHTTPServer(("127.0.0.1",0),Backend)
        specs={m:{"service":m,"model_id":mid,"gate_port":port,
                  "backend_port":backend.server_address[1],"warm":m!="dasd4b",
                  "memory_limit_bytes":6*1024**3,"cpu_limit":6 if m=="mimo9b" else 3,
                  "native_direct_api":True,"parent_cpu_shared":True,
                  "shared_parent_profile":"contabo-personal-8c-v1"}
               for m,(mid,port) in PERSONAL_IDENTITIES.items()}
        coord=Coordinator(specs,FakeDriver(tuple(PERSONAL_IDENTITIES)),max_loaded=4,
                          max_active=cohort,personal_model_resource_profile=True,
                          small_model_benchmark_max_requests=cohort)
        gates={m:ThreadingHTTPServer(("127.0.0.1",0),make_handler(coord,m,"EXISTING_TEST_KEY_12345")) for m in specs}
        servers=[backend,*gates.values()]
        threads=[threading.Thread(target=s.serve_forever,daemon=True) for s in servers]
        for t in threads:t.start()
        def call(base,path,*,body=None,timeout=12):
            model=next(m for m,(_,port) in PERSONAL_IDENTITIES.items() if base.endswith(":"+str(port)))
            url="http://127.0.0.1:"+str(gates[model].server_address[1])
            return probe._personal_call(url,path,body=body,timeout=timeout)
        try:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp)
                for name,value in {"memory.current":"1000","memory.high":str(34*1024**3),
                    "memory.max":str(36*1024**3),"memory.swap.current":"0",
                    "cpu.max":"800000 100000","cpu.stat":"usage_usec 12345\n",
                    "memory.events":"oom_kill 0\noom 0\nmax 0\nhigh 0\n"}.items():
                    (root/name).write_text(value)
                if cpuset is not None:
                    (root/"cpuset.cpus.effective").write_text(cpuset)
                env={"AI_CORE_API_KEY":"EXISTING_TEST_KEY_12345",
                     "AI_CORE_PERSONAL_PROBE_AUTHORIZED":"1",
                     batch.AUTH:"1" if authorized else "0"}
                sha=hashlib.sha256(Path(__file__).resolve().parents[1].joinpath("runtime/model_gate.py").read_bytes()).hexdigest()
                with patch("runtime.model_gate.parent_cgroup_folder",return_value=root),patch.dict(os.environ,env):
                    if not authorized:
                        with self.assertRaisesRegex(ValueError,"OWNER_BENCHMARK_NOT_AUTHORIZED"):
                            batch.run_cohort(cohort,"fixed_percentage_chain_v1","qwen38",sha,"1"*64,call_fn=call,poll_s=.02)
                        self.assertEqual(observations["calls"],0)
                        return None,observations
                    if cpuset!="0-7":
                        with self.assertRaisesRegex(ValueError,"OWNER_CPU8_BENCHMARK_POLICY_UNVERIFIED"):
                            batch.run_cohort(cohort,"fixed_percentage_chain_v1","qwen38",sha,"1"*64,call_fn=call,poll_s=.02)
                        self.assertEqual(observations["calls"],0)
                        return None,observations
                    result=batch.run_cohort(cohort,"fixed_percentage_chain_v1","qwen38",sha,"1"*64,call_fn=call,poll_s=.02)
            self.assertFalse(any(coord.active.values()))
            return result,observations
        finally:
            for s in servers:s.shutdown();s.server_close()
            for t in threads:t.join(timeout=1)

    def test_one_two_three_same_workload_actual_overlap(self):
        digests=[]
        for n in (1,2,3):
            with self.subTest(cohort=n):
                result,obs=self.run_fixture(n)
                self.assertEqual(obs["calls"],4,result)
                self.assertEqual(obs["peak"],n)
                self.assertEqual(result["observed_overlap"]["observed_unambiguous_generation_overlap_max"],n,result)
                self.assertEqual(result["quality_pass_count"],4)
                self.assertEqual(result["successful_output_tokens"],80)
                self.assertIsNotNone(result["comparable_complete_output_tokens_per_s"])
                digests.append([r["report"]["case_fixture_sha256"] for r in result["results"]])
        self.assertEqual(digests[0],digests[1]); self.assertEqual(digests[1],digests[2])

    def test_four_offered_duplicate_not_four_actual(self):
        result,obs=self.run_fixture(4)
        self.assertLessEqual(obs["peak"],3)
        self.assertLessEqual(result["observed_overlap"]["observed_owner_active_max"],3)
        self.assertFalse(result["observed_overlap"]["four_model_physical_overlap_claimed"])
        self.assertLessEqual(result["quality_pass_count"],3)
        self.assertIsNone(result["comparable_complete_output_tokens_per_s"])
        self.assertEqual(len(result["results"]),4)
        self.assertTrue(any(r["exit_code"]!=0 for r in result["results"]))

    def test_quality_failure_missing_metrics_do_not_promote(self):
        result,obs=self.run_fixture(2,bad=True,omit_metrics=True)
        self.assertEqual(obs["calls"],4)
        self.assertEqual(result["quality_pass_count"],0)
        self.assertIsNone(result["comparable_complete_output_tokens_per_s"])
        self.assertTrue(all(r["decode_tokens_per_s"] is None for r in result["results"]))
        self.assertEqual(result["kv_physical_usage"],"UNKNOWN_NOT_MEASURED_BY_EXISTING_GATE")

    def test_heterogeneous_plain_answer_plus_tool_is_not_quality_pass(self):
        for extra in ({"tool_calls":[{"id":"fixture-tool"}]},{"function_call":{"name":"fixture"}}):
            with self.subTest(extra=extra):
                result,obs=self.run_fixture(2,message_extra=extra)
                self.assertEqual(obs["calls"],4)
                self.assertEqual(result["quality_pass_count"],0)
                self.assertIsNone(result["comparable_complete_output_tokens_per_s"])
                self.assertTrue(all(r["report"]["fixed_answer_check_pass"] is False for r in result["results"]))

    def test_missing_decode_timing_is_not_invented_even_when_quality_passes(self):
        result,obs=self.run_fixture(2,omit_metrics=True)
        self.assertEqual(obs["calls"],4)
        self.assertEqual(result["quality_pass_count"],4)
        self.assertTrue(all(r["decode_tokens_per_s"] is None for r in result["results"]))
        self.assertIsNotNone(result["comparable_complete_output_tokens_per_s"])
        self.assertEqual(result["ttft"],"UNKNOWN_NONSTREAM_PROBE")

    def test_owner_active_preflight_and_duplicate_ambiguity_not_generation_overlap(self):
        sample={"start_ns":10,"end_ns":20,"sample":{"active":{"qwen38":1,"deepseek4b":1,"dasd4b":0}}}
        spans=[{"model":"qwen38","job":"a","kind":batch.GEN,"start_ns":0,"end_ns":30},
               {"model":"qwen38","job":"b","kind":batch.PRE,"start_ns":5,"end_ns":25},
               {"model":"deepseek4b","job":"c","kind":batch.PRE,"start_ns":0,"end_ns":30}]
        report=batch.overlap_observation([sample],spans)
        self.assertEqual(report["observed_owner_active_max"],2)
        self.assertEqual(report["observed_unambiguous_generation_overlap_max"],0)
        self.assertEqual(report["observed_generation_job_ids"],[])
        self.assertTrue(report["same_model_or_phase_ambiguity"])

    def test_cpu_quota_alone_does_not_prove_reserved_cpu_set(self):
        for cpuset in ("0-11","1-8",None):
            with self.subTest(cpuset=cpuset):
                _,obs=self.run_fixture(1,cpuset=cpuset)
                self.assertEqual(obs["calls"],0)

    def test_unapproved_never_dispatches(self):
        self.run_fixture(1,authorized=False)

    def test_disposable_multislot_actual_readbacks_only(self):
        props={"total_slots":4,"default_generation_settings":{"n_ctx":4096}}
        slots=[{"id":i,"n_ctx":4096,"is_processing":True} for i in range(4)]
        result=batch.disposable_slot_observation(props,slots,4,4096)
        self.assertEqual(result["observed_processing_slots"],4)
        self.assertFalse(result["four_distinct_models_claimed"])
        self.assertFalse(result["production_gate_acceptance_claimed"])
        for altered in (slots[:3], [{**slots[0],"n_ctx":8192},*slots[1:]], [slots[0],slots[0],*slots[2:]]):
            with self.assertRaisesRegex(ValueError,"DISPOSABLE_SLOT_LAYOUT_UNVERIFIED"):
                batch.disposable_slot_observation(props,altered,4,4096)

class DisposableSlotHttpTests(unittest.TestCase):
    def run_disposable_fixture(self, *, usage_extra=None, timings_extra=None, message_extra=None, response_extra=None):
        import urllib.request
        from scripts import host_small_disposable_slot_probe as native
        active=set()
        lock=threading.Lock()
        observed={"peak":0,"posts":0}
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def reply(self,value):
                raw=json.dumps(value).encode()
                self.send_response(200);self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
            def do_GET(self):
                if self.path=="/props":
                    self.reply({"total_slots":4,"default_generation_settings":{"n_ctx":4096}})
                elif self.path=="/v1/models":
                    self.reply({"data":[{"id":"bench"}]})
                else:
                    with lock:
                        self.reply([{"id":i,"n_ctx":4096,"is_processing":i in active} for i in range(4)])
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path==batch.PRE:
                    self.reply({"input_tokens":300})
                    return
                assert body["cache_prompt"] is False
                with lock:
                    free=next(i for i in range(4) if i not in active)
                    active.add(free);observed["posts"]+=1
                    observed["peak"]=max(observed["peak"],len(active))
                try:
                    time.sleep(.15)
                    self.reply({"choices":[{"finish_reason":"stop","message":{"content":"60%",**(message_extra or {})}}],
                                "usage":{"prompt_tokens":300,"completion_tokens":20,**(usage_extra or {})},
                                "timings":{"prompt_ms":5,"predicted_ms":100,**(timings_extra or {})},**(response_extra or {})})
                finally:
                    with lock:active.remove(free)
        server=ThreadingHTTPServer(("127.0.0.1",0),Backend)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        def send(path,body=None,timeout=12):
            req=urllib.request.Request("http://127.0.0.1:"+str(server.server_address[1])+path,
                data=None if body is None else json.dumps(body).encode())
            with urllib.request.urlopen(req,timeout=timeout) as res:return json.load(res)
        try:
            with patch.dict(os.environ,{native.AUTH:"0"}):
                with self.assertRaisesRegex(ValueError,"DISPOSABLE_PROBE_NOT_AUTHORIZED"):
                    native.run_slots(4,"fixed_percentage_chain_v1","qwen38",4096,"1"*64,"2"*64,call_fn=send,poll_s=.02)
                self.assertEqual(observed["posts"],0)
            with patch.dict(os.environ,{native.AUTH:"1"}):
                result=native.run_slots(4,"fixed_percentage_chain_v1","qwen38",4096,"1"*64,"2"*64,call_fn=send,poll_s=.02)
            self.assertEqual(observed["peak"],4)
            self.assertEqual(observed["posts"],4)
            self.assertEqual(result["observed_processing_slots_max"],4)
            self.assertFalse(result["four_distinct_models_claimed"])
            self.assertFalse(result["production_gate_acceptance_claimed"])
            return result
        finally:
            server.shutdown();server.server_close();thread.join(timeout=1)

    def test_four_processing_slots_on_actual_http_fixture_not_four_distinct(self):
        result=self.run_disposable_fixture()
        self.assertEqual(result["result"],"COMPLETE_SLOT_COMPARISON_NOT_FORMAL_ACCEPTANCE",result)
        for row in result["results"]:
            self.assertEqual(row["native_cache_observation"]["status"],"INCOMPLETE")
            self.assertEqual(row["native_cache_observation"]["cache_intent_status"],"UNKNOWN")
            self.assertFalse(row["native_cache_observation"]["physical_cache_verified"])

    def test_disposable_rejects_explicit_error_or_tool_with_correct_visible_text(self):
        for kwargs in ({"response_extra":{"error":{"message":"FIXTURE_PRIVATE_ERROR"}}},
                       {"message_extra":{"tool_calls":[{"id":"fixture-tool"}]}},
                       {"message_extra":{"function_call":{"name":"fixture"}}}):
            with self.subTest(kwargs=kwargs):
                result=self.run_disposable_fixture(**kwargs)
                self.assertEqual(result["result"],"PARTIAL_OR_UNQUALIFIED")
                self.assertIsNone(result["comparable_complete_output_tokens_per_s"])
                self.assertTrue(all(r["quality_pass"] is False and r["result"]=="FAIL" for r in result["results"]))
                self.assertNotIn("FIXTURE_PRIVATE_ERROR",json.dumps(result))

    def test_disposable_reported_reasoning_overrun_never_qualifies_same_quality(self):
        result=self.run_disposable_fixture(usage_extra={"completion_tokens":700,"completion_tokens_details":{"reasoning_tokens":650}})
        self.assertEqual(result["result"],"PARTIAL_OR_UNQUALIFIED")
        self.assertIsNone(result["comparable_complete_output_tokens_per_s"])
        for row in result["results"]:
            self.assertTrue(row["quality_pass"]) # visible answer remains independently correct
            self.assertEqual(row["result"],"FAIL")
            self.assertEqual(row["optimization_observation"]["status"],"REPORTED_REASONING_OVERRUN")
            self.assertFalse(row["optimization_observation"]["performance_adopted"])

    def test_cache_off_positive_provider_counter_disqualifies_slot_comparison(self):
        for usage,timing in (({"prompt_tokens_details":{"cached_tokens":7}},{}),({}, {"cache_n":7}),
                             ({"prompt_tokens_details":{"cached_tokens":7}}, {"cache_n":0,"prompt_n":300,"predicted_n":20})):
            with self.subTest(usage=usage,timing=timing):
                result=self.run_disposable_fixture(usage_extra=usage,timings_extra=timing)
                self.assertEqual(result["result"],"PARTIAL_OR_UNQUALIFIED")
                self.assertIsNone(result["comparable_complete_output_tokens_per_s"])
                for row in result["results"]:
                    self.assertTrue(row["quality_pass"])
                    self.assertEqual(row["result"],"FAIL")
                    self.assertEqual(row["native_cache_observation"]["cache_intent_status"],"OFF_POSITIVE_REPORTED")
                    self.assertEqual(row["native_cache_observation"]["status"],"CONTRADICTORY")

    def test_cache_off_zero_fully_bound_counters_are_consistent_not_physical(self):
        result=self.run_disposable_fixture(usage_extra={"prompt_tokens_details":{"cached_tokens":0}},
                                           timings_extra={"cache_n":0,"prompt_n":300,"predicted_n":20})
        self.assertEqual(result["result"],"COMPLETE_SLOT_COMPARISON_NOT_FORMAL_ACCEPTANCE")
        for row in result["results"]:
            self.assertEqual(row["native_cache_observation"]["status"],"CONSISTENT_REPORTED")
            self.assertEqual(row["native_cache_observation"]["cache_intent_status"],"OFF_ZERO_REPORTED")
            self.assertIsNone(row["native_cache_observation"]["physical_kv_bytes"])
