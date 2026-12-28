"""Actual localhost native HTTP fixture; owner-readback maps are synthetic."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

from scripts import host_uds_inference_probe as probe
from scripts import evaluate_personal_probe_comparison as same
from scripts import evaluate_personal_probe_ablation as ablation
from runtime.personal_inference_profile import PERSONAL_IDENTITIES
import test_inference_support_gate as fixtures

class AblationTests(unittest.TestCase):
    setUp=fixtures.InferenceSupportGateTests.setUp
    tearDown=fixtures.InferenceSupportGateTests.tearDown
    configure=fixtures.InferenceSupportGateTests.configure

    def invoke(self,*,maximum=64,reasoning=32,answer="60%",reported_reasoning=10,temperature=.4,
               cache="off",cpu="800000 100000",candidate="owner-defaults",context=8192,cached_override=None,processed_override=None):
        model="mimo9b";self.configure(model)
        self.coord.specs[model]["native_inference_defaults"]={"temperature":temperature,"seed":1}
        observed=self.fixture.backend_requests
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def reply(self,obj):
                raw=json.dumps(obj).encode();self.send_response(200)
                self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(raw)))
                self.end_headers();self.wfile.write(raw)
            def do_GET(self):self.reply({"default_generation_settings":{"n_ctx":context},"total_slots":1})
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"])));observed.append((self.path,body))
                if self.path=="/v1/chat/completions/input_tokens":self.reply({"input_tokens":3000})
                else:
                    cached=(0 if body.get("cache_prompt") is False else 100) if cached_override is None else cached_override
                    processed=3000-cached if processed_override is None else processed_override
                    usage={"prompt_tokens":3000,"completion_tokens":20,"total_tokens":3020,
                           "prompt_tokens_details":{"cached_tokens":cached}}
                    if reported_reasoning is not None:usage["completion_tokens_details"]={"reasoning_tokens":reported_reasoning}
                    self.reply({"choices":[{"message":{"content":answer},"finish_reason":"stop"}],
                        "usage":usage,"timings":{"prompt_ms":10.5,"predicted_ms":40.0,"cache_n":cached,"prompt_n":processed,"predicted_n":20}})
        self.fixture.backend.RequestHandlerClass=Backend
        mid,_=PERSONAL_IDENTITIES[model];port=self.fixture.gate.server_address[1]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for k,v in {"memory.current":"1000","memory.high":str(34*1024**3),"memory.max":str(36*1024**3),
                       "memory.swap.current":"0","cpu.max":cpu,"cpu.stat":"usage_usec 12345\n",
                       "memory.events":"oom_kill 0\n"}.items():(root/k).write_text(v)
            env={"AI_CORE_API_KEY":"EXISTING_TEST_KEY_12345","AI_CORE_PERSONAL_PROBE_AUTHORIZED":"1"}
            report={}
            def emit(**fields):report.update(fields)
            with patch("runtime.model_gate.parent_cgroup_folder",return_value=root),patch.dict(os.environ,env),                 patch.dict(PERSONAL_IDENTITIES,{model:(mid,port)}):
                code=probe.personal_main([model,"--personal-native",candidate,"--max-tokens",str(maximum),
                    "--answer-reserve","16","--reasoning-tokens",str(reasoning),"--cache-prompt",cache],emit_fn=emit)
        return code,report

    def binding(self,report,factor,*,execution=None,gate="a"*64):
        # Synthetic data validating the shape/conditional logic, NOT real owner proof.
        effective={"max_tokens":report["max_tokens"],"answer_reserve_tokens":report["answer_reserve_tokens"],
            "reasoning_budget_tokens":report["reasoning_budget_requested"],
            "cache_prompt":report["cache_prompt_requested"],"thinking_enabled":report["thinking_requested"],
            "sampling":{**{k:0 for k in report["requested_settings"]},**{k:v for k,v in report["requested_settings"].items() if v is not None}},
            "other_effective_settings_sha256":"b"*64}
        runtime={"context_tokens":report["context_tokens"],"threads":6,"threads_batch":6,"cache_type_k":"q8_0",
                 "cache_type_v":"q8_0","cache_ram_mib":2048,"parallel_slots":1,
                 "other_execution_settings_sha256":"c"*64}
        if execution:runtime.update(execution)
        effective["sampling"]["repeat_penalty"]=1
        owner={"schema":same.BINDING_SCHEMA,"report_sha256":same.digest(report),
            "owner_receipt_sha256":"d"*64,"gate_source_sha256":gate,"owner_traffic_exclusion_verified":True,
            "initial_state_sha256":"e"*64,
            "resource":{"parent_cpu_percent":800,"cpu_set":"0-7","mimo_cpu_percent":600,
                "memory_high":34*1024**3,"memory_max":36*1024**3,"zero_oom_kill_swap_verified":True},
            "models":{"mimo9b":{"weight_sha256":"1"*64,"backend_image_sha256":"2"*64,"template_sha256":"3"*64,
                       "effective_settings_sha256":same.digest(effective),"execution_settings_sha256":same.digest(runtime)}}}
        return {"schema":ablation.OWNER_SCHEMA,"owner":owner,"factor":factor,"parameter_receipt_sha256":"f"*64,
                "externally_observed_factor_application":True,"effective_settings":effective,"execution_settings":runtime}

    def test_ordinary_native_comparison_requires_same_gate_source_revision(self):
        # Actual independent localhost Gate requests; only the hypothetical
        # external owner bindings below are synthetic contract test data.
        ca,a=self.invoke();cb,b=self.invoke()
        self.assertEqual((ca,cb),(0,0))
        self.assertNotEqual(same.digest(a),same.digest(b))
        left=self.binding(a,"gate_source",gate="a"*64)
        right=self.binding(b,"gate_source",gate="a"*64)
        repeat=same.evaluate(a,b,left_binding=left["owner"],right_binding=right["owner"])
        self.assertEqual(repeat["comparison"]["status"],"CONDITIONAL_OWNER_BINDINGS_MATCHED",repeat)
        changed=self.binding(b,"gate_source",gate="b"*64)
        ordinary=same.evaluate(a,b,left_binding=left["owner"],right_binding=changed["owner"])
        self.assertTrue(ordinary["requested_workload_match"])
        self.assertTrue(ordinary["left"]["quality_complete"]);self.assertTrue(ordinary["right"]["quality_complete"])
        self.assertEqual(ordinary["comparison"]["status"],"NOT_COMPARABLE",ordinary)
        self.assertIn("GATE_SOURCE_MISMATCH_REQUIRES_DECLARED_ABLATION",ordinary["comparison"]["reasons"])
        self.assertIsNone(ordinary["comparison"]["jobs_per_s_ratio"])
        self.assertIsNone(ordinary["comparison"]["output_tokens_per_s_ratio"])
        declared=ablation.evaluate(a,b,factor="gate_source",left_values="a"*64,right_values="b"*64,
            left_evidence=left,right_evidence=changed)
        self.assertEqual(declared["comparison"]["status"],"CONDITIONAL_OWNER_ABLATION_BINDINGS_MATCHED",declared)
        self.assertFalse(declared["physical_evidence_independently_verified"])
        self.assertFalse(declared["formal_acceptance_claimed"])

    def test_budget_pair_exact_actual_http_reports_conditional_only(self):
        ca,a=self.invoke();cb,b=self.invoke(maximum=128,reasoning=64)
        self.assertEqual((ca,cb),(0,0))
        old=same.evaluate(a,b);self.assertFalse(old["requested_workload_match"])
        self.assertIsNone(old["comparison"]["jobs_per_s_ratio"])
        kw={"factor":"budget_pair","left_values":[64,32],"right_values":[128,64],
            "left_evidence":self.binding(a,"budget_pair"),"right_evidence":self.binding(b,"budget_pair")}
        out=ablation.evaluate(a,b,**kw)
        self.assertEqual(out["comparison"]["status"],"CONDITIONAL_OWNER_ABLATION_BINDINGS_MATCHED",out)
        self.assertIsNotNone(out["comparison"]["jobs_per_s_ratio"])
        self.assertFalse(out["physical_evidence_independently_verified"]);self.assertFalse(out["formal_acceptance_claimed"])
        self.assertFalse(out["comparison"]["reasoning_application_verified"])

    def test_confounds_declared_and_external_binding_mismatch(self):
        _,a=self.invoke();_,b=self.invoke(maximum=128,reasoning=64,temperature=.6)
        kw={"factor":"budget_pair","left_values":[64,32],"right_values":[128,64],
            "left_evidence":self.binding(a,"budget_pair"),"right_evidence":self.binding(b,"budget_pair")}
        self.assertIsNone(ablation.evaluate(a,b,**kw)["comparison"]["jobs_per_s_ratio"])
        _,b=self.invoke(maximum=128,reasoning=64)
        kw["right_evidence"]=self.binding(b,"budget_pair")
        for field in ("weight_sha256","backend_image_sha256","template_sha256"):
            changed=copy.deepcopy(kw);changed["right_evidence"]["owner"]["models"]["mimo9b"][field]="4"*64
            self.assertIsNone(ablation.evaluate(a,b,**changed)["comparison"]["jobs_per_s_ratio"])
        changed=copy.deepcopy(kw);changed["right_evidence"]["effective_settings"]["max_tokens"]=999
        self.assertIsNone(ablation.evaluate(a,b,**changed)["comparison"]["jobs_per_s_ratio"])
        changed=dict(kw,right_values=[128,32])
        self.assertIsNone(ablation.evaluate(a,b,**changed)["comparison"]["jobs_per_s_ratio"])
        changed=dict(kw,right_evidence=None)
        self.assertIsNone(ablation.evaluate(a,b,**changed)["comparison"]["jobs_per_s_ratio"])

    def test_actual_wrong_answer_missing_reasoning_and_cpu600_refused(self):
        _,a=self.invoke();_,bad=self.invoke(maximum=128,reasoning=64,answer="40%")
        for b in (bad,self.invoke(maximum=128,reasoning=64,reported_reasoning=None)[1],
                       self.invoke(maximum=128,reasoning=64,cpu="600000 100000")[1]):
            out=ablation.evaluate(a,b,factor="budget_pair",left_values=[64,32],right_values=[128,64],
               left_evidence=self.binding(a,"budget_pair"),right_evidence=self.binding(b,"budget_pair"))
            self.assertIsNone(out["comparison"]["jobs_per_s_ratio"],out)
        self.assertIsNone(same.evaluate(a,b,left_binding=self.binding(a,"budget_pair")["owner"],
                  right_binding=self.binding(b,"budget_pair")["owner"])["comparison"]["jobs_per_s_ratio"])

    def test_sampling_threads_and_undeclared_context(self):
        _,a=self.invoke();_,b=self.invoke(temperature=.5)
        out=ablation.evaluate(a,b,factor="sampling.temperature",left_values=.4,right_values=.5,
            left_evidence=self.binding(a,"sampling.temperature"),right_evidence=self.binding(b,"sampling.temperature"))
        self.assertIsNotNone(out["comparison"]["jobs_per_s_ratio"],out)
        _,b=self.invoke()
        # Distinct report bytes represent separate synthetic observations.
        b["generation_elapsed_s"]=a["generation_elapsed_s"]+.001
        out=ablation.evaluate(a,b,factor="threads",left_values=6,right_values=4,
            left_evidence=self.binding(a,"threads"),right_evidence=self.binding(b,"threads",execution={"threads":4}))
        self.assertIsNotNone(out["comparison"]["jobs_per_s_ratio"],out)
        out=ablation.evaluate(a,b,factor="threads",left_values=6,right_values=4,
            left_evidence=self.binding(a,"threads"),right_evidence=self.binding(b,"threads",execution={"threads":4,"threads_batch":4}))
        self.assertIsNone(out["comparison"]["jobs_per_s_ratio"])

    def test_cache_gate_source_and_exact_cpu_readback_contradiction(self):
        _,a=self.invoke();_,b=self.invoke(cache="on")
        kw={"factor":"cache_prompt","left_values":False,"right_values":True,
            "left_evidence":self.binding(a,"cache_prompt"),"right_evidence":self.binding(b,"cache_prompt")}
        out=ablation.evaluate(a,b,**kw)
        self.assertIsNotNone(out["comparison"]["provider_decode_tokens_per_s_ratio"],out)
        bad=copy.deepcopy(b);bad["metrics"]["cached_prompt_tokens"]=None
        out=ablation.evaluate(a,bad,**dict(kw,right_evidence=self.binding(bad,"cache_prompt")))
        self.assertIsNone(out["comparison"]["jobs_per_s_ratio"])
        _,b=self.invoke()
        b["generation_elapsed_s"]=a["generation_elapsed_s"]+.002
        out=ablation.evaluate(a,b,factor="gate_source",left_values="a"*64,right_values="9"*64,
            left_evidence=self.binding(a,"gate_source"),right_evidence=self.binding(b,"gate_source",gate="9"*64))
        self.assertIsNotNone(out["comparison"]["jobs_per_s_ratio"],out)
        _,old=self.invoke(cpu="600000 100000")
        v=same.evaluate(a,old,left_binding=self.binding(a,"threads")["owner"],
            right_binding=self.binding(old,"threads")["owner"])
        self.assertTrue(v["requested_workload_match"])
        self.assertEqual(v["right"]["cpu_observation"],"NATIVE_CPU_READBACK_CONTRADICTS_FORMAL")
        self.assertIsNone(v["comparison"]["jobs_per_s_ratio"])

    def test_cache_ablation_requires_exact_off_zero_on_positive_and_processed_partition(self):
        _,off=self.invoke(cache="off");_,on=self.invoke(cache="on")
        self.assertEqual(off["cache_observation"]["provider_prefill_processed_tokens"],3000)
        self.assertEqual(on["cache_observation"]["provider_prefill_processed_tokens"],2900)
        self.assertTrue(off["cache_observation_gate_binding"]);self.assertTrue(on["cache_observation_gate_binding"])
        self.assertIsNone(on["cache_observation"]["physical_kv_bytes"])
        def evaluate(a,b):return ablation.evaluate(a,b,factor="cache_prompt",left_values=False,right_values=True,
            left_evidence=self.binding(a,"cache_prompt"),right_evidence=self.binding(b,"cache_prompt"))
        good=evaluate(off,on)["comparison"]
        self.assertIsNotNone(good["jobs_per_s_ratio"])
        self.assertEqual(good["prefill_processed_tokens_delta_right_minus_left"],-100)
        self.assertEqual(good["provider_prefill_time_ratio"],1.0)
        code,wrong_off=self.invoke(cache="off",cached_override=100);self.assertNotEqual(code,0)
        self.assertTrue(wrong_off["fixed_answer_check_pass"])
        _,cold_on=self.invoke(cache="on",cached_override=0)
        self.assertIsNone(evaluate(wrong_off,cold_on)["comparison"]["jobs_per_s_ratio"])
        self.assertIsNone(evaluate(off,cold_on)["comparison"]["jobs_per_s_ratio"])
        code,partition_bad=self.invoke(cache="on",processed_override=3000);self.assertNotEqual(code,0)
        self.assertIsNone(evaluate(off,partition_bad)["comparison"]["jobs_per_s_ratio"])
        changed=copy.deepcopy(on);changed["cache_observation"]["provider_prefill_processed_tokens"]=1
        self.assertIsNone(evaluate(off,changed)["comparison"]["jobs_per_s_ratio"])
        old=copy.deepcopy(on);old.pop("cache_observation");old.pop("cache_observation_gate_binding")
        self.assertIsNone(evaluate(off,old)["comparison"]["jobs_per_s_ratio"])

    def test_legacy_roles_and_cpu_factor_explicitly_unqualified(self):
        legacy={"probe":"OLD_GATE_BASELINE","source_sha256":same.HISTORICAL_MIMO_SOURCE,"case_fixture_sha256":probe._probe_case("fixed_percentage_chain_v1")[3],
                "fixed_profile_max_tokens":64,"fixed_profile_reasoning_budget_requested":32,
                "actual_parent_cpu_percent":600,"http_status":200,"result":"NOT_PROVEN_NO_RETRY"}
        self.assertEqual(same.summarize(legacy)["jobs"][0]["model"],"mimo9b")
        for role in ("deepseek4b","qwen38"):
            v=same.summarize(dict(legacy,model_role=role))
            self.assertEqual(v["jobs"][0]["model"],role);self.assertFalse(v["quality_complete"])
        with self.assertRaisesRegex(ValueError,"UNKNOWN_LEGACY_MODEL_ROLE"):
            same.summarize(dict(legacy,model_role="unregistered"))
        with self.assertRaisesRegex(ValueError,"UNKNOWN_LEGACY_MODEL_ROLE"):
            same.summarize(dict(legacy,source_sha256="7"*64))
        _,n=self.invoke()
        out=ablation.evaluate(legacy,n,factor="parent_cpu_percent",left_values=600,right_values=800)
        self.assertIsNone(out["comparison"]["jobs_per_s_ratio"])

    def test_context_kv_and_thread_pair_factors_only(self):
        _,a=self.invoke();_,b=self.invoke(context=4096)
        out=ablation.evaluate(a,b,factor="context_tokens",left_values=8192,right_values=4096,
            left_evidence=self.binding(a,"context_tokens"),right_evidence=self.binding(b,"context_tokens"))
        self.assertIsNotNone(out["comparison"]["jobs_per_s_ratio"],out)
        _,b=self.invoke();b["generation_elapsed_s"]=a["generation_elapsed_s"]+.003
        out=ablation.evaluate(a,b,factor="kv_cache_types",left_values=["q8_0","q8_0"],right_values=["q4_0","q4_0"],
            left_evidence=self.binding(a,"kv_cache_types"),right_evidence=self.binding(b,"kv_cache_types",execution={"cache_type_k":"q4_0","cache_type_v":"q4_0"}))
        self.assertIsNotNone(out["comparison"]["provider_decode_tokens_per_s_ratio"],out)
        self.assertIsNone(out["right"]["physical_kv_bytes"])
        out=ablation.evaluate(a,b,factor="threads_pair",left_values=[6,6],right_values=[4,4],
            left_evidence=self.binding(a,"threads_pair"),right_evidence=self.binding(b,"threads_pair",execution={"threads":4,"threads_batch":4}))
        self.assertIsNotNone(out["comparison"]["jobs_per_s_ratio"],out)
