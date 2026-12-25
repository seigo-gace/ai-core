"""Source/fixture qualification only; no Docker starts or model loading."""
import copy
from pathlib import Path
import tempfile
import threading
import time
import unittest
import yaml

from runtime.model_gate import AdmissionError, Coordinator, load_policy, model_specs_from_compose
from runtime.personal_inference_profile import (
    BENCHMARK_CANDIDATES, PERSONAL_IDENTITIES, personal_capacity_observation,
    personal_lease_conflict, validate_personal_inference_profile,
    validate_personal_model_spec,
)


def specs():
    # Fictional capacities only; no fixture value represents the user's Host.
    return {
        model: {"model_id": model_id, "gate_port": port, "service": model,
                "warm": False, "cpu_limit": 6 if model == "mimo9b" else 3,
                "memory_limit_bytes": (12 if model == "mimo9b" else 6)*1024**3}
        for model, (model_id, port) in PERSONAL_IDENTITIES.items()
    }


def profile(model, purpose="analysis", payload=None, budget_mode="explicit"):
    return validate_personal_inference_profile(model, purpose, payload or {}, {"budget_mode": budget_mode})


class ProfileTests(unittest.TestCase):
    def test_all_models_validate_exact_source_identity_without_weight_claim(self):
        for model, spec in specs().items():
            with self.subTest(model=model):
                out = validate_personal_model_spec(model, spec)
                self.assertEqual(out["weight_status"], "NOT_VERIFIED")
                self.assertEqual(out["template_status"], "NOT_VERIFIED")
                with self.assertRaisesRegex(ValueError, "PERSONAL_PROFILE_ROUTE_MISMATCH"):
                    validate_personal_model_spec(model, {**spec, "model_id": "/models/wrong.gguf"})
                with self.assertRaisesRegex(ValueError, "PERSONAL_PROFILE_ROUTE_MISMATCH"):
                    validate_personal_model_spec(model, {**spec, "gate_port": spec["gate_port"]+1})

    def test_experiment_candidates_are_not_injected_or_claimed_effective(self):
        for model in PERSONAL_IDENTITIES:
            with self.subTest(model=model):
                payload = {"temperature": 0, "messages": [{"role":"user","content":"fixture not copied"}]}
                copy_before = copy.deepcopy(payload)
                out = profile(model, payload=payload)
                self.assertEqual(payload, copy_before)
                self.assertEqual(out["sampling_requested"]["temperature"], 0)
                self.assertIsNone(out["sampling_requested"]["top_p"])
                self.assertIsNone(out["thinking_requested"])
                self.assertIsNone(out["cache_prompt_requested"])
                self.assertEqual(out["settings_application_status"], "UNCONFIRMED")
                self.assertNotIn("fixture not copied", str(out))
                self.assertIn(model, BENCHMARK_CANDIDATES)

    def test_dasd_official_request_keeps_advisory_native_thinking_no_default(self):
        body={"temperature":1,"top_p":1,"chat_template_kwargs":{"enable_thinking":True,"arbitrary_unlogged":"fixture"},"reasoning_budget_tokens":3328}
        out=profile("dasd4b","advisory",body)
        self.assertEqual(out["profile_id"],"personal/dasd4b/official-native-request/v1")
        self.assertTrue(out["thinking_requested"])
        self.assertEqual(out["settings_application_status"],"UNCONFIRMED")
        self.assertNotIn("arbitrary_unlogged",str(out))
        with self.assertRaisesRegex(ValueError,"DASD_THINKING_REQUIRED"):
            profile("dasd4b","advisory",{"chat_template_kwargs":{"enable_thinking":False}})

    def test_qwen_research_and_review_profiles_are_distinct_labels_not_independence(self):
        payload={"temperature":0.6,"top_p":0.95,"top_k":20,"presence_penalty":0.5,
                 "cache_prompt":False,"chat_template_kwargs":{"enable_thinking":True}}
        research=profile("qwen38","research",payload)
        review=profile("qwen38","review",payload)
        self.assertNotEqual(research["profile_id"],review["profile_id"])
        self.assertEqual(research["sampling_requested"],review["sampling_requested"])
        self.assertFalse(review["cache_prompt_requested"])
        self.assertEqual(review["settings_application_status"],"UNCONFIRMED")
        self.assertNotIn("independence",review)

    def test_only_existing_mimo_auto_policy_may_be_requested(self):
        self.assertEqual(profile("mimo9b",budget_mode="auto")["settings_application_status"],"UNCONFIRMED")
        for model in ("deepseek4b","qwen38","dasd4b"):
            with self.assertRaisesRegex(ValueError,"PERSONAL_PROFILE_AUTO_UNQUALIFIED"):
                profile(model,budget_mode="auto")

    def test_invalid_settings_are_not_coerced_or_leaked(self):
        for field,value in (("temperature",True),("temperature",float("nan")),
                            ("temperature",10**500),("top_p",1.2),("top_k",0.5),
                            ("seed",True),("presence_penalty",-3),("repeat_penalty",0),
                            ("cache_prompt","true")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,"PERSONAL_PROFILE_"):
                profile("deepseek4b",payload={field:value})
        with self.assertRaisesRegex(ValueError,"THINKING_INVALID"):
            profile("mimo9b",payload={"chat_template_kwargs":{"enable_thinking":"true"}})
        with self.assertRaisesRegex(ValueError,"THINKING_CONFLICT"):
            profile("mimo9b",payload={"chat_template_kwargs":{"enable_thinking":False},"reasoning_budget_tokens":200})
        with self.assertRaisesRegex(ValueError,"REQUEST_INVALID"):
            profile("mimo9b","invalid purpose")

    def test_capacity_observation_keeps_resident_ram_and_active_cpu_separate(self):
        out=personal_capacity_observation(specs(),max_resident=3,max_active=2)
        self.assertEqual(out["active_cpu_upper_bound"],6)
        self.assertEqual(out["resident_ram_upper_bound_bytes"],24*1024**3)
        self.assertIn(["mimo9b"],out["permitted_active_sets"])
        self.assertFalse(any("mimo9b" in r and len(r)>1 for r in out["permitted_active_sets"]))
        self.assertEqual(out["host_status"],"NOT_VERIFIED")

    def test_lease_helper_is_conservative_about_orphans_and_transitions(self):
        self.assertEqual(personal_lease_conflict("mimo9b",["qwen38"]),"GLOBAL_CONCURRENCY_LIMIT")
        self.assertEqual(personal_lease_conflict("qwen38",[],["mimo9b"]),"GLOBAL_CONCURRENCY_LIMIT")
        self.assertEqual(personal_lease_conflict("qwen38",[],[],["mimo9b"]),"GLOBAL_CONCURRENCY_LIMIT")
        self.assertEqual(personal_lease_conflict("mimo9b",["mimo9b"]),"MODEL_CONCURRENCY_LIMIT")
        self.assertEqual(personal_lease_conflict("dasd4b",["qwen38","deepseek4b"]),"GLOBAL_CONCURRENCY_LIMIT")
        self.assertIsNone(personal_lease_conflict("dasd4b",["qwen38"]))
        self.assertIsNone(personal_lease_conflict("coder",["qwen35"]))


class FakeDriver:
    def __init__(self, loaded=(), block_start=None):
        self.loaded=set(loaded)
        self.ops=[]
        self.block_start=block_start
        self.start_seen=threading.Event()
        self.allow_start=threading.Event()
    def running(self,spec):
        return spec["service"] in self.loaded
    def healthy(self,spec):
        return self.running(spec)
    def start(self,spec):
        name=spec["service"]
        self.ops.append(("start",name))
        if name == self.block_start:
            self.start_seen.set()
            if not self.allow_start.wait(2):
                raise RuntimeError("fixture start was not released")
        self.loaded.add(name)
    def stop(self,spec):
        self.ops.append(("stop",spec["service"]))
        self.loaded.discard(spec["service"])


def coord(driver, opt_in=True):
    return Coordinator(specs(),driver,max_loaded=3,max_active=2,personal_model_resource_profile=opt_in)


class CoordinatorProfileTests(unittest.TestCase):
    def test_owner_opt_in_is_separate_and_legacy_policy_default_unchanged(self):
        driver=FakeDriver(("mimo9b","qwen38"))
        c=coord(driver,False)
        with c.lease("mimo9b"), c.lease("qwen38"):
            self.assertEqual(sum(c.active.values()),2)
        active=coord(driver,True)
        with active.lease("mimo9b"):
            with self.assertRaisesRegex(AdmissionError,"GLOBAL_CONCURRENCY_LIMIT"):
                active.acquire("qwen38")
            self.assertEqual(sum(active.active.values()),1)
            self.assertEqual(driver.ops,[])
        with active.lease("qwen38"):
            self.assertEqual(active.active["qwen38"],1)

    def test_two_different_4bs_and_release_no_9b_overlap(self):
        driver=FakeDriver(("qwen38","deepseek4b","mimo9b"))
        c=coord(driver)
        with c.lease("qwen38"), c.lease("deepseek4b"):
            self.assertEqual(sum(c.active.values()),2)
            with self.assertRaisesRegex(AdmissionError,"GLOBAL_CONCURRENCY_LIMIT"):
                c.acquire("mimo9b")
            with self.assertRaisesRegex(AdmissionError,"GLOBAL_CONCURRENCY_LIMIT"):
                c.acquire("dasd4b")
        with c.lease("mimo9b"):
            self.assertEqual(sum(c.active.values()),1)
        self.assertEqual(sum(c.active.values()),0)
        self.assertEqual(driver.ops,[])

    def test_cold_mimo_transition_blocks_other_product_ready_inference_and_releases(self):
        d=FakeDriver(("qwen38",),"mimo9b")
        c=coord(d); errors=[]
        def acquire():
            try:
                with c.lease("mimo9b"):
                    self.assertEqual(c.active["mimo9b"],1)
            except BaseException as error:
                errors.append(error)
        thread=threading.Thread(target=acquire)
        thread.start()
        try:
            self.assertTrue(d.start_seen.wait(1))
            with self.assertRaisesRegex(AdmissionError,"GLOBAL_CONCURRENCY_LIMIT"):
                c.acquire("qwen38")
            self.assertEqual(c.active["qwen38"],0)
        finally:
            d.allow_start.set()
            thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors,[])
        self.assertEqual(c.transitioning,set())
        self.assertEqual(sum(c.active.values()),0)
        with c.lease("qwen38"):
            self.assertEqual(c.active["qwen38"],1)

    def test_inflight_cold_start_failure_releases_reservation(self):
        d=FakeDriver(("qwen38",),"mimo9b")
        c=coord(d); errors=[]
        def fail_start(spec):
            d.ops.append(("start",spec["service"]))
            d.start_seen.set()
            d.allow_start.wait(2)
            if spec["service"]=="mimo9b":
                raise RuntimeError("fixture start failure")
            d.loaded.add(spec["service"])
        d.start=fail_start
        def acquire():
            try:
                c.acquire("mimo9b")
            except BaseException as error:
                errors.append(error)
        thread=threading.Thread(target=acquire);thread.start()
        try:
            self.assertTrue(d.start_seen.wait(1))
            with self.assertRaisesRegex(AdmissionError,"GLOBAL_CONCURRENCY_LIMIT"):
                c.acquire("qwen38")
        finally:
            d.allow_start.set();thread.join(3)
        self.assertEqual(len(errors),1)
        self.assertEqual(c.transitioning,set())
        self.assertEqual(sum(c.active.values()),0)
        with c.lease("qwen38"):
            self.assertEqual(c.active["qwen38"],1)

    def test_foreign_client_queue_waits_for_exclusive_mimo_then_obtains_lease(self):
        d=FakeDriver(("mimo9b","qwen38"))
        c=coord(d);errors=[];entered=threading.Event()
        def wait():
            try:
                with c.lease("qwen38",wait_seconds=2,client="second-product"):
                    entered.set()
                    self.assertEqual(c.active["mimo9b"],0)
            except BaseException as error:
                errors.append(error)
        with c.lease("mimo9b",client="first-product"):
            thread=threading.Thread(target=wait);thread.start()
            deadline=time.monotonic()+1
            while not c.waiters and time.monotonic()<deadline:time.sleep(0.01)
            self.assertTrue(c.waiters)
            self.assertFalse(entered.is_set())
            self.assertEqual(c.active["qwen38"],0)
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertTrue(entered.is_set())
        self.assertEqual(errors,[])
        self.assertEqual(sum(c.active.values()),0)

    def test_orphaned_mimo_blocks_other_model_without_physical_effect(self):
        d=FakeDriver(("mimo9b","qwen38"))
        c=coord(d);c.orphaned.add("mimo9b")
        with self.assertRaisesRegex(AdmissionError,"GLOBAL_CONCURRENCY_LIMIT"):
            c.acquire("qwen38")
        self.assertEqual(d.ops,[])
        self.assertEqual(sum(c.active.values()),0)

    def test_conflicting_handoff_cold_reservation_refused_before_start(self):
        d=FakeDriver(("mimo9b",))
        c=coord(d)
        with c.lease("mimo9b"):
            with self.assertRaisesRegex(AdmissionError,"GLOBAL_CONCURRENCY_LIMIT"):
                c.handoff_begin("mimo9b","qwen38","fixture")
            self.assertIsNone(c.handoff)
            self.assertEqual(d.ops,[])

    def test_owner_policy_checks_exact_personal_models_and_limits_only_on_opt_in(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"policy.yaml"; cfg=Path(d)/"compose.yaml"
            base={"schema":"ai-core/model-policy/v1","max_resident":3,"max_active":2,
                  "idle_seconds":120,"models":{m:{"gate_port":s["gate_port"],"warm":False} for m,s in specs().items()},
                  "personal_model_resource_profile":True}
            p.write_text(yaml.safe_dump(base))
            self.assertTrue(load_policy(p)["personal_model_resource_profile"])
            services={m:{"command":["-m",s["model_id"],"--cache-ram","1024"],"ports":[f"127.0.0.1:{s['gate_port']+100}:8080"],"mem_limit":"4g","cpus":2} for m,s in specs().items()}
            cfg.write_text(yaml.safe_dump({"services":services}))
            self.assertEqual(set(model_specs_from_compose(cfg,load_policy(p))),set(PERSONAL_IDENTITIES))
            for change in ("max_active","wrong_port","nonpersonal","wrong_type"):
                invalid=copy.deepcopy(base)
                if change=="max_active":invalid["max_active"]=3
                elif change=="wrong_port":invalid["models"]["qwen38"]["gate_port"]=19188
                elif change=="nonpersonal":invalid["models"]["coder"]=invalid["models"].pop("qwen38")
                else:invalid["personal_model_resource_profile"]="true"
                p.write_text(yaml.safe_dump(invalid))
                with self.subTest(change=change),self.assertRaisesRegex(ValueError,"INVALID_PERSONAL_RESOURCE_PROFILE"):
                    load_policy(p)
            p.write_text(yaml.safe_dump(base))
            services["dasd4b"]["command"][1]="/models/wrong.gguf"
            cfg.write_text(yaml.safe_dump({"services":services}))
            with self.assertRaisesRegex(ValueError,"PERSONAL_PROFILE_ROUTE_MISMATCH"):
                model_specs_from_compose(cfg,load_policy(p))
