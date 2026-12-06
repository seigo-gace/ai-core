"""Independent evaluator math and actual isolated PEFT load/rollback.
No real Qwen weight load, no optimizer, no formal training receipts.
"""
import hashlib,json,tempfile,unittest
from pathlib import Path
from runtime.adapter_evaluation import (AdapterTarget,AdapterRuntime,verify_loaded_adapter,
             paired_result,score_cases,validate_plan,compare_scores,ReceiptError,digest)
from runtime.adapter_receipts import CandidateBinding,file_hash

class EvaluationTests(unittest.TestCase):
    def plan(self):
        return {"min_families":2,"min_cases":4,"seed":42,"bootstrap_rounds":1000,"margin":0.1,
                "min_improvement":0.1}
    def test_paired_family_cluster_and_critical_gate(self):
        rows=[{"family_id":f,"candidate":1,"baseline":0,"critical":True}
              for f in ("a","a","b","b")]
        self.assertTrue(paired_result(rows,self.plan())["passed"])
        rows[0]["candidate"]=0
        self.assertFalse(paired_result(rows,self.plan())["passed"])
        with self.assertRaisesRegex(ReceiptError,"SAMPLE_NOT_PROVEN"):
            paired_result(rows[:2],self.plan())
    def test_oracle_evidence_is_required_and_answers_not_in_rows(self):
        plan={"oracle_sha256":"a"*64,"max_new_tokens":16}
        cases=[{"case_id":"x","family_id":"a","category":"test","critical":False,"oracle_ref":"b"*64,
                "messages":[{"role":"user","content":"test"}]}]
        def oracle(sha,ref,answer):
            self.assertEqual((sha,ref),("a"*64,"b"*64))
            return {"passed":answer=="ok","evidence_sha256":digest({"answer":answer})}
        rows=score_cases(cases,plan,lambda m,n:"ok",oracle)
        self.assertEqual(rows[0]["passed"],1);self.assertNotIn("answer",rows[0])
        with self.assertRaisesRegex(ReceiptError,"ORACLE_RECEIPT_INVALID"):
            score_cases(cases,plan,lambda m,n:"ok",lambda *args:{"passed":True})
    def test_formal_evaluation_measures_actual_inference_separately_from_oracle(self):
        from unittest.mock import patch
        plan={**self.plan(),"oracle_sha256":"a"*64,"max_new_tokens":16,
              "strata":{"test":{"min_cases":4,"min_families":2,"margin":0.1,"min_improvement":0.0}}}
        cases=[{"case_id":str(i),"family_id":str(i%2),"category":"test","critical":False,
                "oracle_ref":"b"*64,"messages":[{"role":"user","content":"test "+str(i)}]} for i in range(4)]
        def infer(messages,n,*,measure):
            self.assertTrue(measure)
            return {"answer":"ok","finish_reason":"stop","prompt_tokens":7,"generated_tokens":2,"generation_seconds":0.5}
        def oracle(*args):return {"passed":True,"evidence_sha256":"a"*64}
        with patch("runtime.adapter_evaluation.time.perf_counter",side_effect=[0,1,2,3,4,5,6,7]):
            rows=score_cases(cases,plan,infer,oracle,measure=True)
        self.assertEqual(rows[0]["inference"]["wall_seconds"],1)
        self.assertNotIn("answer",rows[0]["inference"])
        result=compare_scores(rows,rows,plan)
        self.assertEqual(result["performance"]["baseline"]["generated_tokens_per_second"],4)
        self.assertEqual(result["performance"]["wall_speed_ratio"],1)
        self.assertEqual(result["performance"]["candidate"]["generated_tokens"],8)
        with self.assertRaisesRegex(ReceiptError,"MEASUREMENT_MISSING"):
            compare_scores(rows,[{k:v for k,v in row.items() if k!="inference"} for row in rows],plan)
        with self.assertRaisesRegex(ReceiptError,"MEASUREMENT_INVALID"):
            compare_scores(rows,[{**row,"inference":{**row["inference"],"generation_seconds":2}} for row in rows],plan)

    def test_sealed_holdout_must_differ_from_dev_and_be_exact(self):
        import time
        binding=CandidateBinding("fixture","fixture","rev","v","a"*64,"b"*64)
        cases=[{"case_id":str(i),"family_id":str(i%2),"category":"test","messages":[{"role":"user","content":"q"+str(i)}],
                "oracle_ref":"c"*64,"critical":False} for i in range(4)]
        owner={"dataset_digest":"d"*64,"holdout_digest":"e"*64}
        plan={"schema":"gace.ai-core.independent-eval/v1","binding_digest":binding.binding_digest,
              "dataset_digest":owner["dataset_digest"],"holdout_digest":digest(cases),"split":"FINAL",
              "oracle_sha256":"f"*64,"family_isolation_sha256":"1"*64,"power_evidence_sha256":"2"*64,
              "approval_sha256":"3"*64,"evaluator_revision":file_hash(Path(__file__).resolve().parents[1]/"runtime/adapter_evaluation.py"),
              "max_new_tokens":8,"max_prompt_tokens":4096,
              "reference_binding_digest":None,"reference_artifact_sha256":None,
              "strata":{"test":{"min_cases":4,"min_families":2,"margin":0.1,"min_improvement":0.1}},
              "expires_at":int(time.time())+30,**self.plan()}
        validate_plan(plan,binding,owner,cases,digest(plan),int(time.time()))
        with self.assertRaisesRegex(ReceiptError,"PLAN_NOT_ADMITTED"):
            validate_plan(plan,binding,{**owner,"holdout_digest":digest(cases)},cases,digest(plan),int(time.time()))
        with self.assertRaisesRegex(ReceiptError,"PLAN_NOT_ADMITTED"):
            validate_plan(plan,binding,owner,cases,"0"*64,int(time.time()))

    def test_stratum_regression_and_misaligned_cases_never_pass(self):
        plan={**self.plan(),"strata":{
            "new":{"min_cases":2,"min_families":2,"margin":0.1,"min_improvement":0.1},
            "old":{"min_cases":2,"min_families":2,"margin":0.1,"min_improvement":0.0}}}
        base=[];candidate=[]
        for i,category in enumerate(("new","new","old","old")):
            row={"case_id":str(i),"family_id":str(i),"category":category,"critical":False,
                 "evidence_sha256":"a"*64,"answer_sha256":"b"*64}
            base.append({**row,"passed":int(category=="old")})
            candidate.append({**row,"passed":int(category=="new")})
        self.assertFalse(compare_scores(base,candidate,plan)["passed"])
        with self.assertRaisesRegex(ReceiptError,"PAIR_BINDING_INVALID"):
            compare_scores(base,list(reversed(candidate)),plan)

class ActualPeftLoadTests(unittest.TestCase):
    def test_loaded_tensor_readback_and_rollback_no_optimizer(self):
        import torch
        from transformers import LlamaConfig,LlamaForCausalLM
        from peft import LoraConfig,get_peft_model,TaskType
        torch.set_num_threads(1)
        config=LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
                           num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2)
        base_loads=[]
        def base():
            base_loads.append(True)
            torch.manual_seed(11);return LlamaForCausalLM(config)
        def smoke(model):
            with torch.inference_mode():
                out=model(input_ids=torch.tensor([[1,2,3]])).logits
            self.assertTrue(torch.isfinite(out).all())
            return hashlib.sha256(out.detach().cpu().numpy().tobytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            targets=[]
            for i in (1,2):
                base_model=base()
                torch.manual_seed(i)
                model=get_peft_model(base_model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=2,lora_alpha=4,
                          target_modules=["q_proj"],init_lora_weights=False))
                model.peft_config["default"].base_model_name_or_path="fixture/tiny"
                model.peft_config["default"].revision="fixture-revision"
                folder=root/str(i);model.save_pretrained(folder,safe_serialization=True)
                hashes={n:file_hash(folder/n) for n in ("adapter_config.json","adapter_model.safetensors")}
                targets.append(AdapterTarget(folder,"fixture/tiny","fixture-revision",digest(hashes)))
                del model,base_model
            self.assertNotEqual(targets[0].artifact_sha256,targets[1].artifact_sha256)
            rt=AdapterRuntime(model_id="fixture/tiny",revision="fixture-revision",
                base_manifest_sha256="a"*64,load_base=base,smoke=smoke,fence=lambda:True)
            try:
                baseline=rt.load()
                calls=len(base_loads)
                old=rt.load(targets[0],reuse_verified_base=True)
                self.assertEqual(len(base_loads),calls)
                self.assertNotEqual(old["runtime_id"],baseline["runtime_id"])
                self.assertEqual(rt.readback(),old)
                candidate=rt.load(targets[1],reuse_verified_base=True)
                self.assertEqual(len(base_loads),calls+1)
                self.assertNotEqual(candidate["artifact_sha256"],old["artifact_sha256"])
                self.assertNotEqual(candidate["smoke_sha256"],old["smoke_sha256"])
                self.assertEqual(rt.readback(),candidate)
                # A fresh independent load must produce identical inference.
                fresh=rt.load(targets[1])
                self.assertEqual(fresh["smoke_sha256"],candidate["smoke_sha256"])
                self.assertEqual(verify_loaded_adapter(rt.model,targets[1]),targets[1].artifact_sha256)
                restored=rt.restore(targets[0],old)
                self.assertEqual(restored["artifact_sha256"],old["artifact_sha256"])
                self.assertEqual(restored["smoke_sha256"],old["smoke_sha256"])
                self.assertNotEqual(restored["runtime_id"],candidate["runtime_id"])
                (targets[1].path/"adapter_model.safetensors").write_bytes(b"tampered")
                with self.assertRaisesRegex(ReceiptError,"ARTIFACT_MISMATCH"):rt.load(targets[1])
                self.assertEqual(rt.readback(),restored)
            finally:rt.close()

class IndependentModelBoundaryTests(unittest.TestCase):
    def test_formal_evaluator_default_respects_three_core_allocation(self):
        import inspect
        from runtime.adapter_evaluation import make_qwen_runtime
        self.assertEqual(inspect.signature(make_qwen_runtime).parameters["cpu_threads"].default,3)

    def test_idle_resident_evaluation_guard_never_relaxes_training(self):
        from unittest.mock import patch
        from runtime.training_writer import TrainingWriter
        from runtime.model_gate import model_resource_lock,AdmissionError
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with model_resource_lock(root,initialize=True) as fd:
                import os
                st=os.fstat(fd);guard=TrainingWriter(root,fd,"coder","fixture",1024)
                live={"schema":1,"source_sha256":guard.source,"lock_device":st.st_dev,
                      "lock_inode":st.st_ino,"instance":"fixture-1","active":{k:0 for k in guard.policy},
                      "handoff":False,"pending":[],"transitioning":[],"resident":["qwen35","coder"],"queued":0}
                with patch("runtime.training_writer.live_status",return_value=live):
                    self.assertEqual(guard.check_gate(admission=True,allow_idle_residents=True),live)
                    with self.assertRaisesRegex(AdmissionError,"NOT_DRAINED"):guard.check_gate(admission=True)
                    live["active"]["coder"]=1
                    with self.assertRaisesRegex(AdmissionError,"NOT_DRAINED"):
                        guard.check_gate(admission=True,allow_idle_residents=True)
                    live["active"]["coder"]=0;live["queued"]=1
                    with self.assertRaisesRegex(AdmissionError,"WAITERS_PRESENT"):
                        guard.check_gate(admission=True,allow_idle_residents=True)
    def test_coder_evaluation_rejects_missing_actual_weights(self):
        import os
        from runtime.adapter_evaluation import make_qwen_runtime
        from runtime.qwen_distillation import CODER_MODEL,CODER_REVISION,DistillationError
        source=Path(os.environ["GACE_CODER_TOKENIZER"])
        # A real tokenizer/config, deliberately no model tensors. No actual
        # checkpoint is manufactured to satisfy the formal evaluation gate.
        import shutil
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"base";root.mkdir()
            for name in ("config.json","tokenizer.json","tokenizer_config.json"):
                shutil.copyfile(source/name,root/name)
            manifest=root.with_name(root.name+".manifest.json")
            manifest.write_text(json.dumps({"revision":CODER_REVISION,
                "sha256":{p.name:file_hash(p) for p in root.iterdir()}}))
            with self.assertRaisesRegex(DistillationError,"CHECKPOINT_FILES_INVALID"):
                make_qwen_runtime(checkpoint=root,revision=CODER_REVISION,manifest_sha256=file_hash(manifest),
                    fence=lambda:True,max_prompt_tokens=512,max_new_tokens=16,model_id=CODER_MODEL)

class EvaluationExecutionAdmissionTests(unittest.TestCase):
    def test_completed_historical_generation_is_evaluation_only(self):
        import os
        from runtime.adapter_evaluation import assert_completed_training_record
        from runtime.qwen_distillation import MODEL
        binding=CandidateBinding("prior",MODEL,"rev","v","a"*64,"b"*64)
        owner={"generation":3,"writer_id":"prior-writer","binding_sha256":"c"*64}
        prior={"state":"RELEASED","run_id":"prior","epoch":3,"writer_id":"prior-writer",
               "binding_sha256":"c"*64,"model":"qwen35","process_id":os.getpid()+1}
        current={**prior,"run_id":"next","epoch":4,"writer_id":"next-writer","binding_sha256":"d"*64,
                 "completed_runs":{"prior":{"generation":3,"binding_sha256":"c"*64,"model":"qwen35"}}}
        assert_completed_training_record(prior,binding,owner)
        assert_completed_training_record(current,binding,owner,allow_historical=True)
        with self.assertRaisesRegex(ReceiptError,"WRITER_BOUNDARY_REQUIRED"):
            assert_completed_training_record(current,binding,owner)
        for invalid in ({**current,"state":"ACTIVE"},{**current,"epoch":3},
                        {**current,"completed_runs":{}},
                        {**current,"completed_runs":{"prior":{"generation":3,"binding_sha256":"e"*64,"model":"qwen35"}}},
                        {**current,"completed_runs":{"prior":{"generation":3,"binding_sha256":"c"*64,"model":"coder"}}}):
            with self.assertRaisesRegex(ReceiptError,"WRITER_BOUNDARY_REQUIRED"):
                assert_completed_training_record(invalid,binding,owner,allow_historical=True)

    def test_busy_resource_does_not_reserve_inference_effect(self):
        from contextlib import contextmanager
        from unittest.mock import patch,Mock
        from runtime.adapter_evaluation import run_independent_evaluation
        from runtime.qwen_distillation import MODEL
        binding=CandidateBinding("fixture",MODEL,"rev","v","a"*64,"b"*64)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/"trained-receipt.json").write_text(json.dumps({"owner_binding":{"checkpoint_manifest_sha256":"c"*64}}))
            (root/"training-result.json").write_text(json.dumps({"examples":[]}))
            plan={"holdout_digest":"d"*64,"split":"ADOPTION","reference_binding_digest":None,
                  "max_prompt_tokens":32,"max_new_tokens":8}
            events=[]
            @contextmanager
            def busy(*args,**kwargs):
                raise ReceiptError("RESOURCE_BUSY")
                yield
            @contextmanager
            def acquired(*args,**kwargs):
                self.assertTrue(kwargs["allow_historical"])
                events.append("acquired")
                yield lambda: events.append("fenced")
            def reserve():events.append("reserved")
            def load(**kwargs):
                events.append("load")
                raise ReceiptError("FIXTURE_STOP_BEFORE_MODEL")
            kwargs=dict(folder=root,api_key="fixture",reservation_bytes=1024,run_dir=root,
                        binding=binding,checkpoint=root,expected_plan_digest="e"*64,
                        read_plan=lambda _:plan,read_cases=lambda *_:[],oracle=Mock(),before_inference=reserve)
            with patch("runtime.adapter_evaluation.read_published_trained"),patch("runtime.adapter_evaluation.validate_plan"),patch("runtime.adapter_evaluation.make_qwen_runtime",side_effect=load):
                with patch("runtime.adapter_evaluation.independent_resource",side_effect=busy):
                    with self.assertRaisesRegex(ReceiptError,"RESOURCE_BUSY"):run_independent_evaluation(**kwargs)
                    self.assertEqual(events,[])
                with patch("runtime.adapter_evaluation.independent_resource",side_effect=acquired):
                    with self.assertRaisesRegex(ReceiptError,"FIXTURE_STOP_BEFORE_MODEL"):run_independent_evaluation(**kwargs)
                    self.assertEqual(events,["acquired","fenced","reserved","load"])

class EvaluationEffectReadbackTests(unittest.TestCase):
    def test_existing_effect_recovers_only_exact_verified_receipt(self):
        from unittest.mock import patch,Mock
        from runtime.adapter_evaluation_owner import read_completed_evaluation_effect
        from runtime.training_control import reserve_intent
        binding=CandidateBinding("fixture","Qwen/Qwen3.5-4B","rev","v","a"*64,"b"*64)
        effect={"schema":"gace.ai-core.independent-effect/v1","approval_digest":"c"*64,
                "binding_digest":binding.binding_digest}
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);path=root/"effect.json";plan="d"*64
            args=(root,binding,plan,path,effect)
            with patch("runtime.adapter_evaluation_owner.read_evaluation_receipt") as reader:
                self.assertIsNone(read_completed_evaluation_effect(*args))
                reader.assert_not_called()
                reserve_intent(path,effect)
                with self.assertRaisesRegex(ReceiptError,"EFFECT_OUTCOME_UNCONFIRMED"):
                    read_completed_evaluation_effect(*args)
                reader.assert_not_called()
                good="e"*64;other="f"*64
                for key in (good,other):
                    (root/("independent-holdout-"+key+".json")).write_text("{}")
                proof=Mock()
                def verified(run,actual_binding,receipt_digest,plan_digest):
                    self.assertEqual((run,actual_binding,plan_digest),(root,binding,plan))
                    if receipt_digest!=good:raise ReceiptError("EVAL_RECEIPT_PLAN_MISMATCH")
                    return proof
                reader.side_effect=verified
                self.assertIs(read_completed_evaluation_effect(*args),proof)
                with self.assertRaisesRegex(ReceiptError,"EFFECT_BINDING_MISMATCH"):
                    read_completed_evaluation_effect(root,binding,plan,path,{**effect,"approval_digest":"0"*64})
                reader.side_effect=None;reader.return_value=proof
                with self.assertRaisesRegex(ReceiptError,"EFFECT_OUTCOME_UNCONFIRMED"):
                    read_completed_evaluation_effect(*args)

class RuntimeArtifactReceiptTests(unittest.TestCase):
    def test_runtime_conversion_missing_formal_receipt_is_rejected(self):
        from runtime.adapter_evaluation import read_runtime_conversion
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            binding=CandidateBinding("fixture","Qwen/Qwen3.5-4B","rev","v","a"*64,"b"*64)
            with self.assertRaisesRegex(ReceiptError,"TRAINED_RECEIPT_MISSING"):
                read_runtime_conversion(root,binding,"c"*64,"d"*64,"e"*64)
            self.assertEqual(list(root.iterdir()),[])

class RuntimeBackendAdapterTests(unittest.TestCase):
    def test_scale_switch_actual_readback_and_busy_rejection(self):
        from unittest.mock import patch
        from runtime.model_gate import ExistingContainerDriver,AdmissionError
        d=ExistingContainerDriver("/tmp/unused")
        old=[{"id":0,"path":"/models/old.gguf","scale":1.0},
             {"id":1,"path":"/models/new.gguf","scale":0.0}]
        new=[{**old[0],"scale":0.0},{**old[1],"scale":1.0}]
        with patch.object(d,"adapter_state",side_effect=[old,new]),patch.object(d,"_backend_slots_idle",return_value=True),patch.object(d,"_adapter_request") as send:
            self.assertEqual(d.apply_adapter_state({},old,{0:0,1:1}),new)
            send.assert_called_once_with({},"POST","/lora-adapters",[{"id":0,"scale":0.0},{"id":1,"scale":1.0}])
        with patch.object(d,"adapter_state",return_value=old),patch.object(d,"_backend_slots_idle",return_value=False),patch.object(d,"_adapter_request") as send:
            with self.assertRaisesRegex(AdmissionError,"BUSY"):d.apply_adapter_state({},old,{0:0,1:1})
            send.assert_not_called()
        with patch.object(d,"adapter_state",return_value=old),patch.object(d,"_backend_slots_idle",return_value=True),patch.object(d,"_adapter_request") as send:
            with self.assertRaisesRegex(AdmissionError,"READBACK_MISMATCH"):d.apply_adapter_state({},old,{0:0,1:1})
            send.assert_called_once()
