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
        def base():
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
                old=rt.load(targets[0])
                candidate=rt.load(targets[1])
                self.assertNotEqual(candidate["artifact_sha256"],old["artifact_sha256"])
                self.assertNotEqual(candidate["smoke_sha256"],old["smoke_sha256"])
                self.assertEqual(rt.readback(),candidate)
                self.assertEqual(verify_loaded_adapter(rt.model,targets[1]),targets[1].artifact_sha256)
                restored=rt.restore(targets[0],old)
                self.assertEqual(restored["artifact_sha256"],old["artifact_sha256"])
                self.assertEqual(restored["smoke_sha256"],old["smoke_sha256"])
                self.assertNotEqual(restored["runtime_id"],candidate["runtime_id"])
                (targets[1].path/"adapter_model.safetensors").write_bytes(b"tampered")
                with self.assertRaisesRegex(ReceiptError,"ARTIFACT_MISMATCH"):rt.load(targets[1])
                self.assertEqual(rt.readback(),restored)
            finally:rt.close()
