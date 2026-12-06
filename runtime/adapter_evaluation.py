"""Independent offline evaluation and verified adapter load/rollback.

The trainer never receives ADOPTION/FINAL cases. No optimizer or provider
call here. Only the existing owner may supply a sealed evaluation plan,
oracle, and resource reservation. A local candidate load is not ACTIVE or
PROMOTED and cannot change production routing.
"""
from contextlib import contextmanager
from dataclasses import dataclass, asdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets
import time

from .adapter_receipts import (CandidateBinding,StageReceipt,ReceiptError,check,sha,digest,file_hash,
                               immutable_receipt,read_published_trained,inspect_acceptance)
from .training_writer import (TrainingWriter,resource_snapshot,read_record,GIB)
from .model_gate import model_resource_lock
from .qwen_distillation import verify_checkpoint,MODEL,CODER_MODEL

FILES=("adapter_config.json","adapter_model.safetensors")

@dataclass(frozen=True)
class AdapterTarget:
    path: Path
    model: str
    revision: str
    artifact_sha256: str

    def validate(self):
        root=Path(self.path)
        check(root.is_dir() and not root.is_symlink() and sha(self.artifact_sha256),
              "EVAL_ADAPTER_PATH_INVALID")
        hashes={n:file_hash(root/n) for n in FILES}
        check(digest(hashes)==self.artifact_sha256,"EVAL_ADAPTER_ARTIFACT_MISMATCH")
        config=json.loads((root/FILES[0]).read_bytes())
        check(config.get("base_model_name_or_path")==self.model and
              config.get("revision")==self.revision,"EVAL_ADAPTER_BASE_MISMATCH")
        return hashes

def verify_loaded_adapter(model,target):
    """Compare every actual PEFT tensor with the immutable adapter file."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    hashes=target.validate()
    saved=load_file(str(target.path/FILES[1]),device="cpu")
    actual=get_peft_model_state_dict(model,adapter_name="default")
    check(bool(saved) and set(actual)==set(saved),"EVAL_LOADED_TENSOR_KEYS_MISMATCH")
    for name,tensor in saved.items():
        loaded=actual[name].detach().cpu()
        check(loaded.dtype==tensor.dtype and loaded.shape==tensor.shape and
              torch.equal(loaded,tensor),"EVAL_LOADED_TENSOR_MISMATCH")
    check(target.validate()==hashes,"EVAL_ADAPTER_CHANGED_DURING_LOAD")
    return digest(hashes)

class AdapterRuntime:
    """One offline resident model. Loader is a trusted owner composition.
    Qwen formal entry below supplies a physically verified checkpoint loader.
    """
    def __init__(self,*,model_id,revision,base_manifest_sha256,load_base,smoke,fence):
        check(sha(base_manifest_sha256) and all(callable(v) for v in (load_base,smoke,fence)),
              "EVAL_RUNTIME_OWNER_REQUIRED")
        self.model_id=model_id;self.revision=revision;self.base_manifest_sha256=base_manifest_sha256
        self.load_base=load_base;self.smoke=smoke;self.fence=fence
        self.model=None;self.target=None;self.identity=None

    def close(self):
        self.model=None;self.target=None;self.identity=None;gc.collect()

    def load(self,target=None,*,reuse_verified_base=False):
        from peft import PeftModel
        self.fence()
        if target is not None:
            check(isinstance(target,AdapterTarget) and (target.model,target.revision)==(self.model_id,self.revision),
                  "EVAL_RUNTIME_MODEL_IDENTITY_MISMATCH")
            target.validate()
        # Only the already verified, unadapted resident base can be reused.
        # Never unload/merge an old adapter or reuse a failed/unknown model.
        reuse=(reuse_verified_base is True and target is not None and self.model is not None
               and self.target is None and self.identity is not None
               and self.identity["artifact_sha256"] is None)
        if reuse:
            self.readback()
            base=self.model
            self.model=None;self.target=None;self.identity=None
        else:
            self.close()
            base=None
        try:
            if base is None:base=self.load_base()
            self.fence()
            if target is not None:
                self.model=PeftModel.from_pretrained(base,target.path,is_trainable=False,
                                                    autocast_adapter_dtype=False)
                check(verify_loaded_adapter(self.model,target)==target.artifact_sha256,
                      "EVAL_RUNTIME_ARTIFACT_MISMATCH")
            else:self.model=base
            self.model.requires_grad_(False);self.model.eval()
            self.target=target
            self.fence()
            smoke=self.smoke(self.model)
            check(sha(smoke),"EVAL_RUNTIME_SMOKE_FAILED")
            self.fence()
            self.identity={"runtime_id":"offline-"+str(os.getpid())+"-"+secrets.token_hex(12),
                           "model":self.model_id,"revision":self.revision,
                           "base_manifest_sha256":self.base_manifest_sha256,
                           "artifact_sha256":None if target is None else target.artifact_sha256,
                           "smoke_sha256":smoke}
            return dict(self.identity)
        except BaseException:
            self.close()
            raise

    def readback(self):
        self.fence()
        check(self.model is not None and self.identity is not None,"EVAL_RUNTIME_NOT_LOADED")
        if self.target is not None:
            check(verify_loaded_adapter(self.model,self.target)==self.identity["artifact_sha256"],
                  "EVAL_RUNTIME_ARTIFACT_MISMATCH")
        check(not any(p.requires_grad for p in self.model.parameters()),"EVAL_RUNTIME_TRAINABLE_MODEL")
        self.fence()
        return dict(self.identity)

    def restore(self,target,expected):
        # Old identity is compared by physical base/adapter, not by old PID.
        try:
            result=self.load(target)
            keys=("model","revision","base_manifest_sha256","artifact_sha256","smoke_sha256")
            check(all(result[k]==expected[k] for k in keys),"EVAL_ROLLBACK_IDENTITY_MISMATCH")
            return result
        except BaseException as exc:
            self.close()
            raise ReceiptError("EVAL_ROLLBACK_FAILED") from exc

def assert_completed_training_record(record,binding,owner,*,allow_historical=False):
    """Only evaluate an immutable, completed generation under the current idle lock.
    Runtime conversion/load must still use the current released generation.
    """
    model_key="qwen35" if binding.model==MODEL else "coder"
    check(record is not None and record["state"]=="RELEASED" and
          record.get("process_id")!=os.getpid(),"EVAL_INDEPENDENT_WRITER_BOUNDARY_REQUIRED")
    current=(record["run_id"],record["epoch"],record["writer_id"],record["binding_sha256"],record.get("model"))
    expected=(binding.run_id,owner["generation"],owner["writer_id"],owner["binding_sha256"],model_key)
    if current==expected:return
    historical=record.get("completed_runs",{}).get(binding.run_id)
    check(allow_historical and record["epoch"]>owner["generation"] and
          historical=={"generation":owner["generation"],"binding_sha256":owner["binding_sha256"],"model":model_key},
          "EVAL_INDEPENDENT_WRITER_BOUNDARY_REQUIRED")

@contextmanager
def independent_resource(folder,api_key,reservation_bytes,run_dir,binding,*,allow_historical=False):
    """Reuse the existing kernel resource owner, not a second training journal."""
    check(type(reservation_bytes) is int and 0<reservation_bytes<34*GIB,
          "EVAL_RESOURCE_RESERVATION_INVALID")
    trained=read_published_trained(run_dir,binding,int(time.time()))
    owner=json.loads((Path(run_dir)/"trained-receipt.json").read_bytes())["owner_binding"]
    check(binding.model in (MODEL,CODER_MODEL),"EVAL_RUNTIME_MODEL_IDENTITY_MISMATCH")
    model_key="qwen35" if binding.model==MODEL else "coder"
    with model_resource_lock(folder,exclusive=True) as fd:
        # Idle residents need not be evicted just to evaluate if the existing
        # exclusive lease and measured parent reservation can contain both.
        guard=TrainingWriter(folder,fd,model_key,api_key,reservation_bytes)
        live=guard.check_gate(admission=True,allow_idle_residents=True)
        residents=tuple(sorted(live["resident"]))
        initial=resource_snapshot()
        check(initial["current"]+reservation_bytes<=initial["high"] and initial["swap"]==0 and
              initial["host_available"]>=reservation_bytes+4*GIB,"EVAL_RESOURCE_ADMISSION_DENIED")
        record=read_record(Path(folder)/"training-writer-v1.json")
        assert_completed_training_record(record,binding,owner,allow_historical=allow_historical)
        def fence():
            check(read_record(Path(folder)/"training-writer-v1.json")==record,
                  "EVAL_WRITER_GENERATION_CHANGED")
            d=guard.check_gate(allow_idle_residents=True)
            check(d["instance"]==live["instance"] and tuple(sorted(d["resident"]))==residents,
                  "EVAL_GATE_INSTANCE_CHANGED")
            s=resource_snapshot()
            check(s["current"]<=s["high"] and s["swap"]==0 and
                  s["oom"]==initial["oom"] and s["oom_kill"]==initial["oom_kill"],
                  "EVAL_RESOURCE_BOUNDARY_CHANGED")
            check(read_published_trained(run_dir,binding,int(time.time()))==trained,
                  "EVAL_TRAINED_RECEIPT_CHANGED")
            return True
        fence()
        yield fence
        fence()

def make_qwen_runtime(*,checkpoint,revision,manifest_sha256,fence,max_prompt_tokens,max_new_tokens,cpu_threads=3,model_id=MODEL):
    """Formal base loader: read exact checkpoint, tokenizer and actual tensors.
    Resource admission must precede this function. No real load in tests.
    """
    import torch
    from transformers import AutoTokenizer,Qwen3_5ForCausalLM
    check(model_id in (MODEL,CODER_MODEL),"EVAL_RUNTIME_MODEL_IDENTITY_MISMATCH")
    model_class=Qwen3_5ForCausalLM
    if model_id==CODER_MODEL:
        from transformers import Qwen2ForCausalLM
        model_class=Qwen2ForCausalLM
    root=Path(checkpoint);manifest_path=root.with_name(root.name+".manifest.json")
    check(file_hash(manifest_path)==manifest_sha256,"EVAL_BASE_MANIFEST_MISMATCH")
    manifest=json.loads(manifest_path.read_bytes())
    check(manifest.get("revision")==revision and type(cpu_threads) is int and 1<=cpu_threads<=6,
          "EVAL_BASE_REVISION_MISMATCH")
    fence();verify_checkpoint(root,revision,manifest["sha256"],model_id);fence()
    config=json.loads((root/"config.json").read_bytes())
    context=(config["text_config"] if model_id==MODEL else config).get("max_position_embeddings")
    check(type(context) is int and type(max_prompt_tokens) is int and type(max_new_tokens) is int and
          max_prompt_tokens>0 and max_new_tokens>0 and max_prompt_tokens+max_new_tokens<=context,
          "EVAL_APPROVED_CONTEXT_INVALID")
    torch.set_num_threads(cpu_threads)
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    def load_base():
        fence()
        check(file_hash(manifest_path)==manifest_sha256,"EVAL_BASE_MANIFEST_MISMATCH")
        verify_checkpoint(root,revision,manifest["sha256"],model_id)
        model,info=model_class.from_pretrained(root,local_files_only=True,
            trust_remote_code=False,use_safetensors=True,dtype=torch.float32,output_loading_info=True)
        check(not info.get("missing_keys") and not info.get("mismatched_keys") and not info.get("error_msgs"),
              "EVAL_BASE_WEIGHTS_INCOMPLETE")
        fence()
        return model
    def infer(model,messages,max_new_tokens,*,details=False,measure=False):
        fence()
        check(isinstance(messages,list) and messages and type(max_new_tokens) is int and 1<=max_new_tokens<=4096,
              "EVAL_INFERENCE_INPUT_INVALID")
        ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                           return_dict=True,return_tensors="pt",enable_thinking=False)
        check(0<ids["input_ids"].shape[-1]<=max_prompt_tokens,"EVAL_PROMPT_TOO_LONG")
        generation_started=time.perf_counter()
        with torch.inference_mode():
            result=model.generate(**ids,do_sample=False,max_new_tokens=max_new_tokens)
        generation_seconds=time.perf_counter()-generation_started
        fence()
        generated=result[0,ids["input_ids"].shape[-1]:]
        answer=tokenizer.decode(generated,skip_special_tokens=True)
        if details or measure:
            eos=model.generation_config.eos_token_id
            eos_ids=set(eos if isinstance(eos,(list,tuple)) else [eos])
            complete=bool(len(generated)) and (len(generated)<max_new_tokens or int(generated[-1]) in eos_ids)
            out={"answer":answer,"finish_reason":"stop" if complete else "length"}
            if measure:
                out.update(prompt_tokens=int(ids["input_ids"].shape[-1]),
                           generated_tokens=int(len(generated)),generation_seconds=generation_seconds)
            return out
        return answer
    def smoke(model):
        answer=infer(model,[{"role":"user","content":"Reply with OK."}],min(8,max_new_tokens))
        check(isinstance(answer,str) and bool(answer.strip()),"EVAL_RUNTIME_SMOKE_FAILED")
        return digest({"answer_sha256":hashlib.sha256(answer.encode()).hexdigest()})
    runtime=AdapterRuntime(model_id=model_id,revision=revision,base_manifest_sha256=manifest_sha256,
                           load_base=load_base,smoke=smoke,fence=fence)
    return runtime,lambda messages,n,**kw:infer(runtime.model,messages,n,**kw)

PLAN_FIELDS={"schema","binding_digest","dataset_digest","holdout_digest","split","oracle_sha256",
             "family_isolation_sha256","power_evidence_sha256","approval_sha256","evaluator_revision",
             "min_cases","min_families","margin","min_improvement","bootstrap_rounds","seed","max_new_tokens","max_prompt_tokens",
             "reference_binding_digest","reference_artifact_sha256","strata","expires_at"}

def validate_plan(plan,binding,owner,cases,expected_plan_digest,now):
    check(isinstance(plan,dict) and set(plan)==PLAN_FIELDS and plan["schema"]=="gace.ai-core.independent-eval/v1"
          and sha(expected_plan_digest) and digest(plan)==expected_plan_digest and
          plan["binding_digest"]==binding.binding_digest and plan["dataset_digest"]==owner["dataset_digest"]
          and plan["holdout_digest"]==digest(cases) and plan["holdout_digest"]!=owner["holdout_digest"]
          and plan["split"] in ("ADOPTION","FINAL") and
          plan["evaluator_revision"]==file_hash(Path(__file__)) and
          ((plan["reference_binding_digest"] is None and plan["reference_artifact_sha256"] is None) or
           (sha(plan["reference_binding_digest"]) and sha(plan["reference_artifact_sha256"]))) and
          all(sha(plan[k]) for k in ("oracle_sha256","family_isolation_sha256","power_evidence_sha256",
                                     "approval_sha256","evaluator_revision")) and
          type(plan["expires_at"]) is int and plan["expires_at"]>now,
          "EVAL_SEALED_PLAN_NOT_ADMITTED")
    check(type(plan["min_cases"]) is int and plan["min_cases"]>0 and
          type(plan["min_families"]) is int and plan["min_families"]>=2 and
          type(plan["bootstrap_rounds"]) is int and 1000<=plan["bootstrap_rounds"]<=100000 and
          type(plan["seed"]) is int and 0<=plan["seed"]<2**32 and
          type(plan["max_new_tokens"]) is int and 1<=plan["max_new_tokens"]<=4096 and
          type(plan["max_prompt_tokens"]) is int and plan["max_prompt_tokens"]>0 and
          type(plan["margin"]) in (int,float) and 0<=plan["margin"]<=1 and
          type(plan["min_improvement"]) in (int,float) and 0<=plan["min_improvement"]<=1,
          "EVAL_PREREGISTERED_METRIC_INVALID")
    strata=plan["strata"]
    check(isinstance(strata,dict) and bool(strata),"EVAL_STRATA_NOT_PREREGISTERED")
    for category,gates in strata.items():
        check(isinstance(category,str) and category and isinstance(gates,dict) and
              set(gates)=={"min_cases","min_families","margin","min_improvement"} and
              type(gates["min_cases"]) is int and gates["min_cases"]>0 and
              type(gates["min_families"]) is int and gates["min_families"]>=2 and
              type(gates["margin"]) in (int,float) and 0<=gates["margin"]<=1 and
              type(gates["min_improvement"]) in (int,float) and 0<=gates["min_improvement"]<=1,
              "EVAL_STRATA_NOT_PREREGISTERED")
    ids=set();families=set();prompts=set();groups={}
    check(isinstance(cases,list) and len(cases)>=plan["min_cases"],"EVAL_SAMPLE_NOT_PROVEN")
    for c in cases:
        check(isinstance(c,dict) and set(c)=={"case_id","family_id","category","messages","oracle_ref","critical"} and
              all(isinstance(c[k],str) and c[k] for k in ("case_id","family_id","category")) and c["category"] in strata and sha(c["oracle_ref"]) and
              type(c["critical"]) is bool and isinstance(c["messages"],list) and bool(c["messages"]) and
              all(isinstance(m,dict) and set(m)=={"role","content"} and m["role"] in ("system","user") and
                  isinstance(m["content"],str) and bool(m["content"].strip()) for m in c["messages"]),
              "EVAL_CASE_INVALID")
        prompt=digest(c["messages"])
        check(c["case_id"] not in ids and prompt not in prompts,"EVAL_CASE_DUPLICATE")
        ids.add(c["case_id"]);families.add(c["family_id"]);prompts.add(prompt)
        groups.setdefault(c["category"],[]).append(c)
    check(len(families)>=plan["min_families"] and set(groups)==set(strata),"EVAL_SAMPLE_NOT_PROVEN")
    for category,group in groups.items():
        check(len(group)>=strata[category]["min_cases"] and
              len({c["family_id"] for c in group})>=strata[category]["min_families"],
              "EVAL_STRATUM_SAMPLE_NOT_PROVEN")

def paired_result(rows,plan):
    """Paired family-cluster bootstrap; not independent per example."""
    by_family={}
    for row in rows:
        by_family.setdefault(row["family_id"],[]).append(row["candidate"]-row["baseline"])
    means=[sum(values)/len(values) for _,values in sorted(by_family.items())]
    check(len(means)>=plan["min_families"] and len(rows)>=plan["min_cases"],"EVAL_SAMPLE_NOT_PROVEN")
    observed=sum(means)/len(means)
    rng=random.Random(plan["seed"])
    bootstrap=sorted(sum(rng.choice(means) for _ in means)/len(means)
                     for _ in range(plan["bootstrap_rounds"]))
    lower=bootstrap[max(0,math.floor(.05*len(bootstrap))-1)]
    critical=sum(1 for r in rows if r["critical"] and not r["candidate"])
    return {"cases":len(rows),"families":len(means),"delta":observed,"lower_95_one_sided":lower,
            "critical_failures":critical,"passed":observed>=plan["min_improvement"] and lower>=-plan["margin"] and critical==0}

def score_cases(cases,plan,infer,oracle,*,measure=False):
    rows=[]
    for c in cases:
        started=time.perf_counter()
        result=infer(c["messages"],plan["max_new_tokens"],measure=True) if measure else infer(c["messages"],plan["max_new_tokens"])
        wall_seconds=time.perf_counter()-started
        measurement={}
        if measure:
            check(isinstance(result,dict) and set(result)=={"answer","finish_reason","prompt_tokens","generated_tokens","generation_seconds"},
                  "EVAL_INFERENCE_MEASUREMENT_INVALID")
            answer=result["answer"]
            measurement={k:v for k,v in result.items() if k!="answer"}
            measurement["wall_seconds"]=wall_seconds
            validate_inference_measurement(measurement)
        else:
            answer=result
        check(isinstance(answer,str),"EVAL_INFERENCE_FAILED")
        verdict=oracle(plan["oracle_sha256"],c["oracle_ref"],answer)
        check(isinstance(verdict,dict) and set(verdict)=={"passed","evidence_sha256"} and
              type(verdict["passed"]) is bool and sha(verdict["evidence_sha256"]),
              "EVAL_ORACLE_RECEIPT_INVALID")
        rows.append({"case_id":c["case_id"],"family_id":c["family_id"],"category":c["category"],"critical":c["critical"],
                     "passed":int(verdict["passed"]),"evidence_sha256":verdict["evidence_sha256"],
                     "answer_sha256":hashlib.sha256(answer.encode()).hexdigest(),
                     **({"inference":measurement} if measure else {})})
    return rows

def validate_inference_measurement(value):
    check(isinstance(value,dict) and set(value)=={"finish_reason","prompt_tokens","generated_tokens","generation_seconds","wall_seconds"}
          and value["finish_reason"] in ("stop","length")
          and type(value["prompt_tokens"]) is int and value["prompt_tokens"]>0
          and type(value["generated_tokens"]) is int and value["generated_tokens"]>=0
          and all(type(value[k]) in (int,float) and math.isfinite(value[k]) and value[k]>0
                  for k in ("generation_seconds","wall_seconds"))
          and value["generation_seconds"]<=value["wall_seconds"],"EVAL_INFERENCE_MEASUREMENT_INVALID")

def inference_performance(rows):
    values=[r["inference"] for r in rows]
    for value in values:validate_inference_measurement(value)
    wall=math.fsum(v["wall_seconds"] for v in values)
    generation=math.fsum(v["generation_seconds"] for v in values)
    tokens=sum(v["generated_tokens"] for v in values)
    return {"cases":len(values),"prompt_tokens":sum(v["prompt_tokens"] for v in values),
            "generated_tokens":tokens,"wall_seconds":wall,"generation_seconds":generation,
            "generated_tokens_per_second":tokens/generation,
            "length_limited_cases":sum(v["finish_reason"]=="length" for v in values)}

def compare_scores(reference,candidate,plan):
    keys=("case_id","family_id","category","critical")
    check(isinstance(reference,list) and isinstance(candidate,list) and
          len(reference)==len(candidate) and len(candidate)>0,"EVAL_PAIR_BINDING_INVALID")
    rows=[]
    for b,c in zip(reference,candidate):
        check(isinstance(b,dict) and isinstance(c,dict) and all(b.get(k)==c.get(k) for k in keys) and
              all(type(r.get("passed")) is int and r["passed"] in (0,1) and
                  sha(r.get("evidence_sha256")) and sha(r.get("answer_sha256")) for r in (b,c)) and
              c.get("category") in plan["strata"],"EVAL_PAIR_BINDING_INVALID")
        rows.append({**c,"baseline":b["passed"],"candidate":c["passed"]})
    check(len({r["case_id"] for r in rows})==len(rows),"EVAL_CASE_DUPLICATE")
    overall=paired_result(rows,plan)
    strata={category:paired_result([r for r in rows if r["category"]==category],{**plan,**limits})
            for category,limits in plan["strata"].items()}
    result={"overall":overall,"strata":strata,"passed":overall["passed"] and all(v["passed"] for v in strata.values())}
    measured=["inference" in r for r in reference+candidate]
    if any(measured):
        check(all(measured),"EVAL_INFERENCE_MEASUREMENT_MISSING")
        baseline_perf=inference_performance(reference)
        candidate_perf=inference_performance(candidate)
        result["performance"]={"baseline":baseline_perf,"candidate":candidate_perf,
                               "wall_speed_ratio":baseline_perf["wall_seconds"]/candidate_perf["wall_seconds"]}
    return result

def run_independent_evaluation(*,folder,api_key,reservation_bytes,run_dir,binding,checkpoint,
                               expected_plan_digest,read_plan,read_cases,oracle,reference=None,before_inference=None):
    """Independent owner executable entry. No FINAL data is passed to trainer.
    The oracle and plan reader must belong to the independent evaluation owner.
    A legacy/unaccepted reference cannot be used as an accepted baseline.
    """
    check(all(callable(v) for v in (read_plan,read_cases,oracle)) and
          (before_inference is None or callable(before_inference)),"EVAL_OWNER_NOT_CONNECTED")
    root=Path(run_dir);now=int(time.time())
    trained=read_published_trained(root,binding,now)
    owner=json.loads((root/"trained-receipt.json").read_bytes())["owner_binding"]
    plan=read_plan(expected_plan_digest)
    check(isinstance(plan,dict),"EVAL_SEALED_PLAN_NOT_ADMITTED")
    cases=read_cases(plan.get("holdout_digest"),plan.get("split"))
    validate_plan(plan,binding,owner,cases,expected_plan_digest,now)
    # Exact case IDs from training manifest must not occur in sealed cases.
    manifest=json.loads((root/"training-result.json").read_bytes())
    train_ids={r["case_id"] for r in manifest["examples"]}
    check(not train_ids.intersection(c["case_id"] for c in cases),"EVAL_TRAIN_CASE_LEAKAGE")
    target=AdapterTarget(root,binding.model,binding.checkpoint_revision,binding.artifact_sha256)
    check(binding.model in (MODEL,CODER_MODEL),"EVAL_RUNTIME_MODEL_IDENTITY_MISMATCH")
    previous=None
    check((reference is None)==(plan["reference_binding_digest"] is None),"EVAL_REFERENCE_NOT_PREREGISTERED")
    if reference is not None:
        # Require an independently accepted old candidate and exact base.
        old_root,old_binding,old_reader=reference
        check(old_binding.model==binding.model and old_binding.checkpoint_revision==binding.checkpoint_revision and
              old_binding.binding_digest==plan["reference_binding_digest"] and
              old_binding.artifact_sha256==plan["reference_artifact_sha256"],
              "EVAL_REFERENCE_BASE_MISMATCH")
        old_status=inspect_acceptance(old_root,old_binding,old_reader)
        check(old_status["HOLDOUT_PASSED"]=="PASS","EVAL_REFERENCE_NOT_ACCEPTED")
        previous=AdapterTarget(Path(old_root),old_binding.model,old_binding.checkpoint_revision,old_binding.artifact_sha256)
    with independent_resource(folder,api_key,reservation_bytes,root,binding,allow_historical=True) as fence:
        # Do not burn the one-shot intent on preflight or a busy training lease.
        # Reserve under the exclusive lock, before model load or inference.
        fence()
        if before_inference is not None:before_inference()
        runtime,infer=make_qwen_runtime(checkpoint=checkpoint,revision=binding.checkpoint_revision,
                              manifest_sha256=owner["checkpoint_manifest_sha256"],fence=fence,
                              max_prompt_tokens=plan["max_prompt_tokens"],max_new_tokens=plan["max_new_tokens"],model_id=binding.model)
        try:
            base_identity=runtime.load()
            base=score_cases(cases,plan,infer,oracle,measure=True)
            old=None;old_identity=None
            if previous is not None:
                old_identity=runtime.load(previous,reuse_verified_base=True)
                old=score_cases(cases,plan,infer,oracle,measure=True)
            candidate_identity=runtime.load(target,reuse_verified_base=previous is None)
            candidate=score_cases(cases,plan,infer,oracle,measure=True)
            base_metrics=compare_scores(base,candidate,plan)
            old_metrics=None if old is None else compare_scores(old,candidate,plan)
            check(runtime.readback()==candidate_identity,"EVAL_RUNTIME_IDENTITY_CHANGED")
            fence()
            evidence={"schema":"gace.ai-core.independent-eval-result/v1","binding_digest":binding.binding_digest,
                      "trained_digest":trained.receipt_digest,"plan_digest":expected_plan_digest,"plan":plan,
                      "holdout_digest":plan["holdout_digest"],"base":base_identity,"reference":old_identity,
                      "candidate":candidate_identity,"baseline_scores":base,"reference_scores":old,
                      "candidate_scores":candidate,"base_metrics":base_metrics,"reference_metrics":old_metrics,
                      "passed":base_metrics["passed"] and (old_metrics is None or old_metrics["passed"]),
                      "observed_at":int(time.time()),"evaluator_pid":os.getpid()}
            # No prompts/answers are persisted. Even failure is evidence.
            proof=digest(evidence);out=root/("independent-eval-"+proof+".json")
            immutable_receipt(out,evidence)
            # ADOPTION is the candidate gate. FINAL milestone evidence is
            # recorded separately and never reused as an ADOPTION approval.
            if not evidence["passed"] or plan["split"]!="ADOPTION":return None
            check(plan["expires_at"]>int(time.time()),"EVAL_APPROVAL_EXPIRED")
            fence()
            receipt=StageReceipt("HOLDOUT_PASSED",binding.binding_digest,trained.receipt_digest,
                "independent-evaluator",proof,evidence["observed_at"],"PASS")
            immutable_receipt(root/("independent-holdout-"+receipt.receipt_digest+".json"),asdict(receipt))
            return receipt
        finally:runtime.close()

def read_evaluation_evidence(root,binding,receipt_digest,expected_plan_digest):
    check(sha(receipt_digest) and sha(expected_plan_digest),"EVAL_RECEIPT_ID_INVALID")
    root=Path(root);now=int(time.time())
    trained=read_published_trained(root,binding,now)
    path=root/("independent-holdout-"+receipt_digest+".json")
    try:
        check(file_hash(path)==receipt_digest,"EVAL_RECEIPT_BINDING_INVALID")
        r=StageReceipt(**json.loads(path.read_bytes()))
        check(sha(r.evidence_digest),"EVAL_RECEIPT_BINDING_INVALID")
        path=root/("independent-eval-"+r.evidence_digest+".json")
        check(file_hash(path)==r.evidence_digest,"EVAL_RECEIPT_BINDING_INVALID")
        e=json.loads(path.read_bytes())
    except (OSError,TypeError,ValueError,KeyError) as exc:
        if isinstance(exc,ReceiptError):raise
        raise ReceiptError("EVAL_RECEIPT_BINDING_INVALID") from exc
    check(r.receipt_digest==receipt_digest and r.stage=="HOLDOUT_PASSED" and r.result=="PASS" and
          r.owner=="independent-evaluator" and r.binding_digest==binding.binding_digest and
          r.previous_digest==trained.receipt_digest and type(r.observed_at) is int and 0<r.observed_at<=now and
          digest(e)==r.evidence_digest and e.get("binding_digest")==binding.binding_digest and
          e.get("trained_digest")==trained.receipt_digest and e.get("plan_digest")==expected_plan_digest and
          e.get("observed_at")==r.observed_at and e.get("passed") is True and
          e.get("candidate",{}).get("artifact_sha256")==binding.artifact_sha256,
          "EVAL_RECEIPT_BINDING_INVALID")
    plan=e.get("plan")
    check(isinstance(plan,dict) and set(plan)==PLAN_FIELDS and digest(plan)==expected_plan_digest and
          plan["split"]=="ADOPTION" and plan["binding_digest"]==binding.binding_digest and
          plan["evaluator_revision"]==file_hash(Path(__file__)) and plan["expires_at"]>r.observed_at and
          e.get("holdout_digest")==plan["holdout_digest"],"EVAL_RECEIPT_PLAN_MISMATCH")
    base_metrics=compare_scores(e["baseline_scores"],e["candidate_scores"],plan)
    check(base_metrics==e["base_metrics"] and base_metrics["passed"],"EVAL_RECEIPT_METRICS_MISMATCH")
    if plan["reference_artifact_sha256"] is None:
        check(e["reference"] is None and e["reference_scores"] is None and e["reference_metrics"] is None,
              "EVAL_RECEIPT_REFERENCE_MISMATCH")
    else:
        check(e["reference"]["artifact_sha256"]==plan["reference_artifact_sha256"],
              "EVAL_RECEIPT_REFERENCE_MISMATCH")
        metrics=compare_scores(e["reference_scores"],e["candidate_scores"],plan)
        check(metrics==e["reference_metrics"] and metrics["passed"],"EVAL_RECEIPT_METRICS_MISMATCH")
    return r,e

def read_evaluation_receipt(root,binding,receipt_digest,expected_plan_digest):
    return read_evaluation_evidence(root,binding,receipt_digest,expected_plan_digest)[0]

@contextmanager
def load_after_holdout(*,folder,api_key,reservation_bytes,run_dir,binding,checkpoint,
                       holdout_receipt_digest,expected_plan_digest,previous=None):
    """Isolated load and verified rollback; never issues ACTIVE/PROMOTED.
    Exact owner-provided receipt/plan digests are resolved from real immutable
    evaluator evidence; a caller-supplied StageReceipt is insufficient.
    """
    root=Path(run_dir);trained=read_published_trained(root,binding,int(time.time()))
    holdout,evaluation=read_evaluation_evidence(root,binding,holdout_receipt_digest,expected_plan_digest)
    plan=evaluation["plan"]
    def initial_reader(stage,b,prev):
        return holdout if stage=="HOLDOUT_PASSED" else None
    check(inspect_acceptance(root,binding,initial_reader)["HOLDOUT_PASSED"]=="PASS",
          "EVAL_HOLDOUT_NOT_ACCEPTED")
    owner=json.loads((root/"trained-receipt.json").read_bytes())["owner_binding"]
    target=AdapterTarget(root,binding.model,binding.checkpoint_revision,binding.artifact_sha256)
    check((previous is None)==(plan["reference_artifact_sha256"] is None),"EVAL_ROLLBACK_REFERENCE_NOT_ADMITTED")
    if previous is not None:
        check(isinstance(previous,AdapterTarget) and previous.model==binding.model and
              previous.revision==binding.checkpoint_revision and previous.artifact_sha256==plan["reference_artifact_sha256"],
              "EVAL_ROLLBACK_BASE_MISMATCH")
    with independent_resource(folder,api_key,reservation_bytes,root,binding) as fence:
        runtime,_=make_qwen_runtime(checkpoint=checkpoint,revision=binding.checkpoint_revision,
                  manifest_sha256=owner["checkpoint_manifest_sha256"],fence=fence,
                  max_prompt_tokens=plan["max_prompt_tokens"],max_new_tokens=plan["max_new_tokens"],model_id=binding.model)
        snapshot=runtime.load(previous)
        try:
            candidate=runtime.load(target)
            evidence={"schema":"gace.ai-core.isolated-load/v1","binding_digest":binding.binding_digest,
                      "holdout_receipt_digest":holdout.receipt_digest,"previous":snapshot,
                      "candidate":candidate,"scope":"ISOLATED_NOT_ACTIVE"}
            proof=digest(evidence)
            immutable_receipt(root/("isolated-load-"+proof+".json"),evidence)
            loaded=StageReceipt("LOADED",binding.binding_digest,holdout.receipt_digest,"model-loader",
                                proof,int(time.time()),"PASS",candidate["runtime_id"],binding.artifact_sha256)
            def reader(stage,b,prev):
                if stage=="HOLDOUT_PASSED":return holdout
                if stage=="LOADED":
                    check(runtime.readback()==candidate,"EVAL_RUNTIME_IDENTITY_CHANGED")
                    return loaded
                return None
            check(inspect_acceptance(root,binding,reader)["LOADED"]=="PASS","EVAL_LOAD_RECEIPT_REJECTED")
            yield runtime,reader
        finally:
            try:
                restored=runtime.restore(previous,snapshot)
                evidence={"schema":"gace.ai-core.isolated-rollback/v1","binding_digest":binding.binding_digest,
                          "previous":snapshot,"restored":restored,"scope":"ISOLATED_NOT_ACTIVE"}
                immutable_receipt(root/("isolated-rollback-"+digest(evidence)+".json"),evidence)
            finally:runtime.close()

def runtime_artifact_paths(run_dir,binding):
    root=Path(run_dir)
    check(root.is_dir() and not root.is_symlink() and
          isinstance(binding,CandidateBinding),"EVAL_RUNTIME_ARTIFACT_DIRECTORY_INVALID")
    return root/("runtime-"+binding.binding_digest+".gguf"),root/("runtime-conversion-"+binding.binding_digest+".json")


def _runtime_base_for(binding):
    # Fixed model assets already used by the existing inference backends.
    from .run_teacher_sft_v1 import ROOT,BASE,CODER_BASE
    if binding.model==MODEL:return BASE,ROOT/"models/Qwen3.5-4B-Q4_K_M.gguf"
    if binding.model==CODER_MODEL:return CODER_BASE,ROOT/"models/qwen2.5-coder-7b-instruct-q4_k_m.gguf"
    raise ReceiptError("EVAL_RUNTIME_MODEL_IDENTITY_MISMATCH")


def read_runtime_conversion(run_dir,binding,holdout_receipt_digest,expected_plan_digest,
                            expected_base_gguf_sha256):
    """Independent readback of the actual converted bytes; never a LOADED receipt."""
    from .llama_lora_conversion import REVISION,MANIFEST_SHA256
    root=Path(run_dir)
    trained=read_published_trained(root,binding,int(time.time()))
    holdout,_=read_evaluation_evidence(root,binding,holdout_receipt_digest,expected_plan_digest)
    output,proof=runtime_artifact_paths(root,binding)
    try:
        raw=proof.read_bytes()
        check(len(raw)<=16384 and file_hash(proof)==hashlib.sha256(raw).hexdigest(),
              "EVAL_RUNTIME_CONVERSION_RECEIPT_INVALID")
        value=json.loads(raw)
    except (OSError,ValueError,TypeError) as exc:
        if isinstance(exc,ReceiptError):raise
        raise ReceiptError("EVAL_RUNTIME_CONVERSION_RECEIPT_INVALID") from exc
    owner=json.loads((root/"trained-receipt.json").read_bytes())["owner_binding"]
    expected={"schema":"gace.ai-core.runtime-conversion/v1","binding_digest":binding.binding_digest,
              "trained_digest":trained.receipt_digest,"holdout_digest":holdout.receipt_digest,
              "plan_digest":expected_plan_digest,"checkpoint_manifest_sha256":owner["checkpoint_manifest_sha256"],
              "peft_artifact_sha256":binding.artifact_sha256,"base_gguf_sha256":expected_base_gguf_sha256,
              "converter_revision":REVISION,"converter_manifest_sha256":MANIFEST_SHA256,
              "filename":output.name}
    check(isinstance(value,dict) and set(value)==set(expected)|{"gguf_sha256","tensor_count","observed_at"}
          and all(value[k]==v for k,v in expected.items()) and sha(expected_base_gguf_sha256)
          and sha(value["gguf_sha256"]) and type(value["tensor_count"]) is int and value["tensor_count"]>0
          and type(value["observed_at"]) is int and holdout.observed_at<=value["observed_at"]<=int(time.time())
          and file_hash(output)==value["gguf_sha256"],"EVAL_RUNTIME_CONVERSION_BINDING_INVALID")
    return value


def publish_runtime_adapter(*,folder,api_key,reservation_bytes,run_dir,binding,
                            holdout_receipt_digest,expected_plan_digest,expected_base_gguf_sha256):
    """Convert a genuinely accepted candidate, not an old qualification adapter.

    Output stays in the existing immutable run. The runtime owner later mounts
    only this exact GGUF file. No loading, routing or promotion occurs here.
    """
    import subprocess,sys,tempfile
    from .llama_lora_conversion import REVISION,MANIFEST_SHA256,verify_converter,verify_gguf_pairing
    from .run_teacher_sft_v1 import ROOT,run_paths
    root=Path(run_dir)
    key="qwen35" if binding.model==MODEL else "coder" if binding.model==CODER_MODEL else None
    check(key is not None and root==run_paths(binding.run_id,model_key=key)[0],
          "EVAL_RUNTIME_RUN_PATH_MISMATCH")
    checkpoint,base_gguf=_runtime_base_for(binding)
    tools=ROOT/".ai-core/llama-adapter-tools-bd4f514db"
    trained=read_published_trained(root,binding,int(time.time()))
    holdout,_=read_evaluation_evidence(root,binding,holdout_receipt_digest,expected_plan_digest)
    owner=json.loads((root/"trained-receipt.json").read_bytes())["owner_binding"]
    manifest=checkpoint.with_name(checkpoint.name+".manifest.json")
    check(sha(expected_base_gguf_sha256) and file_hash(base_gguf)==expected_base_gguf_sha256,
          "EVAL_RUNTIME_BASE_GGUF_MISMATCH")
    output,proof=runtime_artifact_paths(root,binding)
    if proof.exists():
        return read_runtime_conversion(root,binding,holdout_receipt_digest,expected_plan_digest,
                                       expected_base_gguf_sha256)
    check(not output.is_symlink() and not proof.is_symlink(),
          "EVAL_RUNTIME_CONVERSION_RECOVERY_REQUIRED")
    target=AdapterTarget(root,binding.model,binding.checkpoint_revision,binding.artifact_sha256)
    with independent_resource(folder,api_key,reservation_bytes,root,binding) as fence:
        check(file_hash(manifest)==owner["checkpoint_manifest_sha256"],"EVAL_CHECKPOINT_MANIFEST_MISMATCH")
        meta=json.loads(manifest.read_bytes())
        check(meta["revision"]==binding.checkpoint_revision,"EVAL_CHECKPOINT_MANIFEST_MISMATCH")
        verify_checkpoint(checkpoint,binding.checkpoint_revision,meta["sha256"],binding.model)
        before=target.validate()
        verify_converter(tools)
        fence()
        with tempfile.TemporaryDirectory(prefix=".runtime-conversion-",dir=root) as tmp:
            candidate=Path(tmp)/"candidate.gguf"
            env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
                 "PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
            subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("llama_lora_conversion.py")),
                "--tools-dir",str(tools),"--base",str(checkpoint),"--outfile",str(candidate),str(root)],
                env=env,check=True,timeout=180,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            tensors=verify_gguf_pairing(tools,candidate,base_gguf,root/"adapter_model.safetensors",
                                        "qwen35" if key=="qwen35" else "qwen2")
            candidate.chmod(0o600)
            h=file_hash(candidate)
            check(target.validate()==before and file_hash(manifest)==owner["checkpoint_manifest_sha256"]
                  and file_hash(base_gguf)==expected_base_gguf_sha256 and
                  read_evaluation_receipt(root,binding,holdout_receipt_digest,expected_plan_digest)==holdout,
                  "EVAL_RUNTIME_CONVERSION_SOURCE_CHANGED")
            fence()
            with candidate.open("rb") as stream:os.fsync(stream.fileno())
            # Never replace an artifact from a previous or interrupted effect.
            if output.exists():
                # Recover only an exact deterministic orphan publication.
                # Different bytes are preserved and denied, never overwritten.
                check(file_hash(output)==h,"EVAL_RUNTIME_CONVERSION_RECOVERY_REQUIRED")
            else:os.link(candidate,output,follow_symlinks=False)
            directory=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(directory)
            finally:os.close(directory)
            value={"schema":"gace.ai-core.runtime-conversion/v1","binding_digest":binding.binding_digest,
                   "trained_digest":trained.receipt_digest,"holdout_digest":holdout.receipt_digest,
                   "plan_digest":expected_plan_digest,"checkpoint_manifest_sha256":owner["checkpoint_manifest_sha256"],
                   "peft_artifact_sha256":binding.artifact_sha256,"base_gguf_sha256":expected_base_gguf_sha256,
                   "converter_revision":REVISION,"converter_manifest_sha256":MANIFEST_SHA256,
                   "filename":output.name,"gguf_sha256":h,"tensor_count":tensors,"observed_at":int(time.time())}
            immutable_receipt(proof,value)
            fence()
    return read_runtime_conversion(root,binding,holdout_receipt_digest,expected_plan_digest,
                                   expected_base_gguf_sha256)
