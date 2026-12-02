"""Existing independent evaluator and runtime artifact publisher owner entry.
The owner supplies a private, pinned authority and exact approval; the trainer
never receives ADOPTION or FINAL cases or their oracle.
"""
import argparse
import os
from pathlib import Path
import re
import time
from .adapter_receipts import CandidateBinding,ReceiptError,check,digest,sha,read_published_trained
from .adapter_evaluation import run_independent_evaluation,publish_runtime_adapter,read_evaluation_receipt
from .training_control import read_intent,reserve_intent
from .training_owner import private_directory
from .training_owner_worker import authority_source,load_pinned_authority_module
from .run_teacher_sft_v1 import run_paths,BASE,CODER_BASE
from .qwen_distillation import MODEL,CODER_MODEL

STATE=Path("/run/ai-core")
MODELS={MODEL:("qwen35",BASE),CODER_MODEL:("coder",CODER_BASE)}

def read_approval(folder,request_id,expected):
    check(isinstance(request_id,str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}",request_id))
          and sha(expected),"EVAL_OWNER_APPROVAL_INVALID")
    directory=Path(folder)/"evaluation-owner"/"approvals"
    private_directory(directory,os.geteuid())
    value=read_intent(directory/(request_id+".json"))
    common={"schema","action","request_id","binding","plan_digest","memory_reservation_bytes","expires_at"}
    check(isinstance(value,dict) and value.get("action") in ("evaluate","prepare-runtime"),
          "EVAL_OWNER_APPROVAL_REQUIRED")
    extra={"reference"} if value["action"]=="evaluate" else {"holdout_receipt_digest","base_gguf_sha256"}
    check(set(value)==common|extra and value["schema"]=="gace.ai-core.independent-owner-approval/v1"
          and value["request_id"]==request_id and digest(value)==expected
          and sha(value["plan_digest"]) and type(value["memory_reservation_bytes"]) is int
          and 0<value["memory_reservation_bytes"]<34*1024**3
          and type(value["expires_at"]) is int and value["expires_at"]>int(time.time()),
          "EVAL_OWNER_APPROVAL_REQUIRED")
    binding=CandidateBinding(**value["binding"])
    check(binding.model in MODELS,"EVAL_RUNTIME_MODEL_IDENTITY_MISMATCH")
    if value["action"]=="prepare-runtime":
        check(sha(value["holdout_receipt_digest"]) and sha(value["base_gguf_sha256"]),"EVAL_OWNER_APPROVAL_REQUIRED")
    return value,binding

def read_completed_evaluation_effect(run, binding, expected_plan_digest, effect_path, effect):
    """Recover only existing verified ADOPTION evidence, never re-run inference.

    A reserved effect without its complete receipt remains outcome-unknown.
    FINAL/FAIL evidence is preserved and is not converted into an adoption.
    """
    prior=read_intent(effect_path)
    if prior is None:return None
    check(prior==effect,"EVAL_OWNER_EFFECT_BINDING_MISMATCH")
    receipts=[]
    for path in sorted(Path(run).glob("independent-holdout-*.json")):
        receipt_digest=path.stem.removeprefix("independent-holdout-")
        if not sha(receipt_digest):continue
        try:
            receipt=read_evaluation_receipt(run,binding,receipt_digest,expected_plan_digest)
        except ReceiptError:
            continue
        receipts.append(receipt)
    check(len(receipts)==1,"EVAL_OWNER_EFFECT_OUTCOME_UNCONFIRMED")
    return receipts[0]

def execute(folder,request_id,approval_digest,authority_digest):
    folder=Path(folder)
    approval,binding=read_approval(folder,request_id,approval_digest)
    key,checkpoint=MODELS[binding.model]
    run=run_paths(binding.run_id,model_key=key)[0]
    read_published_trained(run,binding,int(time.time()))
    authority=folder/"evaluation-owner"/"authority.py"
    module=load_pinned_authority_module(authority,authority_digest)
    def recheck():
        authority_source(authority,authority_digest)
        check(read_approval(folder,request_id,approval_digest)==(approval,binding),"EVAL_OWNER_APPROVAL_CHANGED")
    def callback(name):
        f=getattr(module,name,None)
        check(callable(f),"EVAL_INDEPENDENT_OWNER_NOT_CONNECTED")
        def read(*args):
            recheck();value=f(*args);recheck()
            return value
        return read
    common={"folder":folder,"api_key":os.environ.get("AI_CORE_API_KEY",""),
            "reservation_bytes":approval["memory_reservation_bytes"],"run_dir":run,"binding":binding,
            "expected_plan_digest":approval["plan_digest"]}
    if approval["action"]=="evaluate":
        readers={n:callback(n) for n in ("read_plan","read_cases","oracle")}
        ref=approval["reference"];reference=None
        if ref is not None:
            check(isinstance(ref,dict) and set(ref)=={"binding","holdout_receipt_digest","plan_digest"},
                  "EVAL_REFERENCE_NOT_PREREGISTERED")
            old=CandidateBinding(**ref["binding"])
            check(old.model==binding.model and old.checkpoint_revision==binding.checkpoint_revision,
                  "EVAL_REFERENCE_BASE_MISMATCH")
            old_root=run_paths(old.run_id,model_key=key)[0]
            def reader(stage,b,prev):
                if stage!="HOLDOUT_PASSED":return None
                recheck()
                receipt=read_evaluation_receipt(old_root,old,ref["holdout_receipt_digest"],ref["plan_digest"])
                check(b==old and receipt.previous_digest==prev,"EVAL_REFERENCE_NOT_ACCEPTED")
                return receipt
            reference=(old_root,old,reader)
        effect_path=folder/("evaluation-effect-"+request_id+".json")
        effect={"schema":"gace.ai-core.independent-effect/v1","approval_digest":approval_digest,
                "binding_digest":binding.binding_digest}
        recheck()
        recovered=read_completed_evaluation_effect(run,binding,approval["plan_digest"],effect_path,effect)
        if recovered is not None:
            recheck()
            return recovered
        def reserve_evaluation():
            recheck()
            reserve_intent(effect_path,effect)
        result=run_independent_evaluation(**common,checkpoint=checkpoint,reference=reference,
                                          before_inference=reserve_evaluation,**readers)
    else:
        # Owner-approved ADOPTION receipt only; FINAL never promotes.
        recheck()
        result=publish_runtime_adapter(**common,holdout_receipt_digest=approval["holdout_receipt_digest"],
                                       expected_base_gguf_sha256=approval["base_gguf_sha256"])
    recheck()
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--request-id",required=True)
    p.add_argument("--approval-digest",required=True)
    p.add_argument("--authority-digest",required=True)
    args=p.parse_args()
    result=execute(STATE,args.request_id,args.approval_digest,args.authority_digest)
    # No prompts, labels, model output or source code are printed.
    print("INDEPENDENT_OWNER_RESULT", "NO_ADOPTION_RECEIPT" if result is None else "VERIFIED")

if __name__=="__main__":main()
