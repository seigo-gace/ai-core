"""Fixed, owner-provisioned executable for the existing formal SFT path.

This module never creates an approval or infers dataset rights. The existing
KB/verification owner supplies the three authenticated readbacks as a fixed
private source module. The owning service pins that module's exact bytes.
The HTTP client cannot choose code, paths, datasets, or authority.
"""
import argparse
import hashlib
import json
import os
import stat
import types
import threading
import time
from pathlib import Path

if __package__:
    from .model_gate import AdmissionError
    from .training_owner import execute_formal_worker, private_directory
    from .training_control import require, sha, read_intent, dispatch_path, verify_dispatch
else:
    from model_gate import AdmissionError
    from training_owner import execute_formal_worker, private_directory
    from training_control import require, sha, read_intent, dispatch_path, verify_dispatch

CALLBACKS=("read_job","read_authorized_verified_batch","read_dev_holdout")
MAX_SOURCE_BYTES=1024*1024

def authority_source(path,expected):
    require(isinstance(path,(str,Path)) and bool(str(path)) and sha(expected),
            "TRAINING_FORMAL_AUTHORITY_CONFIG_REQUIRED",503)
    p=Path(path)
    require(p.is_absolute() and p.name.endswith(".py"),
            "TRAINING_FORMAL_AUTHORITY_PATH_INVALID",503)
    try:
        private_directory(p.parent,os.geteuid())
        fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
        with os.fdopen(fd,"rb") as f:
            s=os.fstat(f.fileno())
            require(stat.S_ISREG(s.st_mode) and s.st_uid==os.geteuid() and
                    s.st_nlink==1 and not s.st_mode&0o077 and
                    0<s.st_size<=MAX_SOURCE_BYTES,
                    "TRAINING_FORMAL_AUTHORITY_SOURCE_INVALID",503)
            raw=f.read(MAX_SOURCE_BYTES+1)
        require(0<len(raw)<=MAX_SOURCE_BYTES and
                hashlib.sha256(raw).hexdigest()==expected,
                "TRAINING_FORMAL_AUTHORITY_HASH_MISMATCH",503)
        return p,compile(raw,str(p),"exec",dont_inherit=True)
    except (OSError,SyntaxError,ValueError) as exc:
        raise AdmissionError(503,"TRAINING_FORMAL_AUTHORITY_SOURCE_UNAVAILABLE") from exc

def load_pinned_authority_module(path,expected):
    # Reuse the same owner-provisioned, private and hash-pinned source boundary
    # for training and the existing paid-teacher authority.
    p,code=authority_source(path,expected)
    module=types.ModuleType("_ai_core_formal_authority")
    module.__file__=str(p)
    exec(code,module.__dict__)
    return module

def configured_authority(path,expected):
    module=load_pinned_authority_module(path,expected)
    readers={key:getattr(module,key,None) for key in CALLBACKS}
    require(all(callable(v) for v in readers.values()),
            "TRAINING_FORMAL_OWNER_NOT_CONNECTED",503)
    def pinned_read(reader):
        def read(*args,**kwargs):
            # Bind each real owner readback to the configured source, not
            # merely to the code imported when this process was spawned.
            authority_source(path,expected)
            value=reader(*args,**kwargs)
            authority_source(path,expected)
            return value
        return read
    return {key:pinned_read(reader) for key,reader in readers.items()}

def run_generation(folder,generation,authority_module,authority_sha256):
    folder=Path(folder)
    private_directory(folder,os.geteuid())
    require(type(generation) is int and generation>=0,
            "TRAINING_PACKET_GENERATION_STALE",409)
    dispatch=read_intent(dispatch_path(folder,generation))
    require(isinstance(dispatch,dict) and dispatch.get("model") in ("qwen35","coder") and
            dispatch.get("action") in ("start","recovery"),
            "TRAINING_CONTROL_APPROVED_DISPATCH_REQUIRED",403)
    verify_dispatch(folder,request_id=dispatch["request_id"],
        packet_digest=dispatch["packet_digest"],run_id=dispatch["run_id"],
        model=dispatch["model"],binding_sha256=dispatch["binding_sha256"],
        previous_generation=generation,recover=dispatch["action"]=="recovery")
    # Reject missing/stale dispatch BEFORE importing any authority.
    readers=configured_authority(authority_module,authority_sha256)
    exit_code=execute_formal_worker(folder,generation,**readers)
    if exit_code==0:
        try:
            reconcile_completed_batch(dispatch["run_id"],dispatch["model"],authority_module,authority_sha256)
        except Exception as exc:
            print(json.dumps({"status":"KB_CONSUMPTION_PENDING","error":type(exc).__name__}),flush=True)
    return exit_code

def read_completed_batch(binding, authority_module, authority_sha256):
    """Private Core-owner entry for KB result readback, using the same pinned
    job authority as the actual trainer. No new transport or training effect."""
    if __package__:
        from .adapter_receipts import CandidateBinding, read_completed_training_batch
        from .run_teacher_sft_v1 import run_paths
        from .qwen_distillation import MODEL, CODER_MODEL
    else:
        from adapter_receipts import CandidateBinding, read_completed_training_batch
        from run_teacher_sft_v1 import run_paths
        from qwen_distillation import MODEL, CODER_MODEL
    require(isinstance(binding,CandidateBinding) and binding.model in (MODEL,CODER_MODEL),
            "TRAINING_CONSUMPTION_BINDING_REQUIRED",400)
    readers=configured_authority(authority_module,authority_sha256)
    folder=run_paths(binding.run_id,model_key="qwen35" if binding.model==MODEL else "coder")[0]
    return read_completed_training_batch(folder,binding,readers["read_job"])


def reconcile_completed_batch(run_id,model_key,authority_module,authority_sha256,*,expected_owner=None):
    """Return actual TRAINED evidence to the existing KB owner without rerunning the optimizer."""
    if __package__:
        from .adapter_receipts import CandidateBinding,read_published_trained,file_hash
        from .run_teacher_sft_v1 import run_paths
    else:
        from adapter_receipts import CandidateBinding,read_published_trained,file_hash
        from run_teacher_sft_v1 import run_paths
    import time
    from dataclasses import asdict
    if __package__:
        from .qwen_distillation import MODEL,CODER_MODEL
    else:
        from qwen_distillation import MODEL,CODER_MODEL
    root=run_paths(run_id,model_key=model_key)[0]
    path=root/"trained-receipt.json"
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=16384,
            "TRAINING_CONSUMPTION_RECEIPT_UNAVAILABLE",409)
    raw=path.read_bytes()
    require(len(raw)<=16384 and hashlib.sha256(raw).hexdigest()==file_hash(path),
            "TRAINING_CONSUMPTION_RECEIPT_CHANGED",409)
    binding=CandidateBinding(**json.loads(raw)["binding"])
    require(binding.run_id==run_id and binding.model=={"qwen35":MODEL,"coder":CODER_MODEL}.get(model_key),
            "TRAINING_CONSUMPTION_BINDING_REQUIRED",409)
    read_published_trained(root,binding,int(time.time()))
    receipt=read_completed_batch(binding,authority_module,authority_sha256)
    if expected_owner is not None:
        require(isinstance(expected_owner,dict) and
                set(expected_owner)=={"generation","binding_sha256","model"} and
                expected_owner["model"]==model_key and
                receipt["owner_binding"]["generation"]==expected_owner["generation"] and
                receipt["owner_binding"]["binding_sha256"]==expected_owner["binding_sha256"],
                "TRAINING_KB_COMPLETED_WRITER_MISMATCH",409)
    module=load_pinned_authority_module(authority_module,authority_sha256)
    read_ack=getattr(module,"read_kb_consumption",None)
    record=getattr(module,"record_kb_consumption",None)
    require(callable(read_ack) and callable(record),"TRAINING_KB_CONSUMPTION_OWNER_NOT_CONNECTED",503)
    payload=asdict(binding)
    def owner_call(fn):
        authority_source(authority_module,authority_sha256)
        result=fn(dict(payload))
        authority_source(authority_module,authority_sha256)
        return result
    expected={"schema":"gace.kb.training-consumption-ack/v1","binding":payload,
              "consumption_digest":receipt["consumption_digest"]}
    prior=owner_call(read_ack)
    if prior is None:
        # An authenticated absence read precedes the idempotent write.
        # An ambiguous write is reconciled by readback, not optimizer replay.
        try:
            owner_call(record)
        except Exception:
            pass
        prior=owner_call(read_ack)
    require(prior==expected,"TRAINING_KB_CONSUMPTION_NOT_CONFIRMED",409)
    require(read_completed_batch(binding,authority_module,authority_sha256)==receipt,
            "TRAINING_CONSUMPTION_RECEIPT_CHANGED",409)
    print(json.dumps({"status":"KB_CONSUMPTION_CONFIRMED","consumption_digest":receipt["consumption_digest"]}),flush=True)
    return prior

def prepare_next_replay(folder,authority_module,authority_sha256,kb_session,*,clock=time.time):
    """Existing owner prepares exactly one authorized successor; never dispatch.

    The KB's pinned owner queue is the opt-in authority. The current writer
    and the independently read TRAINED/KB consumption receipt bind its parent.
    No new grant, proof, model selection or memory allowance is inferred.
    """
    if __package__:
        from .training_control import writer_status,identifier
        from .training_job import prepare
        from .adapter_receipts import CandidateBinding
    else:
        from training_control import writer_status,identifier
        from training_job import prepare
        from adapter_receipts import CandidateBinding
    folder=Path(folder)
    before=writer_status(folder)
    if before["state"]!="RELEASED" or before["kernel_lock"]!="SHARED_AVAILABLE" or before["dispatch"] is not None:
        return {"state":"WAIT"}
    capabilities=kb_session.invoke("probe",[])
    if "read_next_formal_replay" not in capabilities.get("operations",[]):
        return {"state":"DISABLED"}
    record=before["record"]
    model=record["model"]
    require(model in ("qwen35","coder"),"TRAINING_MODEL_INVALID",422)
    expected={"generation":record["epoch"],"binding_sha256":record["binding_sha256"],"model":model}
    ack=reconcile_completed_batch(record["run_id"],model,authority_module,authority_sha256,expected_owner=expected)
    binding=CandidateBinding(**ack["binding"])
    receipt=read_completed_batch(binding,authority_module,authority_sha256)
    require(receipt["consumption_digest"]==ack["consumption_digest"] and
            receipt["owner_binding"]["generation"]==record["epoch"] and
            receipt["owner_binding"]["binding_sha256"]==record["binding_sha256"],
            "TRAINING_KB_COMPLETED_WRITER_MISMATCH",409)
    args=[binding.model,binding.dataset_version,ack["consumption_digest"]]
    successor=kb_session.invoke("read_next_formal_replay",args)
    if successor is None:
        return {"state":"NO_NEXT"}
    fields={"dataset_version","target_model","dev_holdout_digest","parent_version","parent_consumption_digest"}
    require(isinstance(successor,dict) and set(successor)==fields and
            successor["target_model"]==binding.model and successor["parent_version"]==binding.dataset_version and
            successor["parent_consumption_digest"]==ack["consumption_digest"] and
            identifier(successor["dataset_version"]) and successor["dataset_version"]!=binding.dataset_version and
            sha(successor["dev_holdout_digest"]),
            "TRAINING_AUTO_REPLAY_BINDING_INVALID",409)
    readers=configured_authority(authority_module,authority_sha256)
    parent_job=readers["read_job"](receipt["owner_binding"]["dispatch_packet_digest"])
    require(parent_job["dataset_version"]==binding.dataset_version and
            parent_job["dev_holdout_digest"]==successor["dev_holdout_digest"] and
            parent_job["binding_sha256"]==record["binding_sha256"],
            "TRAINING_AUTO_REPLAY_PARENT_JOB_MISMATCH",409)
    if writer_status(folder)!=before:
        return {"state":"WAIT"}
    version=successor["dataset_version"]
    # The already used one-hour approval lifetime is time-bucketed for
    # deterministic preparation retries. Unknown/recorded dispatches NEVER
    # enter this path, even after approval expiry.
    expires=(int(clock())//3600+1)*3600
    request_id="auto-replay-"+hashlib.sha256(json.dumps(
        [record["epoch"],args,version,expires],separators=(",",":")).encode()).hexdigest()[:32]
    def read_prepared(*params):
        require(kb_session.invoke("read_next_formal_replay",args)==successor,
                "TRAINING_AUTO_REPLAY_QUEUE_CHANGED",409)
        return kb_session.invoke("prepare_formal_batch",list(params))
    request=prepare(folder,model_key=model,run_id=version,version=version,
                    dev_digest=successor["dev_holdout_digest"],reservation=parent_job["memory_reservation_bytes"],
                    request_id=request_id,expires_at=expires,read_prepared=read_prepared,
                    read_bound_batch=readers["read_authorized_verified_batch"],read_dev=readers["read_dev_holdout"])
    require(request["expected_generation"]==record["epoch"] and
            request["run_id"]==version and request["request_id"]==request_id and
            kb_session.invoke("read_next_formal_replay",args)==successor,
            "TRAINING_AUTO_REPLAY_QUEUE_CHANGED",409)
    if writer_status(folder)!=before:
        return {"state":"WAIT"}
    return {"state":"READY","model":model,"request":request}


class CompletedBatchReconciler:
    """Reuse the existing durable writer history and KB consumption reader.
    Only the receipt handoff is retried. No optimizer, dispatch, approval,
    evaluation or adoption is executed from this maintenance callback.
    """
    def __init__(self,folder,authority_module,authority_sha256,*,interval=30,clock=time.monotonic):
        self.folder=Path(folder)
        self.authority_module=authority_module
        self.authority_sha256=authority_sha256
        self.interval=interval
        self.clock=clock
        self.next_poll=0
        self.thread=None
        self.confirmed=set()
        self.attempted={}

    def run_once(self):
        if __package__:
            from .training_writer import read_record
        else:
            from training_writer import read_record
        journal=read_record(self.folder/"training-writer-v1.json")
        if journal is None or journal["state"]=="ACTIVE":
            return False
        history=dict(journal.get("completed_runs",{}))
        if journal["state"]=="RELEASED":
            history[journal["run_id"]]={"generation":journal["epoch"],
                "binding_sha256":journal["binding_sha256"],"model":journal["model"]}
        pending=[]
        for run_id,owner in history.items():
            if owner["model"] not in ("qwen35","coder"):
                continue
            key=(run_id,owner["model"],owner["generation"],owner["binding_sha256"])
            if key not in self.confirmed:
                pending.append((self.attempted.get(key,-1),owner["generation"],key,owner))
        if not pending:
            return False
        # Oldest unattempted entry first; a failed historical handoff cannot
        # starve another completed job. The next call reads authoritative KB
        # ack before deciding whether an idempotent record is still required.
        _,_,key,owner=min(pending,key=lambda item:(item[0],item[1],item[2]))
        self.attempted[key]=self.clock()
        run_id,model,_,_=key
        try:
            reconcile_completed_batch(run_id,model,self.authority_module,
                                      self.authority_sha256,expected_owner=owner)
        except Exception as exc:
            print(json.dumps({"status":"KB_CONSUMPTION_PENDING","run_id":run_id,
                              "generation":owner["generation"],"error":getattr(exc,"code",type(exc).__name__)}),
                  flush=True)
            return False
        self.confirmed.add(key)
        self.attempted.pop(key,None)
        return True

    def _maintain(self):
        try:
            self.run_once()
        except Exception as exc:
            print(json.dumps({"status":"KB_CONSUMPTION_JOURNAL_PENDING",
                              "error":getattr(exc,"code",type(exc).__name__)}),flush=True)

    def poll(self):
        if self.thread is not None and self.thread.is_alive():
            return
        now=self.clock()
        if now<self.next_poll:
            return
        self.next_poll=now+self.interval
        self.thread=threading.Thread(target=self._maintain,daemon=True,name="kb-consumption-reconcile")
        self.thread.start()


def main(argv=None):
    parser=argparse.ArgumentParser(description="Existing AI Core formal training worker")
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--generation",type=int)
    group.add_argument("--reconcile-run")
    group.add_argument("--prepare-run")
    parser.add_argument("--model-key",choices=("qwen35","coder"))
    parser.add_argument("--dataset-version")
    parser.add_argument("--dev-digest")
    parser.add_argument("--reservation-bytes",type=int)
    parser.add_argument("--request-id")
    parser.add_argument("--expires-at",type=int)
    args=parser.parse_args(argv)
    folder=os.environ.get("AI_CORE_TRAINING_STATE_DIR")
    require(bool(folder),"TRAINING_FORMAL_STATE_DIR_REQUIRED",503)
    if args.prepare_run is not None:
        from runtime.training_job import prepare
        from runtime.training_kb_transport import call
        # Only the existing configured job authority may prepare this job.
        path=os.environ.get("AI_CORE_TRAINING_AUTHORITY_MODULE")
        expected=os.environ.get("AI_CORE_TRAINING_AUTHORITY_SHA256")
        readers=configured_authority(path,expected)
        result=prepare(folder,model_key=args.model_key,run_id=args.prepare_run,
            version=args.dataset_version,dev_digest=args.dev_digest,
            reservation=args.reservation_bytes,request_id=args.request_id,expires_at=args.expires_at,
            read_prepared=lambda *a:call(folder,os.geteuid(),"prepare_formal_batch",*a),
            read_bound_batch=readers["read_authorized_verified_batch"],read_dev=readers["read_dev_holdout"])
        print(json.dumps(result,sort_keys=True),flush=True)
        return 0
    require(all(getattr(args,k) is None for k in ("dataset_version","dev_digest","reservation_bytes","request_id","expires_at")),
            "TRAINING_FORMAL_WORKER_CONFIG_INVALID",422)
    if args.reconcile_run is not None:
        require(args.model_key is not None,"TRAINING_MODEL_INVALID",422)
        reconcile_completed_batch(args.reconcile_run,args.model_key,os.environ.get("AI_CORE_TRAINING_AUTHORITY_MODULE"),os.environ.get("AI_CORE_TRAINING_AUTHORITY_SHA256"))
        return 0
    require(args.model_key is None,"TRAINING_MODEL_INVALID",422)
    return run_generation(folder,args.generation,
        os.environ.get("AI_CORE_TRAINING_AUTHORITY_MODULE"),
        os.environ.get("AI_CORE_TRAINING_AUTHORITY_SHA256"))

if __name__=="__main__":
    raise SystemExit(main())
