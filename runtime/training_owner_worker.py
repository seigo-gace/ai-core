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


def reconcile_completed_batch(run_id,model_key,authority_module,authority_sha256):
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
