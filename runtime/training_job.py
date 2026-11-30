"""Prepare the existing Core job and approval from a real verified KB snapshot.

This is a local owner operation, not a second scheduler or rights issuer.
No dataset/receipt may be provided by a CLI caller. The authenticated KB
reader and the independent DEV reader supply them. The normal Gate remains
the only dispatcher and the trainer revalidates everything before optimization.
"""
import hashlib
import json
import os
from pathlib import Path
import time

if __package__:
    from .training_control import require,sha,identifier,read_intent,reserve_intent
    from .training_owner import private_directory
    from .training_writer import read_record
    from .run_teacher_sft_v1 import BASE,CODER_BASE,INITIAL_SFT_PARAMS,run_paths,check_input_binding
    from .qwen_distillation import MODEL,CODER_MODEL,digest,read_verified_batch
else:
    from training_control import require,sha,identifier,read_intent,reserve_intent
    from training_owner import private_directory
    from training_writer import read_record
    from run_teacher_sft_v1 import BASE,CODER_BASE,INITIAL_SFT_PARAMS,run_paths,check_input_binding
    from qwen_distillation import MODEL,CODER_MODEL,digest,read_verified_batch

FIELDS={"packet_digest","binding_sha256","dataset_version","dataset_digest","dev_holdout_digest",
        "checkpoint_manifest_sha256","memory_reservation_bytes","params","rights_receipt_sha256"}


def job_digest(job):
    return digest({k:v for k,v in job.items() if k!="packet_digest"})


def read_job(folder, packet):
    require(sha(packet),"TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    folder=Path(folder)/"training-owner"/"jobs"
    private_directory(folder,os.geteuid())
    value=read_intent(folder/(packet+".json"))
    require(isinstance(value,dict) and set(value)==FIELDS and value["packet_digest"]==packet
            and job_digest(value)==packet,"TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    return value


def build_job(*,model_key,run_id,version,dev_digest,reservation,prepared):
    require(model_key in ("qwen35","coder") and identifier(run_id) and identifier(version)
            and sha(dev_digest) and type(reservation) is int and 0<reservation<34*1024**3,
            "TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    require(isinstance(prepared,dict) and set(prepared)=={"batch","dev_rows"},
            "TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    b=prepared["batch"];dev=prepared["dev_rows"]
    require(isinstance(b,dict) and set(b)=={"dataset_version","dataset_digest","rights_receipt_sha256","rows"}
            and b["dataset_version"]==version and sha(b["dataset_digest"]) and sha(b["rights_receipt_sha256"])
            and isinstance(dev,list) and bool(dev),"TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    model,base=(MODEL,BASE) if model_key=="qwen35" else (CODER_MODEL,CODER_BASE)
    normalized=read_verified_batch(lambda _:b["rows"],version,model)
    check_input_binding(normalized,dev,b["dataset_digest"],dev_digest)
    output,_=run_paths(run_id,model_key=model_key)
    manifest_raw=base.with_name(base.name+".manifest.json").read_bytes()
    manifest=json.loads(manifest_raw)
    params=dict(INITIAL_SFT_PARAMS)
    # Keep the exact existing run_teacher_sft_v1 binding contract.
    binding=digest({"model":model.split("/",1)[1],"dataset_version":version,
                    "dataset_digest":b["dataset_digest"],"holdout_digest":dev_digest,
                    "revision":manifest["revision"],"checkpoint_sha256":manifest["sha256"],
                    "params":params,"output":str(output),"run_id":run_id})
    body={"binding_sha256":binding,"dataset_version":version,"dataset_digest":b["dataset_digest"],
          "dev_holdout_digest":dev_digest,"checkpoint_manifest_sha256":hashlib.sha256(manifest_raw).hexdigest(),
          "memory_reservation_bytes":reservation,"params":params,"rights_receipt_sha256":b["rights_receipt_sha256"]}
    return {"packet_digest":job_digest(body),**body}


def prepare(folder,*,model_key,run_id,version,dev_digest,reservation,request_id,expires_at,read_prepared,read_bound_batch,read_dev):
    """Create the existing immutable job/approval only after real owner readback.

    Re-read the final job-bound batch and DEV before publishing either file.
    There is no dispatch, model allocation, grant generation or optimizer here.
    Exact retries reuse existing bytes; different bindings never overwrite.
    """
    folder=Path(folder)
    private_directory(folder,os.geteuid())
    require(all(callable(f) for f in (read_prepared,read_bound_batch,read_dev)) and
            identifier(request_id) and type(expires_at) is int and int(time.time())<expires_at,
            "TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    require(model_key in ("qwen35","coder"),"TRAINING_MODEL_INVALID",422)
    model=MODEL if model_key=="qwen35" else CODER_MODEL
    prepared=json.loads(json.dumps(read_prepared(version,model,dev_digest),allow_nan=False))
    job=build_job(model_key=model_key,run_id=run_id,version=version,dev_digest=dev_digest,
                  reservation=reservation,prepared=prepared)
    current=read_bound_batch(job)
    require(current==prepared["batch"] and read_dev(version,dev_digest)==prepared["dev_rows"],
            "TRAINING_FORMAL_PACKET_OR_RIGHTS_CHANGED",403)
    journal=read_record(folder/"training-writer-v1.json")
    require(journal is None or (journal["state"]=="RELEASED" and journal["run_id"]!=run_id
            and run_id not in journal.get("completed_runs",{})),
            "TRAINING_CONTROL_RECOVERY_REQUIRED",409)
    generation=0 if journal is None else journal["epoch"]
    require(expires_at>int(time.time()),"TRAINING_CONTROL_ACTION_EXPIRED",403)
    directory=folder/"training-owner"
    private_directory(directory,os.geteuid())
    jobs=directory/"jobs"
    jobs.mkdir(mode=0o700,exist_ok=True)
    private_directory(jobs,os.geteuid())
    approvals=directory/"approvals"
    private_directory(approvals,os.geteuid())
    packet=job["packet_digest"]
    approval={"request_id":request_id,"run_id":run_id,"expected_generation":generation,
              "packet_digest":packet,"action":"start","model":model_key,
              "binding_sha256":job["binding_sha256"],"expires_at":expires_at}
    approval["approval_digest"]=digest(approval)
    def exact_publish(path,value):
        previous=read_intent(path)
        if previous is None:
            reserve_intent(path,value)
        else:
            require(previous==value,"TRAINING_FORMAL_JOB_CONFLICT",409)
        require(read_intent(path)==value,"TRAINING_FORMAL_JOB_CONFLICT",409)
    exact_publish(jobs/(packet+".json"),job)
    require(read_job(folder,packet)==job,"TRAINING_FORMAL_JOB_CONFLICT",409)
    exact_publish(approvals/(request_id+".json"),approval)
    # Only the request fields are returned. The existing Gate consumes them.
    return {k:approval[k] for k in ("request_id","run_id","expected_generation","packet_digest","approval_digest")}
