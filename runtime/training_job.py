"""Prepare the existing Core job and approval from a real verified KB snapshot.

This is a local owner operation, not a second scheduler or rights issuer.
No dataset/receipt may be provided by a CLI caller. The authenticated KB
reader and the independent DEV reader supply them. The normal Gate remains
the only dispatcher and the trainer revalidates everything before optimization.
"""
import base64
import hashlib
import json
import os
import stat
from pathlib import Path
import time

if __package__:
    from .training_control import require,sha,identifier,read_intent,reserve_intent,dispatch_path,validate_dispatch_intent
    from .training_owner import private_directory,digest as owner_digest
    from .model_gate import model_resource_lock,AdmissionError
    from .training_writer import read_record
    from .run_teacher_sft_v1 import BASE,CODER_BASE,INITIAL_SFT_PARAMS,run_paths,check_input_binding
    from .qwen_distillation import MODEL,CODER_MODEL,digest,read_verified_batch
else:
    from training_control import require,sha,identifier,read_intent,reserve_intent,dispatch_path,validate_dispatch_intent
    from training_owner import private_directory,digest as owner_digest
    from model_gate import model_resource_lock,AdmissionError
    from training_writer import read_record
    from run_teacher_sft_v1 import BASE,CODER_BASE,INITIAL_SFT_PARAMS,run_paths,check_input_binding
    from qwen_distillation import MODEL,CODER_MODEL,digest,read_verified_batch

FIELDS={"packet_digest","binding_sha256","dataset_version","dataset_digest","dev_holdout_digest",
        "checkpoint_manifest_sha256","memory_reservation_bytes","params","rights_receipt_sha256"}


def valid_job_fields(job):
    if not isinstance(job,dict):return False
    if set(job)==FIELDS:return True
    return (set(job)==FIELDS-{"memory_reservation_bytes"} and
            isinstance(job.get("dataset_version"),str) and job["dataset_version"].startswith("direct-native-decision-")
            and isinstance(job.get("params"),dict) and job["params"].get("objective")=="decision-v1")


def job_digest(job):
    return digest({k:v for k,v in job.items() if k!="packet_digest"})


def read_job(folder, packet):
    require(sha(packet),"TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    folder=Path(folder)/"training-owner"/"jobs"
    private_directory(folder,os.geteuid())
    value=read_intent(folder/(packet+".json"))
    require(valid_job_fields(value) and value["packet_digest"]==packet
            and job_digest(value)==packet,"TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    return value


def require_teacher_derived_rows(rows,retained_replay_asset_ids=None):
    """New rows must be teacher-derived; only the authenticated KB reader
    can identify retained rows of a consumed parent snapshot."""
    if __package__:
        from .qwen_distillation import is_teacher_derived
    else:
        from qwen_distillation import is_teacher_derived
    require(isinstance(rows,list) and bool(rows) and all(isinstance(row,dict) for row in rows),
            "TRAINING_FORMAL_TEACHER_ONLY_REQUIRED",403)
    retained=retained_replay_asset_ids if retained_replay_asset_ids is not None else []
    require(isinstance(retained,list) and all(identifier(aid) for aid in retained)
            and len(retained)==len(set(retained)),"TRAINING_FORMAL_REPLAY_BINDING_INVALID",403)
    if retained:
        ids=[row.get("source_asset_id") for row in rows]
        require(all(identifier(aid) for aid in ids) and len(ids)==len(set(ids))
                and set(retained)<set(ids),"TRAINING_FORMAL_REPLAY_BINDING_INVALID",403)
    def taught(row):
        return is_teacher_derived(row)
    new=[row for row in rows if row.get("source_asset_id") not in retained]
    require(bool(new) and all(taught(row) for row in new)
            and all(taught(row) or (row.get("source_asset_id") in retained
                    and "teacher_model" in row and row["teacher_model"] is None
                    and row.get("provenance")=="local_independently_verified") for row in rows),
            "TRAINING_FORMAL_TEACHER_ONLY_REQUIRED",403)


def native_prior_params(folder,model_key,prior_run_id):
    """Bind continuation to a completed, writer-issued same-model artifact."""
    if __package__:
        from .adapter_receipts import CandidateBinding,read_published_trained
    else:
        from adapter_receipts import CandidateBinding,read_published_trained
    require(model_key in ("qwen35","coder") and identifier(prior_run_id),
            "TRAINING_NATIVE_PREDECESSOR_INVALID",409)
    journal=read_record(Path(folder)/"training-writer-v1.json")
    prior=None if journal is None else journal.get("completed_runs",{}).get(prior_run_id)
    require(isinstance(prior,dict) and prior["model"]==model_key,
            "TRAINING_NATIVE_PREDECESSOR_NOT_COMPLETED",409)
    root,_=run_paths(prior_run_id,model_key=model_key)
    receipt=json.loads((root/"trained-receipt.json").read_bytes())
    binding=CandidateBinding(**receipt["binding"])
    read_published_trained(root,binding,int(time.time()))
    owner=receipt["owner_binding"]
    require(binding.run_id==prior_run_id and binding.dataset_version==prior_run_id and
            binding.model==(MODEL if model_key=="qwen35" else CODER_MODEL) and
            owner["generation"]==prior["generation"] and owner["binding_sha256"]==prior["binding_sha256"],
            "TRAINING_NATIVE_PREDECESSOR_BINDING_INVALID",409)
    report=json.loads((root/"training-result.json").read_bytes())
    artifacts=report["artifact_sha256"]
    require(isinstance(artifacts,dict) and set(artifacts)=={"adapter_config.json","adapter_model.safetensors"}
            and all(sha(v) for v in artifacts.values()),
            "TRAINING_NATIVE_PREDECESSOR_ARTIFACT_INVALID",409)
    return {**INITIAL_SFT_PARAMS,"previous_adapter":str(root),"previous_adapter_sha256":artifacts}


def validate_sft_params(folder,model_key,params,*,direct=False):
    require(isinstance(params,dict),"TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    base=dict(INITIAL_SFT_PARAMS)
    if direct:
        require(type(params.get("max_length")) is int and 2048<=params["max_length"]<=8192,
                "TRAINING_DIRECT_NATIVE_SEQUENCE_BUDGET_INVALID",403)
        base["max_length"]=params["max_length"]
    if params==base:
        return
    require(set(params)==set(base)|{"previous_adapter","previous_adapter_sha256"}
            and all(params[k]==v for k,v in base.items())
            and isinstance(params["previous_adapter"],str),
            "TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    prefix=model_key+"-formal-"
    name=Path(params["previous_adapter"]).name
    require(name.startswith(prefix),"TRAINING_NATIVE_PREDECESSOR_INVALID",409)
    expected=native_prior_params(folder,model_key,name[len(prefix):])
    expected["max_length"]=base["max_length"]
    require(params==expected,
            "TRAINING_NATIVE_PREDECESSOR_BINDING_INVALID",409)


class NativeSequenceBudgetExceeded(AdmissionError):
    """A verified original row cannot fit the current trainer's context.
    This is a pre-publication scheduling outcome, not denial of rights,
    completion, a model-load failure, or a DEV validation failure.
    """
    def __init__(self):
        super().__init__(422,"TRAINING_DIRECT_NATIVE_ROW_OVER_BUDGET")


def direct_native_sequence_budget(base,normalized,dev,model,*,education=False):
    """Size the existing training job from the original sequences; never truncate.
    Preflight uses only the pinned local tokenizer; no model allocation.
    """
    if __package__:
        from .qwen_distillation import native_pair_tokens,native_trajectory_tokens,completion_tokens,text_format_tokens,DistillationError
    else:
        from qwen_distillation import native_pair_tokens,native_trajectory_tokens,completion_tokens,text_format_tokens,DistillationError
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    longest=2048
    for row in normalized:
        if education:
            require(len(row)==4 and not row[3].get("direct_original") and isinstance(row[3].get("targets"),list) and not row[3].get("tools"),
                    "TRAINING_NATIVE_EDUCATION_REQUIRED",403)
            ids,_=text_format_tokens(tokenizer,row[2],row[3]["targets"],8192,model)
            longest=max(longest,len(ids))
            continue
        require(len(row)==4 and row[3].get("direct_original") is True,
                "TRAINING_NATIVE_ORIGINAL_REQUIRED",403)
        try:
            if "trajectory_completion_start" in row[3]:
                ids,_=native_trajectory_tokens(tokenizer,row[2],row[3]["trajectory_completion_start"],8192)
            else:ids,_=native_pair_tokens(tokenizer,row[2],8192)
        except DistillationError as exc:
            if str(exc)=="DISTILLATION_SEQUENCE_BUDGET_EXCEEDED":
                raise NativeSequenceBudgetExceeded() from exc
            raise
        longest=max(longest,len(ids))
    for row in dev:
        if model==MODEL:
            ids,_=completion_tokens(tokenizer,row[2],8192)
        else:
            ids,_=text_format_tokens(tokenizer,row[2],[len(row[2])-1],8192,model)
        longest=max(longest,len(ids))
    return min(8192,((longest+255)//256)*256)


def build_job(*,model_key,run_id,version,dev_digest,reservation,prepared,params=None,decision=False):
    require(model_key in ("qwen35","coder") and identifier(run_id) and identifier(version)
            and sha(dev_digest) and ((type(reservation) is int and 0<reservation<34*1024**3)
                                     or (decision and reservation is None)),
            "TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    require(isinstance(prepared,dict) and set(prepared)=={"batch","dev_rows"},
            "TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    b=prepared["batch"];dev=prepared["dev_rows"]
    fields={"dataset_version","dataset_digest","rights_receipt_sha256","rows"}
    require(isinstance(b,dict) and set(b) in (fields,fields|{"retained_replay_asset_ids"})
            and b["dataset_version"]==version and sha(b["dataset_digest"]) and sha(b["rights_receipt_sha256"])
            and isinstance(dev,list) and (bool(dev) or (decision and dev_digest==digest([]))),"TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    model,base=(MODEL,BASE) if model_key=="qwen35" else (CODER_MODEL,CODER_BASE)
    normalized=read_verified_batch(lambda _:b["rows"],version,model)
    require(not any(len(row)==4 and row[3].get("decision_only") for row in normalized) or decision,
            "DECISION_JOB_SCOPE_INVALID",403)
    check_input_binding(normalized,dev,b["dataset_digest"],dev_digest)
    output,_=run_paths(run_id,model_key=model_key)
    manifest_raw=base.with_name(base.name+".manifest.json").read_bytes()
    manifest=json.loads(manifest_raw)
    if decision:
        require(model_key=="qwen35" and (params is None or isinstance(params,dict) and set(params)=={"previous_decision"}) and run_id.startswith("decision-")
                and run_id!=version,"DECISION_JOB_SCOPE_INVALID",403)
        from runtime.decision_job import build_params
        params=build_params(base,b["rows"],normalized,dev,**({"previous":params["previous_decision"]} if params is not None else {}))
    else:
        params=dict(INITIAL_SFT_PARAMS if params is None else params)
    if not decision and version.startswith("native-education-"):
        require(isinstance(params.get("previous_adapter"),str),"TRAINING_NATIVE_PREDECESSOR_NOT_COMPLETED",409)
        params["max_length"]=direct_native_sequence_budget(base,normalized,dev,model,education=True)
    elif not decision and version.startswith("direct-native-"):
        params["max_length"]=direct_native_sequence_budget(base,normalized,dev,model)
    # Keep the exact existing run_teacher_sft_v1 binding contract.
    binding=digest({"model":model.split("/",1)[1],"dataset_version":version,
                    "dataset_digest":b["dataset_digest"],"holdout_digest":dev_digest,
                    "revision":manifest["revision"],"checkpoint_sha256":manifest["sha256"],
                    "params":params,"output":str(output),"run_id":run_id})
    body={"binding_sha256":binding,"dataset_version":version,"dataset_digest":b["dataset_digest"],
          "dev_holdout_digest":dev_digest,"checkpoint_manifest_sha256":hashlib.sha256(manifest_raw).hexdigest(),
          **({"memory_reservation_bytes":reservation} if reservation is not None else {}),
          "params":params,"rights_receipt_sha256":b["rights_receipt_sha256"]}
    return {"packet_digest":job_digest(body),**body}


def prepare(folder,*,model_key,run_id,version,dev_digest,reservation,request_id,expires_at,read_prepared,read_bound_batch,read_dev,teacher_only=False,prior_run_id=None,decision=False):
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
    if teacher_only:
        require(isinstance(prepared,dict) and isinstance(prepared.get("batch"),dict),
                "TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
        require_teacher_derived_rows(prepared["batch"].get("rows"),
                                     prepared["batch"].get("retained_replay_asset_ids"))
    require(not decision or (teacher_only and model_key=="qwen35"),
            "DECISION_JOB_SCOPE_INVALID",403)
    if decision and prior_run_id is not None:
        from runtime.decision_job import previous_reference
        params={"previous_decision":previous_reference(folder,prior_run_id)}
    else:params=None if prior_run_id is None else native_prior_params(folder,model_key,prior_run_id)
    # An already published immutable approval remains byte-identical even
    # when a newer owner no longer emits the historical reservation field.
    if decision and reservation is None:
        existing=read_intent(folder/"training-owner"/"approvals"/(request_id+".json"))
        if existing is not None:
            previous=read_job(folder,existing["packet_digest"])
            require(existing["run_id"]==run_id and existing["model"]==model_key and
                    existing["action"]=="start" and previous["dataset_version"]==version and
                    previous["params"].get("objective")=="decision-v1",
                    "TRAINING_FORMAL_JOB_CONFLICT",409)
            reservation=previous.get("memory_reservation_bytes")
    job=build_job(model_key=model_key,run_id=run_id,version=version,dev_digest=dev_digest,
                  reservation=reservation,prepared=prepared,params=params,**({"decision":True} if decision else {}))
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
    require(read_intent(approvals/(request_id+".prelease-failed.json")) is None,
            "TRAINING_PRELEASE_REQUEST_RETIRED",409)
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


def _private_raw(path, maximum=8192):
    """Exact existing private owner evidence, never caller-supplied JSON."""
    try:
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    with os.fdopen(fd,"rb") as f:
        st=os.fstat(f.fileno())
        require(stat.S_ISREG(st.st_mode) and st.st_uid==os.geteuid()
                and st.st_nlink==1 and not st.st_mode&0o077,
                "TRAINING_PRELEASE_EVIDENCE_INVALID",503)
        raw=f.read(maximum+1)
    require(0<len(raw)<=maximum,"TRAINING_PRELEASE_EVIDENCE_INVALID",503)
    return raw


FAILED_RETIREMENT_SCHEMA="gace.ai-core.failed-writer-retirement/v1"
FAILED_RETIREMENT_SCOPE="ABANDON_FAILED_TRAINING_FOR_MAINTENANCE"


def _failed_retirement_json(raw):
    def unique(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError("duplicate")
            result[key]=value
        return result
    try:
        result=json.loads(raw,object_pairs_hook=unique)
        if not isinstance(result,dict):raise ValueError("object required")
        return result
    except (ValueError,TypeError,UnicodeError) as exc:
        raise AdmissionError(409,"TRAINING_FAILED_RETIREMENT_EVIDENCE_INVALID") from exc


def _failed_retirement_snapshot(folder,generation,writer_sha256,lock_fd):
    """Read only original owner identities while the common EX fence is held."""
    require(type(generation) is int and generation>0 and sha(writer_sha256),
            "TRAINING_FAILED_RETIREMENT_BINDING_INVALID",422)
    folder=Path(folder); private_directory(folder,os.geteuid())
    owner=folder/"training-owner"; private_directory(owner,os.geteuid())
    approvals=owner/"approvals"; private_directory(approvals,os.geteuid())
    journal_path=folder/"training-writer-v1.json"
    journal=read_record(journal_path)
    raw=_private_raw(journal_path,maximum=4*1024*1024)
    require(raw is not None and hashlib.sha256(raw).hexdigest()==writer_sha256
            and _failed_retirement_json(raw)==journal and journal is not None and
            journal.get("schema")=="gace.ai-core.training-writer/v2" and
            journal.get("state")=="FAILED" and journal.get("epoch")==generation
            and journal.get("generation")==generation and journal["model"] in ("qwen35","coder")
            and journal["run_id"] not in journal.get("completed_runs",{}),
            "TRAINING_FAILED_RETIREMENT_WRITER_MISMATCH",409)
    import fcntl
    lock=os.fstat(lock_fd)
    live=(folder/"model-resource-v1.lock").lstat()
    require(stat.S_ISREG(live.st_mode) and live.st_uid==os.geteuid()
            and not live.st_mode&0o077 and live.st_nlink==1
            and (lock.st_dev,lock.st_ino)==(live.st_dev,live.st_ino)==(journal["lock_device"],journal["lock_inode"]),
            "TRAINING_FAILED_RETIREMENT_LOCK_MISMATCH",409)
    # For a caller-held fence this is idempotent on its exact descriptor;
    # never accept an unrelated/shared/unlocked descriptor without acquiring EX.
    try:fcntl.flock(lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError as exc:
        raise AdmissionError(429,"TRAINING_FAILED_RETIREMENT_LOCK_BUSY") from exc
    # Both paths must be absent, not just omitted from a status projection.
    require(read_intent(dispatch_path(folder,generation)) is None and
            read_intent(folder/("training-stop-%d.json"%generation)) is None,
            "TRAINING_FAILED_RETIREMENT_PENDING_INTENT",409)
    prior=generation-1
    names={"dispatch":dispatch_path(folder,prior),
           "launch":folder/("training-owner-launch-%d.json"%prior),
           "spawn":folder/("training-owner-spawn-%d.json"%prior),
           "worker_log":folder/("training-owner-worker-%d.log"%prior)}
    originals={k:_private_raw(p,maximum=1024*1024 if k=="worker_log" else 16384) for k,p in names.items()}
    require(all(v is not None for v in originals.values()),
            "TRAINING_FAILED_RETIREMENT_EVIDENCE_MISSING",409)
    dispatch,launch,spawn=(_failed_retirement_json(originals[k]) for k in ("dispatch","launch","spawn"))
    validate_dispatch_intent(dispatch,prior)
    req=dispatch["request_id"]
    approval_path=approvals/(req+".json")
    approval=read_intent(approval_path); approval_raw=_private_raw(approval_path,maximum=16384)
    require(approval_raw is not None and _failed_retirement_json(approval_raw)==approval
            and dispatch["state"]=="ACKNOWLEDGED"
            and {k:v for k,v in dispatch.items() if k not in ("schema","state","worker_receipt")}==approval
            and (dispatch["run_id"],dispatch["model"],dispatch["binding_sha256"])==
                (journal["run_id"],journal["model"],journal["binding_sha256"])
            and launch=={"schema":"gace.ai-core.owner-launch/v1","approved_digest":owner_digest(approval),
                         "request_id":req,"state":"RESERVED"}
            and set(spawn)==set(launch)|{"pid","start_ticks","argv_sha256","worker_source_sha256"}
            and spawn.get("schema")==launch["schema"] and spawn.get("request_id")==req
            and spawn.get("state")=="SPAWNED" and spawn.get("approved_digest")==owner_digest(approval)
            and type(spawn.get("pid")) is int and spawn["pid"]>0
            and type(spawn.get("start_ticks")) is int and spawn["start_ticks"]>0
            and sha(spawn.get("argv_sha256")) and sha(spawn.get("worker_source_sha256"))
            and spawn["pid"]==journal["process_id"]
            and dispatch["worker_receipt"]=={"request_id":req,
                "worker_id":"pid-%d-%d"%(spawn["pid"],spawn["start_ticks"]),
                "evidence_sha256":owner_digest(spawn)},
            "TRAINING_FAILED_RETIREMENT_SPAWN_MISMATCH",409)
    job=read_job(folder,dispatch["packet_digest"])
    job_raw=_private_raw(owner/"jobs"/(dispatch["packet_digest"]+".json"),maximum=16384)
    require(job_raw is not None and _failed_retirement_json(job_raw)==job
            and job["binding_sha256"]==journal["binding_sha256"] and sha(job["rights_receipt_sha256"]),
            "TRAINING_FAILED_RETIREMENT_JOB_MISMATCH",409)
    output,_=run_paths(journal["run_id"],model_key=journal["model"])
    # Inaccessible/missing output root is not evidence of absence.
    try:
        require(output.parent.is_dir() and output.parent.resolve(strict=True)==output.parent.absolute(),
                "TRAINING_FAILED_RETIREMENT_ARTIFACT_UNVERIFIED",409)
        for target in (output,output.with_name(output.name+".partial"),output.with_name(output.name+".optimizer")):
            try:target.lstat()
            except FileNotFoundError:continue
            raise AdmissionError(409,"TRAINING_FAILED_RETIREMENT_ARTIFACT_PRESENT")
    except OSError as exc:
        raise AdmissionError(409,"TRAINING_FAILED_RETIREMENT_ARTIFACT_UNVERIFIED") from exc
    # A PID check in the current namespace cannot prove an exited prior
    # container's worker. Require an independent original-owner exit receipt.
    return {"generation":generation,"model":journal["model"],"run_id":journal["run_id"],
        "writer_id":journal["writer_id"],"binding_sha256":journal["binding_sha256"],
        "writer_sha256":writer_sha256,"packet_digest":dispatch["packet_digest"],
        "rights_receipt_sha256":job["rights_receipt_sha256"],
        "original_approval_sha256":hashlib.sha256(approval_raw).hexdigest(),
        "job_sha256":hashlib.sha256(job_raw).hexdigest(),
        **{k+"_sha256":hashlib.sha256(v).hexdigest() for k,v in originals.items()}}


def _failed_retirement_material(folder,generation,binding):
    """Only the existing Owner's private provisioned approval/evidence, never caller proof."""
    approvals=Path(folder)/"training-owner"/"approvals"
    stem="failed-writer-retirement-%d"%generation
    paths={k:approvals/(stem+suffix) for k,suffix in
           (("approval",".approval.json"),("evidence",".evidence.json"),("receipt",".json"))}
    raw={k:_private_raw(paths[k],maximum=16384) for k in ("approval","evidence")}
    require(all(v is not None for v in raw.values()),"TRAINING_FAILED_RETIREMENT_OWNER_PROOF_REQUIRED",403)
    approval,evidence=(_failed_retirement_json(raw[k]) for k in ("approval","evidence"))
    binding_digest=owner_digest(binding)
    require(isinstance(evidence,dict) and set(evidence)=={"schema","binding_digest","worker_exit","external_effects","artifact_state"}
            and evidence["schema"]=="gace.ai-core.failed-writer-terminal-evidence/v1"
            and evidence["binding_digest"]==binding_digest and evidence["artifact_state"]=="ABSENT_VERIFIED"
            and isinstance(evidence["worker_exit"],dict)
            and set(evidence["worker_exit"])=={"status","spawn_sha256","worker_log_sha256","exit_receipt_sha256"}
            and evidence["worker_exit"]["status"]=="ORIGINAL_OWNER_EXIT_VERIFIED"
            and evidence["worker_exit"]["spawn_sha256"]==binding["spawn_sha256"]
            and evidence["worker_exit"]["worker_log_sha256"]==binding["worker_log_sha256"]
            and sha(evidence["worker_exit"]["exit_receipt_sha256"])
            and isinstance(evidence["external_effects"],dict)
            and set(evidence["external_effects"])=={"status","packet_digest","rights_receipt_sha256","reconciliation_sha256"}
            and evidence["external_effects"]["status"]=="RECONCILED_NO_PENDING_EFFECTS"
            and evidence["external_effects"]["packet_digest"]==binding["packet_digest"]
            and evidence["external_effects"]["rights_receipt_sha256"]==binding["rights_receipt_sha256"]
            and sha(evidence["external_effects"]["reconciliation_sha256"]),
            "TRAINING_FAILED_RETIREMENT_TERMINAL_EVIDENCE_INVALID",409)
    require(isinstance(approval,dict) and set(approval)=={"schema","scope","binding_digest","evidence_sha256","decision_sha256","expires_at"}
            and approval["schema"]=="gace.ai-core.failed-writer-retirement-approval/v1"
            and approval["scope"]==FAILED_RETIREMENT_SCOPE and approval["binding_digest"]==binding_digest
            and approval["evidence_sha256"]==hashlib.sha256(raw["evidence"]).hexdigest()
            and sha(approval["decision_sha256"]) and type(approval["expires_at"]) is int and approval["expires_at"]>0,
            "TRAINING_FAILED_RETIREMENT_APPROVAL_INVALID",403)
    receipt={"schema":FAILED_RETIREMENT_SCHEMA,"state":"RETIRED_FAILED_FOR_MAINTENANCE",
             "scope":FAILED_RETIREMENT_SCOPE,"binding":binding,
             "approval_sha256":hashlib.sha256(raw["approval"]).hexdigest(),
             "evidence_sha256":hashlib.sha256(raw["evidence"]).hexdigest(),
             "decision_sha256":approval["decision_sha256"]}
    receipt["receipt_sha256"]=owner_digest(receipt)
    return paths["receipt"],receipt,approval["expires_at"]


def _read_failed_writer_retirement_locked(folder,*,expected_generation,expected_writer_sha256,lock_fd):
    """Verify under caller's existing common exclusive lock; no writes."""
    binding=_failed_retirement_snapshot(folder,expected_generation,expected_writer_sha256,lock_fd)
    path,expected,_=_failed_retirement_material(folder,expected_generation,binding)
    require(read_intent(path)==expected,"TRAINING_FAILED_RETIREMENT_RECEIPT_INVALID",409)
    require(_failed_retirement_snapshot(folder,expected_generation,expected_writer_sha256,lock_fd)==binding
            and _failed_retirement_material(folder,expected_generation,binding)[1]==expected
            and read_intent(path)==expected,"TRAINING_FAILED_RETIREMENT_EVIDENCE_CHANGED",409)
    return expected


def read_failed_writer_retirement(folder,*,expected_generation,expected_writer_sha256):
    with model_resource_lock(folder,exclusive=True) as fd:
        return _read_failed_writer_retirement_locked(folder,expected_generation=expected_generation,
            expected_writer_sha256=expected_writer_sha256,lock_fd=fd)


def retire_failed_writer(folder,*,expected_generation,expected_writer_sha256):
    """Owner-local abandonment receipt; no training, journal edits or history promotion."""
    with model_resource_lock(folder,exclusive=True) as fd:
        binding=_failed_retirement_snapshot(folder,expected_generation,expected_writer_sha256,fd)
        path,receipt,expiry=_failed_retirement_material(folder,expected_generation,binding)
        prior=read_intent(path)
        if prior is None:
            require(expiry>int(time.time()),"TRAINING_FAILED_RETIREMENT_APPROVAL_EXPIRED",403)
            require(_failed_retirement_snapshot(folder,expected_generation,expected_writer_sha256,fd)==binding
                    and _failed_retirement_material(folder,expected_generation,binding)==(path,receipt,expiry),
                    "TRAINING_FAILED_RETIREMENT_EVIDENCE_CHANGED",409)
            reserve_intent(path,receipt)
        else:
            require(prior==receipt,"TRAINING_FAILED_RETIREMENT_RECEIPT_INVALID",409)
        return _read_failed_writer_retirement_locked(folder,expected_generation=expected_generation,
            expected_writer_sha256=expected_writer_sha256,lock_fd=fd)


def retire_failed_prelease(folder, request_id):
    """Reconcile a *known*, exited pre-lease worker without replaying it.

    The original dispatch, approval, spawn and exact traceback are retained
    in one immutable receipt. A new request may use the same run and batch
    only after the existing live slots are retired. Unknown or trained
    outcomes, living workers and any writer/checkpoint effects are denied.
    This is an owner-local recovery operation, not a public grant or trainer.
    """
    require(identifier(request_id),"TRAINING_PRELEASE_REQUEST_INVALID",422)
    folder=Path(folder); private_directory(folder,os.geteuid())
    approvals=folder/"training-owner"/"approvals"
    private_directory(approvals,os.geteuid())
    marker=approvals/(request_id+".prelease-failed.json")
    with model_resource_lock(folder,exclusive=True):
        approval=read_intent(approvals/(request_id+".json"))
        require(isinstance(approval,dict) and approval.get("request_id")==request_id
                and (approval.get("action")=="start" or
                     (approval.get("action")=="recovery" and request_id.startswith("auto-decision-recovery-")
                      and approval.get("model")=="qwen35" and approval.get("run_id","").startswith("decision-")))
                and approval.get("model") in ("qwen35","coder")
                and type(approval.get("expected_generation")) is int
                and identifier(approval.get("run_id")) and sha(approval.get("packet_digest")),
                "TRAINING_PRELEASE_APPROVAL_INVALID",409)
        g=approval["expected_generation"]
        journal=read_record(folder/"training-writer-v1.json")
        recovery=approval["action"]=="recovery"
        if recovery:
            from runtime.training_control import stop_requested
            require(journal is not None and journal["state"]=="STOPPED" and journal["epoch"]==g
                    and journal["run_id"]==approval["run_id"] and journal["model"]==approval["model"]
                    and journal["binding_sha256"]==approval["binding_sha256"]
                    and not stop_requested(folder,journal),
                    "TRAINING_PRELEASE_WRITER_EFFECT_PRESENT",409)
        else:
            require((journal is None and g==0) or (journal is not None and
                    journal["state"]=="RELEASED" and journal["epoch"]==g and
                    journal["run_id"]!=approval["run_id"] and
                    approval["run_id"] not in journal.get("completed_runs",{})),
                    "TRAINING_PRELEASE_WRITER_EFFECT_PRESENT",409)
        job=read_job(folder,approval["packet_digest"])
        require(job["binding_sha256"]==approval["binding_sha256"],
                "TRAINING_PRELEASE_JOB_MISMATCH",409)
        out,_=run_paths(approval["run_id"],model_key=approval["model"])
        require(not any(os.path.lexists(p) for p in (out,out.with_name(out.name+".partial"))),
                "TRAINING_PRELEASE_ARTIFACT_PRESENT",409)
        cp=out.with_name(out.name+".optimizer")
        if recovery:
            from runtime.qwen_distillation import OptimizerCheckpoint,file_digest
            from runtime.decision_job import pause_checkpoint_lineage
            require(job["params"].get("objective")=="decision-v1" and cp.is_dir() and not cp.is_symlink(),
                    "TRAINING_PRELEASE_ARTIFACT_PRESENT",409)
            private_directory(cp,os.geteuid())
            pause=read_intent(cp/("resource-pause-%d.json"%g))
            ref=read_intent(cp/"latest.json")
            require(isinstance(pause,dict) and pause.get("schema") in
                    ("gace.decision-resource-pause/v1","gace.decision-resource-pause/v2")
                    and pause.get("generation")==g and pause.get("run_id")==journal["run_id"]
                    and pause.get("writer_id")==journal["writer_id"]
                    and pause.get("binding_sha256")==journal["binding_sha256"]
                    and pause.get("packet_digest")==approval["packet_digest"]
                    and isinstance(ref,dict) and pause.get("checkpoint")==ref
                    and ref.get("schema")==OptimizerCheckpoint.SCHEMA
                    and pause_checkpoint_lineage(folder,cp,approval["packet_digest"],journal,ref)
                    and type(ref.get("step")) is int and ref["step"]>0
                    and sha(ref.get("state_sha256"))
                    and ref.get("directory")==f"step-{ref['step']:08d}-{ref['state_sha256']}",
                    "TRAINING_PRELEASE_ARTIFACT_PRESENT",409)
            state=cp/ref["directory"]/"state.pt"
            OptimizerCheckpoint._private(state.parent,directory=True)
            OptimizerCheckpoint._private(state)
            require(file_digest(state)==ref["state_sha256"],"TRAINING_PRELEASE_ARTIFACT_PRESENT",409)
        else:
            require(not os.path.lexists(cp),"TRAINING_PRELEASE_ARTIFACT_PRESENT",409)
        names={"dispatch":dispatch_path(folder,g),"launch":folder/("training-owner-launch-%d.json"%g),
               "spawn":folder/("training-owner-spawn-%d.json"%g),
               "worker_log":folder/("training-owner-worker-%d.log"%g)}
        prior=read_intent(marker)
        originals={k:_private_raw(p) for k,p in names.items()}
        if prior is None:
            require(all(v is not None for v in originals.values()),
                    "TRAINING_PRELEASE_EVIDENCE_MISSING",409)
            raw=originals
        else:
            require(prior.get("schema")=="gace.ai-core.prelease-failure/v1"
                    and prior.get("request_id")==request_id and prior.get("generation")==g
                    and isinstance(prior.get("originals"),dict)
                    and set(prior["originals"])==set(names),
                    "TRAINING_PRELEASE_RECEIPT_INVALID",503)
            raw={k:base64.b64decode(v["bytes_b64"],validate=True) for k,v in prior["originals"].items()}
            require(all(hashlib.sha256(v).hexdigest()==prior["originals"][k]["sha256"]
                        and (originals[k] is None or originals[k]==v) for k,v in raw.items()),
                    "TRAINING_PRELEASE_EVIDENCE_CHANGED",409)
        dispatch,launch,spawn=(json.loads(raw[k]) for k in ("dispatch","launch","spawn"))
        validate_dispatch_intent(dispatch,g)
        require(dispatch["state"]=="ACKNOWLEDGED" and
                {k:v for k,v in dispatch.items() if k not in ("schema","state","worker_receipt")}==approval
                and launch=={"schema":"gace.ai-core.owner-launch/v1","approved_digest":owner_digest(approval),
                             "request_id":request_id,"state":"RESERVED"}
                and spawn.get("request_id")==request_id and spawn.get("state")=="SPAWNED"
                and spawn.get("approved_digest")==owner_digest(approval)
                and type(spawn.get("pid")) is int and spawn["pid"]>0
                and type(spawn.get("start_ticks")) is int and spawn["start_ticks"]>0
                and dispatch["worker_receipt"]=={"request_id":request_id,
                    "worker_id":"pid-%d-%d"%(spawn["pid"],spawn["start_ticks"]),
                    "evidence_sha256":owner_digest(spawn)},
                "TRAINING_PRELEASE_SPAWN_MISMATCH",409)
        try:
            fields=(Path("/proc")/str(spawn["pid"])/"stat").read_text().rsplit(")",1)[1].split()
        except FileNotFoundError:
            fields=None
        if fields is not None:
            require(int(fields[19])!=spawn["start_ticks"] or fields[0]=="Z",
                    "TRAINING_PRELEASE_WORKER_STILL_ALIVE",409)
        text=raw["worker_log"].decode("utf-8")
        lines=text.rstrip().splitlines()
        allowed=("TRAINING_MEMORY_RESERVATION_DENIED","TRAINING_HOST_MEMORY_RESERVATION_DENIED",
                 "TRAINING_GATE_NOT_DRAINED","TRAINING_INFERENCE_WAITERS_PRESENT")
        reason=next((v for v in allowed if lines and lines[-1] in
                     ("model_gate.AdmissionError: "+v,"runtime.model_gate.AdmissionError: "+v)),None)
        require(reason is not None and "acquire_training_writer" in text
                and not any(v in text for v in ("STARTED_OWNER_VALIDATED_ENTRY","STEP_SAVED","FINISHED")),
                "TRAINING_PRELEASE_OUTCOME_UNKNOWN",409)
        receipt={"schema":"gace.ai-core.prelease-failure/v1","request_id":request_id,
                 "generation":g,"run_id":approval["run_id"],"packet_digest":approval["packet_digest"],
                 "reason":reason,"approval_sha256":hashlib.sha256(_private_raw(approvals/(request_id+".json"))).hexdigest(),
                 "originals":{k:{"sha256":hashlib.sha256(v).hexdigest(),"bytes_b64":base64.b64encode(v).decode("ascii")} for k,v in raw.items()}}
        if prior is None:
            reserve_intent(marker,receipt)
        else:
            require(prior==receipt,"TRAINING_PRELEASE_RECEIPT_CHANGED",503)
        require(read_intent(marker)==receipt,"TRAINING_PRELEASE_RECEIPT_CHANGED",503)
        # Retire the dispatch slot last. At every crash boundary the old
        # request is either still reserved or explicitly retired. No source
        # bytes are lost, and no old approval can launch a new worker.
        for k in ("launch","spawn","worker_log","dispatch"):
            path=names[k];live=_private_raw(path)
            require(live is None or live==raw[k],"TRAINING_PRELEASE_EVIDENCE_CHANGED",409)
            if live is not None:path.unlink()
            fd=os.open(folder,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
        require(read_record(folder/"training-writer-v1.json")==journal and
                read_intent(dispatch_path(folder,g)) is None,
                "TRAINING_PRELEASE_RECONCILIATION_CHANGED",503)
        return {"request_id":request_id,"run_id":approval["run_id"],"generation":g,
                "reason":reason,"state":"RETIRED_BEFORE_WRITER","receipt_sha256":digest(receipt)}

def reconcile_automatic_decision_prelease(folder):
    """Retire only proven pre-lease failures of the existing automatic decision job."""
    from runtime.training_control import writer_status
    folder=Path(folder)
    state=writer_status(folder)
    pending=state["dispatch"]
    recovery=state["state"]=="STOPPED"
    prefix="auto-decision-recovery-" if recovery else "auto-native-"
    if (state["state"] not in ("NO_RECORD","RELEASED","STOPPED") or
            state["kernel_lock"]!="SHARED_AVAILABLE" or not pending or
            pending["state"]!="ACKNOWLEDGED_WAITING_WRITER" or
            not pending["request_id"].startswith(prefix) or
            not pending["run_id"].startswith("decision-")):
        return None
    d=read_intent(dispatch_path(folder,pending["previous_generation"]))
    if (not d or d["state"]!="ACKNOWLEDGED" or d["request_id"]!=pending["request_id"] or
            d["run_id"]!=pending["run_id"] or d["action"]!=("recovery" if recovery else "start")
            or d["model"]!="qwen35"):
        return None
    job=read_job(folder,d["packet_digest"])
    if job["params"].get("objective")!="decision-v1" or job["binding_sha256"]!=d["binding_sha256"]:
        return None
    # Do not infer failure from a missing process, timeout, or missing log.
    # The existing retirement function checks the original spawn, exact
    # known resource exception, absent optimizer/output, and live writer.
    try:
        return retire_failed_prelease(folder,d["request_id"])
    except AdmissionError as exc:
        if exc.code in ("TRAINING_PRELEASE_WORKER_STILL_ALIVE","TRAINING_PRELEASE_OUTCOME_UNKNOWN",
                        "TRAINING_PRELEASE_EVIDENCE_MISSING","MODEL_RESOURCE_LEASE_BUSY",
                        "TRAINING_PRELEASE_WRITER_EFFECT_PRESENT","TRAINING_PRELEASE_ARTIFACT_PRESENT"):
            return None
        raise


def decision_retry_request(folder,request_id,run_id,generation,reservation=None):
    """Reuse existing retirement evidence; no repeat until resource admission is possible."""
    from runtime.training_writer import resource_snapshot,decision_live_memory_ready
    approvals=Path(folder)/"training-owner"/"approvals"
    while True:
        marker=read_intent(approvals/(request_id+".prelease-failed.json"))
        if marker is None:
            return request_id
        require(marker.get("schema")=="gace.ai-core.prelease-failure/v1" and
                marker.get("request_id")==request_id and marker.get("run_id")==run_id and
                marker.get("generation")==generation,
                "TRAINING_PRELEASE_RECEIPT_INVALID",503)
        live=resource_snapshot()
        # A failed cold-load check records the actual required increment.
        # Do not repeatedly dispatch the same stage at unchanged capacity.
        extra=0
        try:
            raw=base64.b64decode(marker["originals"]["worker_log"]["bytes_b64"],validate=True)
            require(hashlib.sha256(raw).hexdigest()==marker["originals"]["worker_log"]["sha256"],
                    "TRAINING_PRELEASE_RECEIPT_INVALID",503)
            for line in raw.decode("utf-8").splitlines():
                if line.startswith('{"status": "DECISION_LIVE_HEADROOM_WAIT"'):
                    evidence=json.loads(line)
                    value=evidence["next_stage_bytes"]
                    require(type(value) is int and value>=0,"TRAINING_PRELEASE_RECEIPT_INVALID",503)
                    extra=max(extra,value)
        except (KeyError,ValueError,TypeError) as exc:
            raise AdmissionError(503,"TRAINING_PRELEASE_RECEIPT_INVALID") from exc
        if not decision_live_memory_ready(live,extra):
            return None
        # The immutable prior receipt is part of the new request identity.
        # A repeat prepare before dispatch therefore produces the same ID.
        prefix="auto-decision-recovery-" if request_id.startswith("auto-decision-recovery-") else "auto-native-"
        request_id=prefix+digest([request_id,marker])[:32]

