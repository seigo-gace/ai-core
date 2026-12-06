"""Decision objective of the existing formal owner; not a second worker."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
from .qwen_distillation import MODEL, digest, file_digest, HASH
from .decision_data import explicit_decision, project_rows, read_bound_decisions
from .decision_distillation import load_cpu_candidate, iter_prepared_batches, predict_prepared_cpu, train_cpu_batches
from .decision_artifacts import publish_candidate, read_candidate
from .training_control import verify_dispatch
from .training_writer import (acquire_training_writer, read_record, resource_snapshot, GIB, require,
                              DECISION_MEMORY_MARGIN, decision_live_memory_ready, decision_model_load_bytes,native_generation_run)
from .model_gate import AdmissionError
from .run_teacher_sft_v1 import BASE, run_paths

FIXED={"objective":"decision-v1","dtype":"bfloat16","cpu_threads":3,"seed":42,
       "lora_rank":16,"lora_lr":1e-4,"head_lr":2e-4}

def _sha(v):
    return isinstance(v,str) and HASH.fullmatch(v) is not None

def dev_projection(dev):
    """Owner-provided independent hard gold; preserve original system context."""
    out=[]
    for case,sha,messages in dev:
        if (len(messages)!=3 or [m["role"] for m in messages]!=["system","user","assistant"]
                or sha!=digest(messages)):
            raise ValueError("DECISION_DEV_BINDING_INVALID")
        row=explicit_decision(messages[1:])
        if row is None or sorted(row["target"])!=[0]*(len(row["target"])-1)+[1]:
            continue
        out.append({"case_id":case,"source_example_digest":sha,
                    "row":{**row,"state":{"system":messages[0]["content"],"state":row["state"]}},
                    "gold_index":row["target"].index(1)})
    return out

def validate_params(params):
    fields=set(FIXED)|{"projection_digest","dev_projection_digest","max_length","max_batch_tokens"}
    optional = {"previous_decision","save_state_every","batch_policy"}
    allowed = isinstance(params,dict) and fields <= set(params) <= fields|optional
    if (not allowed or any(params.get(k)!=v for k,v in FIXED.items() if k not in ("dtype","cpu_threads"))
            or params.get("dtype") not in ("bfloat16","float32")
            or type(params.get("cpu_threads")) is not int or params["cpu_threads"] not in (3,6)
            or not _sha(params["projection_digest"]) or not _sha(params["dev_projection_digest"])
            or type(params["max_length"]) is not int or not 2048<=params["max_length"]<=8192
            or params["max_length"]!=params["max_batch_tokens"]):
        raise ValueError("DECISION_JOB_PARAMS_INVALID")
    if "batch_policy" in params and params["batch_policy"] != "token-budget":
        raise ValueError("DECISION_BATCH_POLICY_INVALID")
    if "save_state_every" in params and (type(params["save_state_every"]) is not int or params["save_state_every"] < 1):
        raise ValueError("DECISION_CHECKPOINT_INTERVAL_INVALID")
    if "previous_decision" in params:
        from .training_control import identifier
        prior=params["previous_decision"]
        if (not isinstance(prior,dict) or set(prior)!={"run_id","manifest_sha256"}
                or not identifier(prior["run_id"]) or not prior["run_id"].startswith("decision-")
                or not _sha(prior["manifest_sha256"])):
            raise ValueError("DECISION_PREDECESSOR_INVALID")


def previous_reference(folder,run_id,expected_sha256=None):
    """Only a completed existing writer generation can initialize continuation."""
    from .training_control import identifier
    from .training_job import read_job
    if not identifier(run_id) or not run_id.startswith("decision-"):
        raise ValueError("DECISION_PREDECESSOR_INVALID")
    root,_=run_paths(run_id,model_key="qwen35")
    result=reconcile_completed(root,run_id,read_job=lambda packet:read_job(folder,packet),folder=folder)
    actual=result["manifest_sha256"]
    if expected_sha256 is not None and actual!=expected_sha256:
        raise ValueError("DECISION_PREDECESSOR_MANIFEST_CHANGED")
    return {"run_id":run_id,"manifest_sha256":actual}


def check_decision_dev(decisions,dev,*,deferred=False):
    holdout=dev_projection(dev)
    # Empty DEV is an explicit unassessed training-only choice, never an
    # independent evaluation receipt. Only the already validated, publisher-
    # pinned SargeDev original full distributions may use this path.
    if not decisions or (not holdout and not (
            deferred and dev==[] and all(d.get("target_provenance")=="original_full_distribution" for d in decisions))):
        raise ValueError("DECISION_EXPLICIT_TRAIN_OR_DEV_LABELS_UNAVAILABLE")
    return holdout


def build_params(base,raw,normalized,dev,previous=None,recipe=None):
    decisions,_=project_rows(raw,normalized)
    holdout=check_decision_dev(decisions,dev,deferred=(dev==[]))
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    # Reuse the existing non-truncating encoder and bounded packer. The
    # completed predecessor remains bound to its original immutable job.
    longest=2048
    for _,ids in iter_prepared_batches(tok,[item["row"] for item in decisions+holdout],
            max_length=8192,max_batch_tokens=8192):
        longest=max(longest,max(map(len,ids)))
    limit=((longest+255)//256)*256
    result={**FIXED,"projection_digest":digest(decisions),"dev_projection_digest":digest(holdout),
            "max_length":limit,"max_batch_tokens":limit}
    if recipe is None:
        recipe={"batch_policy":"token-budget","save_state_every":100}
    if not isinstance(recipe,dict) or set(recipe)-{"batch_policy","save_state_every"}:
        raise ValueError("DECISION_RECIPE_INVALID")
    result.update(recipe)
    if previous is not None:result["previous_decision"]=previous
    validate_params(result)
    return result

def partition(tokenizer,items,params):
    # DEV retains its original unmodified rows; the common packing policy
    # determines boundaries. Inference still removes all gold fields.
    rows=[item["row"] for item in items];offset=0;batches=[]
    for normalized,_ in iter_prepared_batches(tokenizer,rows,
            max_length=params["max_length"],max_batch_tokens=params["max_batch_tokens"]):
        end=offset+len(normalized);batches.append(rows[offset:end]);offset=end
    return batches

def dev_score(body,head,tok,dev,params,fence):
    if not dev:
        raise ValueError("DECISION_DEV_EMPTY")
    correct=0;nll=0.;offset=0
    # Reuse the existing padded-token budget; never pass DEV targets to inference.
    for batch,ids in iter_prepared_batches(tok,[item["row"] for item in dev],
            max_length=params["max_length"],max_batch_tokens=params["max_batch_tokens"]):
        rows=[{k:r[k] for k in ("kind","state","question","options")} for r in batch]
        fence()
        predictions=predict_prepared_cpu(body,head,tok,rows,ids)
        fence()
        if not isinstance(predictions,list) or len(predictions)!=len(rows):
            raise ValueError("DECISION_DEV_PREDICTION_COUNT_INVALID")
        for row,p,item in zip(rows,predictions,dev[offset:offset+len(rows)]):
            g=item["gold_index"]
            if (not isinstance(p,list) or len(p)!=len(row["options"])
                    or not all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in p)
                    or not math.isclose(sum(p),1.,abs_tol=1e-5)):
                raise ValueError("DECISION_DEV_PROBABILITY_INVALID")
            correct+=int(p[g]>max(v for i,v in enumerate(p) if i!=g))
            nll-=math.log(max(p[g],1e-12))
        offset+=len(rows)
    if offset!=len(dev):
        raise ValueError("DECISION_DEV_PREDICTION_COUNT_INVALID")
    return {"cases":len(dev),"gold_accuracy":correct/len(dev),"gold_nll":nll/len(dev)}

def projection_cache_budget(writer):
    """Retain only the locally benchmarked 256 MiB exact FP32 cache.

    Keep the existing step-boundary margin plus 2 GiB for future allocations.
    No dataset/optimizer/weight identity or CPU allocation change.
    """
    writer.assert_current(writer.record["writer_id"],writer.record["epoch"])
    current=resource_snapshot()
    own=current.get("owner_current");maximum=current.get("owner_max")
    if type(own) is not int or type(maximum) is not int or current["swap"]!=0:
        return 0
    margin=DECISION_MEMORY_MARGIN+2*GIB
    free=min(current["high"]-current["current"],maximum-own,
             current["host_available"]-4*GIB)-margin
    return 256*1024**2 if free>=256*1024**2 else 0


def pause_checkpoint_lineage(folder, checkpoint, packet_digest, record, reference):
    """Accept an earlier immutable step only through the same-job pause chain."""
    from .training_control import read_intent, dispatch_path, validate_dispatch_intent
    if not isinstance(reference,dict) or type(reference.get("epoch")) is not int:
        return False
    origin=reference["epoch"];epoch=record["epoch"]
    if origin==epoch:return reference.get("writer_id")==record["writer_id"]
    if origin<1 or origin>=epoch or folder is None:return False
    if read_intent(checkpoint/"latest.json")!=reference:return False
    for g in range(origin,epoch):
        old=read_intent(checkpoint/("resource-pause-%d.json"%g))
        if (not isinstance(old,dict) or old.get("schema") not in
                ("gace.decision-resource-pause/v1","gace.decision-resource-pause/v2","gace.decision-resource-pause/v3")
                or old.get("generation")!=g or old.get("run_id")!=record["run_id"]
                or old.get("binding_sha256")!=record["binding_sha256"]
                or old.get("packet_digest")!=packet_digest or old.get("checkpoint")!=reference
                or (g==origin and old.get("writer_id")!=reference.get("writer_id"))):
            return False
        dispatch=read_intent(dispatch_path(folder,g))
        if not dispatch or dispatch.get("state")!="ACKNOWLEDGED":return False
        validate_dispatch_intent(dispatch,g)
        if (dispatch.get("action")!="recovery" or dispatch.get("model")!="qwen35"
                or dispatch.get("run_id")!=record["run_id"]
                or dispatch.get("binding_sha256")!=record["binding_sha256"]
                or dispatch.get("packet_digest")!=packet_digest):
            return False
        approval=read_intent(folder/"training-owner"/"approvals"/(dispatch["request_id"]+".json"))
        if approval!={k:v for k,v in dispatch.items() if k not in ("schema","state","worker_receipt")}:
            return False
    return True


def decision_microbatch_tokens(writer, maximum):
    """Adapt physical batch size to live headroom, never alter logical rows."""
    writer.assert_current(writer.record["writer_id"],writer.record["epoch"])
    current=resource_snapshot()
    free=min(current["high"]-current["current"],
             current["owner_max"]-current["owner_current"],
             current["host_available"]-4*GIB)
    # Keep the established maximum; reduce padding/workspace pressure as
    # available capacity approaches the existing step-boundary margin.
    # A single full original sequence always remains indivisible.
    if free<=DECISION_MEMORY_MARGIN:return 1
    if free<=2*DECISION_MEMORY_MARGIN:return max(1,maximum//4)
    if free<=3*DECISION_MEMORY_MARGIN:return max(1,maximum//2)
    return maximum


def qwen_inference_demand(status):
    """Read only the existing Gate queue; never invent a waiter or lease."""
    q=status.get("queued_by_model") if isinstance(status,dict) else None
    a=status.get("active") if isinstance(status,dict) else None
    require(isinstance(q,dict) and isinstance(a,dict) and set(q)==set(a)=={"qwen35","coder"}
            and all(type(n) is int and 0<=n<=64 for n in (*q.values(),*a.values()))
            and sum(q.values())==status.get("queued"),"TRAINING_INFERENCE_QUEUE_UNVERIFIED",503)
    return q["qwen35"],a["qwen35"]


def decision_step_boundary(writer, checkpoint, packet_digest, reference, step, total, *, gate_status=None, checkpoint_now=None):
    """Yield only on actual memory pressure or verified same-model inference
    demand at a committed step boundary. Coder inference is independent.

    The existing hard writer/cgroup fence remains authoritative.
    No checkpointless auto-retry.
    """
    from .training_control import reserve_intent, read_intent
    writer.assert_current(writer.record["writer_id"],writer.record["epoch"])
    current=resource_snapshot()
    margin=DECISION_MEMORY_MARGIN
    own=current.get("owner_current")
    own_limit=current.get("owner_max")
    scope="owner" if type(own) is int and type(own_limit) is int and own+margin>own_limit else "parent"
    used,high=(own,own_limit) if scope=="owner" else (current["current"],current["high"])
    pressure=used+margin>high
    queued=0
    if not pressure and gate_status is not None and 0<step<total:
        queued,_=qwen_inference_demand(gate_status())
    if not pressure and not queued:
        return
    record=writer.record
    if step > 0 and (not isinstance(reference,dict) or reference.get("step")!=step) and checkpoint_now is not None:
        reference=checkpoint_now()
    if (not isinstance(reference,dict) or reference.get("step")!=step or step<=0
            or not pause_checkpoint_lineage(getattr(writer,"folder",None),checkpoint,packet_digest,record,reference)):
        raise AdmissionError(429,"TRAINING_DECISION_HEADROOM_UNQUALIFIED")
    marker={"schema":"gace.decision-resource-pause/v1","run_id":record["run_id"],
            "binding_sha256":record["binding_sha256"],"packet_digest":packet_digest,
            "generation":record["epoch"],"writer_id":record["writer_id"],
            "checkpoint":reference,"total_steps":total,"current_bytes":used,
            "high_bytes":high,"margin_bytes":margin}
    if not pressure:
        marker={k:v for k,v in marker.items() if k not in ("current_bytes","high_bytes","margin_bytes")}
        marker.update(schema="gace.decision-resource-pause/v3",scope="inference",queued=queued)
        scope="inference"
    elif scope=="owner":
        marker.update(schema="gace.decision-resource-pause/v2",scope="owner")
    path=checkpoint/("resource-pause-%d.json"%record["epoch"])
    reserve_intent(path,marker)
    require(read_intent(path)==marker,"TRAINING_DECISION_PAUSE_RECEIPT_CHANGED",503)
    writer.assert_current(record["writer_id"],record["epoch"])
    print(json.dumps({"status":"DECISION_RESOURCE_PAUSED","run_id":record["run_id"],
                      "step":step,"total":total,"generation":record["epoch"],
                      "current_bytes":used,"high_bytes":high,"scope":scope,"margin_bytes":margin}),flush=True)
    raise AdmissionError(409,"TRAINING_DECISION_RESOURCE_PAUSE")


def recovery_inference_demand(folder):
    from .training_writer import live_status
    from .model_gate import load_policy,DEFAULT_POLICY
    port=load_policy(DEFAULT_POLICY)["models"]["qwen35"]["gate_port"]
    d=live_status(port,os.environ.get("AI_CORE_API_KEY",""))
    lock=os.stat(Path(folder)/"model-resource-v1.lock",follow_symlinks=False)
    require(d.get("schema")==1 and d.get("source_sha256")==file_digest(Path(__file__).with_name("model_gate.py"))
            and (d.get("lock_device"),d.get("lock_inode"))==(lock.st_dev,lock.st_ino),
            "TRAINING_GATE_IDENTITY_MISMATCH",503)
    return qwen_inference_demand(d)


def prepare_resource_recovery(folder, before, readers, *, clock):
    """Same-job continuation for a Qwen objective from a committed pause, not manual stop."""
    from .training_control import (read_intent,reserve_intent,dispatch_path,
        validate_dispatch_intent,stop_requested,writer_status)
    from .training_owner import private_directory
    from .training_job import read_job as read_local_job
    from .qwen_distillation import OptimizerCheckpoint
    from .training_writer import read_record
    record=read_record(folder/"training-writer-v1.json")
    if (before["state"]!="STOPPED" or before["kernel_lock"]!="SHARED_AVAILABLE" or before["dispatch"] is not None
            or record is None or record["state"]!="STOPPED" or record["model"]!="qwen35"
            or not (record["run_id"].startswith("decision-") or native_generation_run(record["run_id"]))
            or stop_requested(folder,record)):
        return {"state":"WAIT"}
    epoch=record["epoch"]
    output,_=run_paths(record["run_id"],model_key="qwen35")
    checkpoint=output.with_name(output.name+".optimizer")
    if not checkpoint.is_dir() or checkpoint.is_symlink():
        return {"state":"WAIT"}
    private_directory(checkpoint,os.geteuid())
    marker=read_intent(checkpoint/("resource-pause-%d.json"%epoch))
    if marker is None:return {"state":"WAIT"}
    owner_scope=marker.get("schema")=="gace.decision-resource-pause/v2"
    inference_scope=marker.get("schema")=="gace.decision-resource-pause/v3"
    identity={"schema":"gace.decision-resource-pause/v3" if inference_scope else "gace.decision-resource-pause/v2" if owner_scope else "gace.decision-resource-pause/v1",
              **({"scope":"inference"} if inference_scope else {"scope":"owner"} if owner_scope else {}),"run_id":record["run_id"],
              "binding_sha256":record["binding_sha256"],"generation":epoch,"writer_id":record["writer_id"]}
    require(all(marker.get(k)==v for k,v in identity.items()) and _sha(marker.get("packet_digest"))
            and type(marker.get("total_steps")) is int and marker["total_steps"]>0,
            "TRAINING_DECISION_PAUSE_RECEIPT_INVALID",503)
    fields=set(identity)|{"packet_digest","checkpoint","total_steps"}
    if inference_scope:
        require(set(marker)==fields|{"queued"} and type(marker["queued"]) is int and 0<marker["queued"]<=64,
                "TRAINING_DECISION_PAUSE_RECEIPT_INVALID",503)
    else:
        require(set(marker)==fields|{"current_bytes","high_bytes","margin_bytes"}
            and all(type(marker.get(k)) is int for k in ("current_bytes","high_bytes","margin_bytes"))
            and (0<marker["high_bytes"]<34*GIB if owner_scope else marker["high_bytes"]==34*GIB)
            and marker["current_bytes"]>0
            and (owner_scope or marker["current_bytes"]<=marker["high_bytes"])
            and 0<marker["margin_bytes"]<marker["high_bytes"]
            and marker["current_bytes"]+marker["margin_bytes"]>marker["high_bytes"],
            "TRAINING_DECISION_PAUSE_RECEIPT_INVALID",503)
    require(not output.exists() and not output.is_symlink(),"TRAINING_DECISION_PAUSE_OUTPUT_PRESENT",409)
    ref=marker["checkpoint"]
    require(isinstance(ref,dict) and ref.get("schema")==OptimizerCheckpoint.SCHEMA
            and pause_checkpoint_lineage(folder,checkpoint,marker["packet_digest"],record,ref)
            and type(ref.get("step")) is int and 0<ref["step"]<=marker["total_steps"]
            and _sha(ref.get("binding")) and _sha(ref.get("state_sha256"))
            and ref.get("directory")==f"step-{ref['step']:08d}-{ref['state_sha256']}"
            and read_intent(checkpoint/"latest.json")==ref,
            "TRAINING_DECISION_PAUSE_CHECKPOINT_INVALID",503)
    state_dir=checkpoint/ref["directory"]
    OptimizerCheckpoint._private(state_dir,directory=True)
    state_file=state_dir/"state.pt"
    OptimizerCheckpoint._private(state_file)
    require(file_digest(state_file)==ref["state_sha256"],"TRAINING_DECISION_PAUSE_CHECKPOINT_INVALID",503)
    prior=read_intent(dispatch_path(folder,epoch-1))
    if prior is None or prior.get("state")!="ACKNOWLEDGED":return {"state":"WAIT"}
    validate_dispatch_intent(prior,epoch-1)
    packet=marker["packet_digest"]
    require(prior["run_id"]==record["run_id"] and prior["model"]=="qwen35"
            and prior["packet_digest"]==packet and prior["binding_sha256"]==record["binding_sha256"],
            "TRAINING_DECISION_PAUSE_DISPATCH_MISMATCH",503)
    approvals=folder/"training-owner"/"approvals"
    private_directory(approvals,os.geteuid())
    original=read_intent(approvals/(prior["request_id"]+".json"))
    require(original=={k:v for k,v in prior.items() if k not in ("schema","state","worker_receipt")},
            "TRAINING_DECISION_PAUSE_APPROVAL_MISMATCH",503)
    job=read_local_job(folder,packet)
    require(readers["read_job"](packet)==job and job["binding_sha256"]==record["binding_sha256"],
            "TRAINING_FORMAL_PACKET_OR_RIGHTS_CHANGED",403)
    params=job["params"]
    native=native_generation_run(record["run_id"])
    if native:
        from .training_job import validate_sft_params,require_teacher_derived_rows
        from .qwen_distillation import read_verified_batch
        from .run_teacher_sft_v1 import check_input_binding
        require(job["dataset_version"]==record["run_id"] and "memory_reservation_bytes" not in job
                and "objective" not in params,"TRAINING_FORMAL_PACKET_OR_RIGHTS_CHANGED",403)
        validate_sft_params(folder,"qwen35",params,direct=True,
            education=job["dataset_version"].startswith("native-education-"))
        batch=readers["read_authorized_verified_batch"](job)
        require(isinstance(batch,dict) and all(batch.get(k)==job[k] for k in
                ("dataset_version","dataset_digest","rights_receipt_sha256")),
                "TRAINING_FORMAL_PACKET_OR_RIGHTS_CHANGED",403)
        rows=batch.get("rows")
        require_teacher_derived_rows(rows,batch.get("retained_replay_asset_ids"))
        normalized=read_verified_batch(lambda _:rows,job["dataset_version"],MODEL)
        dev=readers["read_dev_holdout"](job["dataset_version"],job["dev_holdout_digest"])
        require(isinstance(dev,list) and bool(dev),"TRAINING_DEV_HOLDOUT_NOT_ADMITTED",403)
        check_input_binding(normalized,dev,job["dataset_digest"],job["dev_holdout_digest"])
        require(readers["read_job"](packet)==job,"TRAINING_FORMAL_PACKET_OR_RIGHTS_CHANGED",403)
    else:
        validate_params(params)
        bound=read_bound_decisions(read_job=readers["read_job"],
            read_authorized_verified_batch=readers["read_authorized_verified_batch"],packet_digest=packet)
        dev=readers["read_dev_holdout"](job["dataset_version"],job["dev_holdout_digest"])
        holdout=check_decision_dev(bound["decisions"],dev,deferred=job["dev_holdout_digest"]==digest([]))
        require(bound["projection_digest"]==params["projection_digest"]
                and digest(dev)==job["dev_holdout_digest"] and digest(holdout)==params["dev_projection_digest"],
                "TRAINING_FORMAL_PACKET_OR_RIGHTS_CHANGED",403)
    current=resource_snapshot()
    if owner_scope:
        # Old immutable receipts used the packet's estimated reservation.
        # Accept that historical identity without using it as a live limit.
        require(marker["high_bytes"] in (job.get("memory_reservation_bytes"),current.get("owner_max")),
                "TRAINING_DECISION_PAUSE_OWNER_LIMIT_CHANGED",503)
    if not decision_live_memory_ready(current,decision_model_load_bytes(BASE,params["dtype"]) if native else 0):return {"state":"WAIT"}
    if inference_scope and any(recovery_inference_demand(folder)):return {"state":"WAIT"}
    if writer_status(folder)!=before or stop_requested(folder,record):return {"state":"WAIT"}
    expires=(int(clock())//3600+1)*3600
    request_id=("auto-native-recovery-" if native else "auto-decision-recovery-")+digest([epoch,packet,ref,expires])[:32]
    from .training_job import decision_retry_request
    request_id=decision_retry_request(folder,request_id,record["run_id"],epoch)
    if request_id is None:return {"state":"WAIT"}
    approval={"request_id":request_id,"run_id":record["run_id"],"expected_generation":epoch,
              "packet_digest":packet,"action":"recovery","model":"qwen35",
              "binding_sha256":record["binding_sha256"],"expires_at":expires}
    approval["approval_digest"]=digest(approval)
    path=approvals/(request_id+".json")
    if read_intent(path) is None:reserve_intent(path,approval)
    require(read_intent(path)==approval,"TRAINING_DECISION_PAUSE_APPROVAL_MISMATCH",503)
    if writer_status(folder)!=before or stop_requested(folder,record):return {"state":"WAIT"}
    return {"state":"DECISION_RECOVERY_READY","model":"qwen35","request":{k:approval[k] for k in
            ("request_id","run_id","expected_generation","packet_digest","approval_digest")}}


def execute(folder,generation,*,dispatch,job,read_job,read_authorized_verified_batch,read_dev_holdout):
    params=job["params"];validate_params(params)
    run_id=dispatch["run_id"];version=job["dataset_version"]
    if dispatch["model"]!="qwen35" or not run_id.startswith("decision-") or run_id==version:
        raise ValueError("DECISION_JOB_SCOPE_INVALID")
    def source():
        if read_job(job["packet_digest"])!=job:
            raise ValueError("DECISION_SOURCE_RIGHTS_CHANGED")
        selected=read_bound_decisions(read_job=read_job,
            read_authorized_verified_batch=read_authorized_verified_batch,packet_digest=job["packet_digest"])
        raw_dev=read_dev_holdout(version,job["dev_holdout_digest"])
        if digest(raw_dev)!=job["dev_holdout_digest"]:
            raise ValueError("DECISION_DEV_BINDING_INVALID")
        dev=check_decision_dev(selected["decisions"],raw_dev,deferred=job["dev_holdout_digest"]==digest([]))
        if (selected["projection_digest"]!=params["projection_digest"]
                or digest(dev)!=params["dev_projection_digest"]):
            raise ValueError("DECISION_PROJECTION_CHANGED")
        return selected["decisions"],dev
    selected,dev=source()
    predecessor=params.get("previous_decision")
    if predecessor is not None:
        if predecessor["run_id"]==run_id or previous_reference(folder,predecessor["run_id"],predecessor["manifest_sha256"])!=predecessor:
            raise ValueError("DECISION_PREDECESSOR_INVALID")
    raw=BASE.with_name(BASE.name+".manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=job["checkpoint_manifest_sha256"]:
        raise ValueError("DECISION_BASE_MANIFEST_CHANGED")
    manifest=json.loads(raw)
    output,_=run_paths(run_id,model_key="qwen35")
    binding=digest({"model":MODEL.split("/",1)[1],"dataset_version":version,
        "dataset_digest":job["dataset_digest"],"holdout_digest":job["dev_holdout_digest"],
        "revision":manifest["revision"],"checkpoint_sha256":manifest["sha256"],
        "params":params,"output":str(output),"run_id":run_id})
    if binding!=job["binding_sha256"]:
        raise ValueError("DECISION_JOB_BINDING_INVALID")
    recover=dispatch["action"]=="recovery"
    def verify():
        return verify_dispatch(folder,request_id=dispatch["request_id"],
            packet_digest=job["packet_digest"],run_id=run_id,model="qwen35",
            binding_sha256=binding,previous_generation=generation,recover=recover)
    verify()
    key=os.environ.get("AI_CORE_API_KEY","")
    if len(key)<16:raise ValueError("DECISION_GATE_CREDENTIAL_REQUIRED")
    if output.exists() or output.is_symlink():
        raise ValueError("DECISION_EXISTING_CANDIDATE_RECONCILIATION_REQUIRED")
    checkpoint=output.with_name(output.name+".optimizer")
    if checkpoint.is_symlink() or (checkpoint.exists() and not recover):
        raise ValueError("DECISION_CHECKPOINT_RECOVERY_REQUIRED")
    with acquire_training_writer(gate_state_dir=folder,model="qwen35",api_key=key,
          run_id=run_id,binding_sha256=binding,reservation_bytes=None,
          recover=recover,expected_previous_generation=generation,
          load_bytes=decision_model_load_bytes(BASE,params["dtype"])) as writer:
        verify()
        def fence():
            return writer.assert_current(writer.record["writer_id"],writer.record["epoch"])
        import torch
        torch.manual_seed(params["seed"])
        previous_candidate=None
        previous_checkpoint=None
        if predecessor is not None:
            prior_root,_=run_paths(predecessor["run_id"],model_key="qwen35")
            prior_manifest,prior_target=read_candidate(prior_root,expected_manifest_sha256=predecessor["manifest_sha256"],
                   revision=manifest["revision"],base_manifest_sha256=job["checkpoint_manifest_sha256"])
            previous_candidate=(prior_root,prior_manifest,prior_target)
            previous_checkpoint=(prior_root.with_name(prior_root.name+".optimizer"),prior_manifest)
        tok,body,head=load_cpu_candidate(BASE,revision=manifest["revision"],checkpoint_sha256=manifest["sha256"],
            assert_current=fence,cpu_threads=min(3,params["cpu_threads"]),dtype=params["dtype"],lora_rank=params["lora_rank"],
            projection_cache_budget=lambda:projection_cache_budget(writer),
            **({"previous_candidate":previous_candidate} if previous_candidate is not None else {}))
        before=dev_score(body,head,tok,dev,params,fence) if dev else None
        if source()!=(selected,dev):
            raise ValueError("DECISION_PROJECTION_CHANGED")
        result=train_cpu_batches(body,head,tok,[item["row"] for item in selected],writer=writer,
            partition_input=True,
            microbatch_tokens=lambda:decision_microbatch_tokens(writer,min(1024,params["max_batch_tokens"])),
            checkpoint_root=checkpoint,resume=recover,max_length=params["max_length"],
            max_batch_tokens=params["max_batch_tokens"],lora_lr=params["lora_lr"],head_lr=params["head_lr"],
            save_state_every=params.get("save_state_every",1),
            batch_policy=params.get("batch_policy","legacy-16"),
            step_boundary=lambda ref,step,total,**kw:decision_step_boundary(writer,checkpoint,job["packet_digest"],ref,step,total,gate_status=writer.check_gate,**kw),
            **({"previous_checkpoint":previous_checkpoint} if previous_checkpoint is not None else {}))
        after=dev_score(body,head,tok,dev,params,fence) if dev else None
        fence()
        published=publish_candidate(body,head,writer=writer,train_result=result,output_dir=output,
            revision=manifest["revision"],base_manifest_sha256=job["checkpoint_manifest_sha256"],
            projection_digest=params["projection_digest"],dispatch_packet_digest=job["packet_digest"],
            dev_report={"before":before,"after":after,
                        "scope":"INDEPENDENT_DEV_NOT_ADOPTION" if dev else "DEV_DEFERRED_NOT_EVALUATED_NOT_ADOPTION"})
        print(json.dumps({"status":"DECISION_CANDIDATE_SAVED","steps":published["steps"],
            "manifest_sha256":published["manifest_sha256"],"dev":published["dev_report"]}),flush=True)
    return 0

def reconcile_completed(root,run_id,*,read_job,folder,expected_owner=None):
    root=Path(root);path=root/"decision-result.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("DECISION_RESULT_UNAVAILABLE")
    m=json.loads(path.read_bytes())
    job=read_job(m["dispatch_packet_digest"]);validate_params(job["params"])
    record=read_record(Path(folder)/"training-writer-v1.json")
    if record is None or (record["run_id"]==run_id and record["state"]!="RELEASED"):
        raise ValueError("DECISION_WRITER_NOT_RELEASED")
    owner={"generation":m["generation"],"binding_sha256":m["owner_binding_sha256"],"model":"qwen35"}
    if (record.get("completed_runs",{}).get(run_id)!=owner
            or (expected_owner is not None and expected_owner!=owner)
            or m["owner_run_id"]!=run_id or job["binding_sha256"]!=owner["binding_sha256"]
            or m["projection_digest"]!=job["params"]["projection_digest"]):
        raise ValueError("DECISION_COMPLETION_BINDING_INVALID")
    read_candidate(root,expected_manifest_sha256=file_digest(path),revision=m["revision"],
                   base_manifest_sha256=job["checkpoint_manifest_sha256"])
    return {"state":"DECISION_CANDIDATE","run_id":run_id,"manifest_sha256":file_digest(path)}
