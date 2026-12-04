"""Decision objective of the existing formal owner; not a second worker."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
from .qwen_distillation import MODEL, digest, file_digest, HASH
from .decision_data import explicit_decision, project_rows, read_bound_decisions
from .decision_distillation import load_cpu_candidate, prepare_batch, predict_cpu, train_cpu_batches
from .decision_artifacts import publish_candidate, read_candidate
from .training_control import verify_dispatch
from .training_writer import acquire_training_writer, read_record
from .run_teacher_sft_v1 import BASE, run_paths

FIXED={"objective":"decision-v1","dtype":"bfloat16","cpu_threads":6,"seed":42,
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
    if (not isinstance(params,dict) or set(params) not in (fields,fields|{"previous_decision"}) or any(params.get(k)!=v for k,v in FIXED.items() if k!="dtype")
            or params.get("dtype") not in ("bfloat16","float32")
            or not _sha(params["projection_digest"]) or not _sha(params["dev_projection_digest"])
            or type(params["max_length"]) is not int or not 2048<=params["max_length"]<=8192
            or params["max_length"]!=params["max_batch_tokens"]):
        raise ValueError("DECISION_JOB_PARAMS_INVALID")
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


def build_params(base,raw,normalized,dev,previous=None):
    decisions,_=project_rows(raw,normalized)
    holdout=dev_projection(dev)
    if not decisions or not holdout:
        raise ValueError("DECISION_EXPLICIT_TRAIN_OR_DEV_LABELS_UNAVAILABLE")
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    longest=max(2048,*decision_token_lengths(tok,decisions+holdout,8192))
    limit=((longest+255)//256)*256
    result={**FIXED,"projection_digest":digest(decisions),"dev_projection_digest":digest(holdout),
            "max_length":limit,"max_batch_tokens":limit}
    if previous is not None:result["previous_decision"]=previous
    validate_params(result)
    return result

def decision_token_lengths(tokenizer,items,max_length):
    # Reuse the native batch tokenizer from prepare_batch; the aggregate
    # here is token sizing only, never an optimizer or inference batch.
    for start in range(0,len(items),128):
        rows=[item["row"] for item in items[start:start+128]]
        _,ids=prepare_batch(tokenizer,rows,max_length=max_length,
                            max_batch_tokens=max_length*len(rows),training=True)
        if len(ids)!=len(rows):
            raise ValueError("DECISION_BATCH_INVALID")
        yield from map(len,ids)


def partition(tokenizer,items,params):
    batches=[];current=[];longest=0
    for item,size in zip(items,decision_token_lengths(tokenizer,items,params["max_length"])):
        row=item["row"]
        if size>params["max_batch_tokens"]:
            raise ValueError("DECISION_BATCH_RESOURCE_LIMIT")
        if current and (len(current)==16 or (len(current)+1)*max(longest,size)>params["max_batch_tokens"]):
            batches.append(current);current=[];longest=0
        current.append(row);longest=max(longest,size)
    if current:batches.append(current)
    return batches

def dev_score(body,head,tok,dev,params,fence):
    if not dev:
        raise ValueError("DECISION_DEV_EMPTY")
    correct=0;nll=0.;offset=0
    # Reuse the existing padded-token budget; never pass DEV targets to inference.
    for batch in partition(tok,dev,params):
        rows=[{k:r[k] for k in ("kind","state","question","options")} for r in batch]
        fence()
        predictions=predict_cpu(body,head,tok,rows,max_length=params["max_length"],
                                max_batch_tokens=params["max_batch_tokens"])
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
        dev=dev_projection(raw_dev)
        if (not selected["decisions"] or not dev or selected["projection_digest"]!=params["projection_digest"]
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
          run_id=run_id,binding_sha256=binding,reservation_bytes=job["memory_reservation_bytes"],
          recover=recover,expected_previous_generation=generation) as writer:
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
            assert_current=fence,cpu_threads=params["cpu_threads"],dtype=params["dtype"],lora_rank=params["lora_rank"],
            **({"previous_candidate":previous_candidate} if previous_candidate is not None else {}))
        before=dev_score(body,head,tok,dev,params,fence)
        if source()!=(selected,dev):
            raise ValueError("DECISION_PROJECTION_CHANGED")
        result=train_cpu_batches(body,head,tok,partition(tok,selected,params),writer=writer,
            checkpoint_root=checkpoint,resume=recover,max_length=params["max_length"],
            max_batch_tokens=params["max_batch_tokens"],lora_lr=params["lora_lr"],head_lr=params["head_lr"],
            **({"previous_checkpoint":previous_checkpoint} if previous_checkpoint is not None else {}))
        after=dev_score(body,head,tok,dev,params,fence)
        fence()
        published=publish_candidate(body,head,writer=writer,train_result=result,output_dir=output,
            revision=manifest["revision"],base_manifest_sha256=job["checkpoint_manifest_sha256"],
            projection_digest=params["projection_digest"],dispatch_packet_digest=job["packet_digest"],
            dev_report={"before":before,"after":after,"scope":"INDEPENDENT_DEV_NOT_ADOPTION"})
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
    if record is None or record["state"]!="RELEASED":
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
