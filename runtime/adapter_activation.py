"""Private AI Core owner-side adapter cutover session.
Uses the existing Gate lock and actual Host Compose loader. No new service,
public mutation endpoint, automatic grant, or qualification-weight promotion.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from .adapter_receipts import CandidateBinding,StageReceipt,check,digest,file_hash,immutable_receipt,read_published_trained,sha
from .adapter_evaluation import read_evaluation_receipt,read_runtime_conversion,runtime_artifact_paths
from .model_gate import ExistingContainerDriver,DEFAULT_POLICY,load_policy,model_specs_from_compose,model_resource_lock,read_adapter_route,parent_cgroup_folder
from .run_teacher_sft_v1 import run_paths
from .qwen_distillation import MODEL,CODER_MODEL
from .training_control import read_intent,reserve_intent,pending_training_dispatch
from .training_owner import private_directory
from .training_writer import TrainingWriter,read_record,write_record

ROOT=Path("/home/admin1/projects/ai-core")
STATE=Path("/run/ai-core")
KEYS={MODEL:"qwen35",CODER_MODEL:"coder"}
APPROVAL_FIELDS={"schema","request_id","action","binding","holdout_receipt_digest",
                 "plan_digest","conversion_digest","base_gguf_sha256","previous_route_digest","expires_at"}

def approval(folder,request_id,approval_digest,*,action="promote"):
    check(isinstance(request_id,str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}",request_id))
          and sha(approval_digest),"ADAPTER_OWNER_APPROVAL_INVALID")
    directory=Path(folder)/"training-owner"/"approvals"
    private_directory(directory,os.geteuid())
    value=read_intent(directory/("adapter-"+request_id+".json"))
    fields=APPROVAL_FIELDS|({"recover_request_id"} if action=="rollback" else set())
    check(isinstance(value,dict) and set(value)==fields and
          value["schema"]=="gace.ai-core.adapter-promotion-approval/v1" and
          value["request_id"]==request_id and value["action"]==action and
          digest(value)==approval_digest and type(value["expires_at"]) is int and value["expires_at"]>int(time.time())
          and all(sha(value[k]) for k in ("holdout_receipt_digest","plan_digest","conversion_digest",
                                         "base_gguf_sha256","previous_route_digest")),
          "ADAPTER_OWNER_APPROVAL_REQUIRED")
    b=CandidateBinding(**value["binding"])
    check(b.model in KEYS,"ADAPTER_MODEL_NOT_ADMITTED")
    if action=="rollback":
        check(isinstance(value["recover_request_id"],str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}",value["recover_request_id"])) and value["recover_request_id"]!=request_id,"ADAPTER_RECOVERY_REQUEST_INVALID")
    return value,b

def check_resource(initial=None):
    root=parent_cgroup_folder()
    current=int((root/"memory.current").read_text())
    high=int((root/"memory.high").read_text())
    maximum=int((root/"memory.max").read_text())
    quota,period=map(int,(root/"cpu.max").read_text().split())
    swap=int((root/"memory.swap.current").read_text())
    events=dict((k,int(v)) for k,v in (l.split() for l in (root/"memory.events").read_text().splitlines()))
    check(high==34*1024**3 and maximum==36*1024**3 and quota==6*period and current<=high and swap==0,
          "ADAPTER_RESOURCE_LIMIT")
    value=(events["oom"],events["oom_kill"])
    check(initial is None or initial==value,"ADAPTER_RESOURCE_OOM")
    return value

def backend_snapshot(driver,spec,base_command,route,expected_base_sha,*,smoke=True):
    deadline=time.monotonic()+90
    while not driver.healthy(spec):
        check(time.monotonic()<deadline,"ADAPTER_BACKEND_READY_TIMEOUT")
        time.sleep(.5)
    container=driver._inspect(spec)
    check(container["State"]["Running"] and driver._backend_slots_idle(spec),"ADAPTER_BACKEND_NOT_IDLE")
    cmd=base_command+([] if route is None else ["--lora",route["backend_path"]])
    check(container["Config"]["Cmd"]==cmd,"ADAPTER_BACKEND_COMMAND_MISMATCH")
    state=driver.adapter_state(spec)
    check((state==[] if route is None else len(state)==1 and state[0]["path"]==route["backend_path"]
           and state[0]["scale"]==1.0),"ADAPTER_BACKEND_STATE_MISMATCH")
    def physical_sha(path,expected):
        actual=driver._run("exec",container["Id"],"sha256sum",path).split()
        check(bool(actual) and actual[0]==expected,"ADAPTER_BACKEND_BYTES_MISMATCH")
    physical_sha(spec["model_id"],expected_base_sha)
    if route is not None:
        mounts=[m for m in container["Mounts"] if m["Destination"]==route["backend_path"]]
        check(len(mounts)==1 and mounts[0]["Source"]==route["source_path"] and mounts[0]["RW"] is False,
              "ADAPTER_BACKEND_MOUNT_MISMATCH")
        physical_sha(route["backend_path"],route["gguf_sha256"])
    value={"container_id":container["Id"],"image_id":container["Image"],
           "started_at":container["State"]["StartedAt"],"base_gguf_sha256":expected_base_sha,
           "adapter_sha256":None if route is None else route["gguf_sha256"],"adapter_state":state}
    value["runtime_id"]=digest(value)
    if smoke:value["smoke_sha256"]=driver.adapter_smoke(spec)
    return value

def emit(value):
    print(json.dumps(value,sort_keys=True,separators=(",",":")),flush=True)

def receive():
    line=sys.stdin.readline(1025)
    if not line or len(line)>1024:raise EOFError("ADAPTER_HOST_SESSION_LOST")
    value=json.loads(line)
    check(isinstance(value,dict) and value.get("phase") in ("prepared","trial","rollback","final","abort"),
          "ADAPTER_HOST_PHASE_INVALID")
    if value["phase"]=="prepared":
        check(set(value)=={"phase","previous_config_sha256","candidate_config_sha256"} and
              sha(value["previous_config_sha256"]) and sha(value["candidate_config_sha256"]),
              "ADAPTER_HOST_CONFIG_DIGEST_INVALID")
    else:check(set(value)=={"phase"},"ADAPTER_HOST_PHASE_INVALID")
    return value

def stage_file(folder,receipt):
    immutable_receipt(Path(folder)/("runtime-stage-"+receipt.receipt_digest+".json"),asdict(receipt))

def restore_route(folder,route_file,previous):
    if previous is None:
        route_file.unlink()
        d=os.open(folder,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(d)
        finally:os.close(d)
    else:write_record(route_file,previous)

def session(request_id,approval_digest):
    import yaml
    folder=STATE
    grant,binding=approval(folder,request_id,approval_digest)
    key=KEYS[binding.model]
    run=run_paths(binding.run_id,model_key=key)[0]
    spec=model_specs_from_compose("/app/compose.runtime.yml",load_policy(DEFAULT_POLICY))[key]
    driver=ExistingContainerDriver("/app/compose.runtime.yml")
    config=yaml.safe_load(Path("/app/compose.runtime.yml").read_text())
    base_command=config["services"][key]["command"]
    api_key=os.environ.get("AI_CORE_API_KEY","")
    route_file=folder/("runtime-adapter-"+key+".json")
    with model_resource_lock(folder,exclusive=True) as fd:
        guard=TrainingWriter(folder,fd,key,api_key,1)
        initial_gate=guard.check_gate(admission=True,allow_idle_residents=True)
        check(key in initial_gate["resident"] and not pending_training_dispatch(folder),"ADAPTER_GATE_NOT_READY")
        journal=read_record(folder/"training-writer-v1.json")
        check(journal is not None and journal["state"]=="RELEASED","ADAPTER_TRAINING_NOT_RELEASED")
        owner=json.loads((run/"trained-receipt.json").read_bytes())["owner_binding"]
        check(journal["run_id"]==binding.run_id and journal["epoch"]==owner["generation"] and
              journal["writer_id"]==owner["writer_id"] and journal["binding_sha256"]==owner["binding_sha256"],
              "ADAPTER_TRAINING_OWNER_CHANGED")
        previous=read_adapter_route(folder,key)
        check(digest(previous)==grant["previous_route_digest"],"ADAPTER_PREVIOUS_ROUTE_CHANGED")
        if previous is not None:
            check(previous["base_gguf_sha256"]==grant["base_gguf_sha256"],"ADAPTER_PREVIOUS_BASE_CHANGED")
        def current(*,target_stopped=False):
            check(approval(folder,request_id,approval_digest)==(grant,binding),"ADAPTER_APPROVAL_CHANGED")
            check(read_record(folder/"training-writer-v1.json")==journal and not pending_training_dispatch(folder),
                  "ADAPTER_TRAINING_OWNER_CHANGED")
            live=guard.check_gate(allow_idle_residents=True)
            expected=[m for m in initial_gate["resident"] if not (target_stopped and m==key)]
            check(live["instance"]==initial_gate["instance"] and live["resident"]==expected,
                  "ADAPTER_GATE_CHANGED")
        def candidate_proof():
            proof=read_runtime_conversion(run,binding,grant["holdout_receipt_digest"],grant["plan_digest"],grant["base_gguf_sha256"])
            check(digest(proof)==grant["conversion_digest"],"ADAPTER_CONVERSION_CHANGED")
            return proof
        proof=candidate_proof()
        artifact,_=runtime_artifact_paths(run,binding)
        candidate={"source_path":str(artifact),"backend_path":"/runtime-adapter-"+binding.binding_digest+".gguf",
                   "gguf_sha256":proof["gguf_sha256"]}
        before=backend_snapshot(driver,spec,base_command,previous,grant["base_gguf_sha256"])
        events=check_resource()
        current()
        reserve_intent(folder/("adapter-effect-"+request_id+".json"),
                       {"schema":"gace.ai-core.adapter-effect/v1","approval_digest":approval_digest,
                        "binding_digest":binding.binding_digest,"model":key})
        marker={"schema":"gace.ai-core.runtime-route/v1","state":"SWITCHING","model":key,
                "request_id":request_id,"approval_digest":approval_digest,"previous":previous,
                "candidate":candidate,"binding_digest":binding.binding_digest,"before":before,
                "conversion_digest":grant["conversion_digest"],"base_gguf_sha256":grant["base_gguf_sha256"]}
        write_record(route_file,marker)
        emit({"phase":"plan","model":key,"old_container_id":before["container_id"],
              "image_id":before["image_id"],"base_command":base_command,"previous":previous,"candidate":candidate})
        rollback_proof=None
        try:
            prepared=receive()
            if prepared["phase"]=="abort":raise InterruptedError("ADAPTER_HOST_ABORT")
            check(prepared["phase"]=="prepared","ADAPTER_HOST_PHASE_OUT_OF_ORDER")
            current();candidate_proof()
            marker={**marker,"previous_config_sha256":prepared["previous_config_sha256"],
                    "candidate_config_sha256":prepared["candidate_config_sha256"]}
            write_record(route_file,marker)
            driver.stop(spec)
            current(target_stopped=True)
            emit({"phase":"prepared","result":"PASS"})
            for phase in ("trial","rollback","final"):
                requested=receive()["phase"]
                if requested=="abort":raise InterruptedError("ADAPTER_HOST_ABORT")
                check(requested==phase,"ADAPTER_HOST_PHASE_OUT_OF_ORDER")
                current(target_stopped=True)
                check_resource(events)
                expected=previous if phase=="rollback" else candidate
                # The existing driver removes only a verified stale UDS
                # inode. Compose creates a stopped target; it never starts
                # a second competing server on the shared socket.
                driver.start(spec)
                if phase!="rollback":candidate_proof()
                snapshot=backend_snapshot(driver,spec,base_command,expected,grant["base_gguf_sha256"],smoke=phase!="final")
                check(snapshot["image_id"]==before["image_id"],"ADAPTER_BACKEND_IMAGE_CHANGED")
                if phase=="rollback":
                    check(snapshot["smoke_sha256"]==before["smoke_sha256"],"ADAPTER_ROLLBACK_SMOKE_MISMATCH")
                    rollback_proof={"schema":"gace.ai-core.runtime-rollback/v1","binding_digest":binding.binding_digest,
                                    "previous":before,"restored":snapshot}
                    immutable_receipt(folder/("runtime-rollback-"+digest(rollback_proof)+".json"),rollback_proof)
                if phase=="final":
                    check(rollback_proof is not None,"ADAPTER_ROLLBACK_NOT_PROVEN")
                    trained=read_published_trained(run,binding,int(time.time()))
                    holdout=read_evaluation_receipt(run,binding,grant["holdout_receipt_digest"],grant["plan_digest"])
                    check(holdout.previous_digest==trained.receipt_digest,"ADAPTER_HOLDOUT_CHAIN_INVALID")
                    evidence={"schema":"gace.ai-core.runtime-activation/v1","binding_digest":binding.binding_digest,
                              "conversion_digest":grant["conversion_digest"],"snapshot":snapshot,"authorization_digest":approval_digest}
                    h=digest(evidence)
                    immutable_receipt(folder/("runtime-activation-"+h+".json"),evidence)
                    now=int(time.time())
                    loaded=StageReceipt("LOADED",binding.binding_digest,holdout.receipt_digest,"model-loader",h,now,"PASS",
                                        snapshot["runtime_id"],binding.artifact_sha256)
                    stage_file(folder,loaded)
                    # Loading evidence contains actual tensor file + backend
                    # identity. ACTIVE requires a separate real inference.
                    smoke=driver.adapter_smoke(spec)
                    live=backend_snapshot(driver,spec,base_command,candidate,grant["base_gguf_sha256"],smoke=False)
                    check(live==snapshot,"ADAPTER_RUNTIME_CHANGED_DURING_INFERENCE")
                    active_evidence={"schema":"gace.ai-core.runtime-active/v1","loaded_receipt_digest":loaded.receipt_digest,
                                     "snapshot":live,"smoke_sha256":smoke}
                    active_hash=digest(active_evidence)
                    immutable_receipt(folder/("runtime-active-"+active_hash+".json"),active_evidence)
                    active=StageReceipt("ACTIVE",binding.binding_digest,loaded.receipt_digest,"runtime-owner",active_hash,int(time.time()),"PASS",
                                        snapshot["runtime_id"],binding.artifact_sha256)
                    stage_file(folder,active)
                    current();candidate_proof()
                    check_resource(events)
                    promoted=StageReceipt("PROMOTED",binding.binding_digest,active.receipt_digest,"promotion-owner",h,int(time.time()),"PASS",
                                        snapshot["runtime_id"],binding.artifact_sha256,approval_digest,digest(rollback_proof))
                    stage_file(folder,promoted)
                    value={"schema":"gace.ai-core.runtime-route/v1","state":"PROMOTED","model":key,**candidate,
                           "binding_digest":binding.binding_digest,"conversion_digest":grant["conversion_digest"],
                           "peft_artifact_sha256":binding.artifact_sha256,"base_gguf_sha256":grant["base_gguf_sha256"],
                           "promotion_receipt_digest":promoted.receipt_digest,"authorization_digest":approval_digest,
                           "rollback_digest":digest(rollback_proof),"runtime_id":snapshot["runtime_id"]}
                    check(read_intent(route_file)==marker,"ADAPTER_SWITCH_MARKER_CHANGED")
                    write_record(route_file,value)
                    check(read_adapter_route(folder,key)==value,"ADAPTER_PROMOTED_READBACK_FAILED")
                if phase!="final":
                    driver.stop(spec)
                    current(target_stopped=True)
                emit({"phase":phase,"result":"PASS","runtime_id":snapshot["runtime_id"]})
        except BaseException as exc:
            if read_intent(route_file)!=marker:
                emit({"phase":"unknown","code":"ADAPTER_COMMIT_OUTCOME_UNKNOWN"})
                raise
            if not isinstance(exc,InterruptedError):
                # The Host may restore only after this existing owner has
                # positively stopped the selected backend. Unknown slots
                # or missing Docker identity leave the durable marker.
                try:
                    if driver.running(spec):driver.stop(spec)
                except BaseException:
                    emit({"phase":"unknown","code":"ADAPTER_BACKEND_STOP_UNKNOWN"})
                    raise
                emit({"phase":"error","code":type(exc).__name__})
                if receive()["phase"]!="abort":raise
            if not driver.running(spec):driver.start(spec)
            restored=backend_snapshot(driver,spec,base_command,previous,grant["base_gguf_sha256"])
            check(restored["image_id"]==before["image_id"] and restored["smoke_sha256"]==before["smoke_sha256"],
                  "ADAPTER_ROLLBACK_NOT_VERIFIED")
            check(read_intent(route_file)==marker,"ADAPTER_SWITCH_MARKER_CHANGED")
            restore_route(folder,route_file,previous)
            emit({"phase":"abort","result":"PASS","runtime_id":restored["runtime_id"]})
            raise

def recover_session(request_id,approval_digest):
    """Only an independently approved rollback may resolve a lost session."""
    import yaml
    from .model_gate import AdmissionError
    folder=STATE
    grant,binding=approval(folder,request_id,approval_digest,action="rollback")
    key=KEYS[binding.model]
    route_file=folder/("runtime-adapter-"+key+".json")
    specs=model_specs_from_compose("/app/compose.runtime.yml",load_policy(DEFAULT_POLICY))
    driver=ExistingContainerDriver("/app/compose.runtime.yml")
    base_command=yaml.safe_load(Path("/app/compose.runtime.yml").read_text())["services"][key]["command"]
    spec=specs[key]
    with model_resource_lock(folder,exclusive=True):
        marker=read_intent(route_file)
        check(isinstance(marker,dict) and marker.get("schema")=="gace.ai-core.runtime-route/v1" and
              marker.get("state")=="SWITCHING" and marker.get("model")==key and
              marker.get("request_id")==grant["recover_request_id"] and
              marker.get("binding_digest")==binding.binding_digest and
              marker.get("conversion_digest")==grant["conversion_digest"] and
              marker.get("base_gguf_sha256")==grant["base_gguf_sha256"] and
              digest(marker.get("previous"))==grant["previous_route_digest"],
              "ADAPTER_RECOVERY_MARKER_MISMATCH")
        previous=marker["previous"];before=marker["before"]
        # The same kernel lock fences all current inference effects. The
        # existing durable journals also exclude orphan leases/handoffs,
        # even when a partially recreated target is physically absent.
        leases=read_intent(folder/"active-leases.json")
        handoff=read_intent(folder/"handoff-state.json")
        check(leases=={"schema":1,"active":{m:0 for m in specs}} and
              handoff=={"schema":1,"handoff":None} and not pending_training_dispatch(folder),
              "ADAPTER_RECOVERY_GATE_NOT_DRAINED")
        writer=read_record(folder/"training-writer-v1.json")
        check(writer is not None and writer["state"]=="RELEASED","ADAPTER_TRAINING_NOT_RELEASED")
        for m,s in specs.items():
            if m!=key and driver.running(s):
                check(driver._backend_slots_idle(s),"ADAPTER_RECOVERY_OTHER_BACKEND_BUSY")
        events=check_resource()
        reserve_intent(folder/("adapter-effect-"+request_id+".json"),
             {"schema":"gace.ai-core.adapter-recovery/v1","approval_digest":approval_digest,
              "binding_digest":binding.binding_digest,"model":key,"original_request_id":marker["request_id"]})
        if "previous_config_sha256" in marker:
            check(sha(marker["previous_config_sha256"]),"ADAPTER_RECOVERY_CONFIG_INVALID")
            # Docker readback distinguishes a known absent target from an
            # unreachable daemon or an unverified active backend.
            existing=driver._run("ps","-a","--filter","name=^/ai-"+key+"$","--format","{{.ID}}")
            if existing:
                check(len(existing.splitlines())==1,"ADAPTER_RECOVERY_TARGET_AMBIGUOUS")
                if driver.running(spec):driver.stop(spec)
            emit({"phase":"recovery","model":key,"original_request_id":marker["request_id"],
                  "previous_config_sha256":marker["previous_config_sha256"],"image_id":before["image_id"]})
            check(receive()["phase"]=="abort","ADAPTER_RECOVERY_PHASE_INVALID")
        else:
            # The Host cannot mutate before the durable prepared marker.
            emit({"phase":"recovery","model":key,"original_request_id":marker["request_id"],
                  "previous_config_sha256":None,"image_id":before["image_id"]})
            check(receive()["phase"]=="abort","ADAPTER_RECOVERY_PHASE_INVALID")
        if not driver.running(spec):driver.start(spec)
        restored=backend_snapshot(driver,spec,base_command,previous,grant["base_gguf_sha256"])
        check(restored["image_id"]==before["image_id"] and restored["smoke_sha256"]==before["smoke_sha256"] and
              read_intent(route_file)==marker and approval(folder,request_id,approval_digest,action="rollback")== (grant,binding),
              "ADAPTER_RECOVERY_NOT_VERIFIED")
        check_resource(events)
        evidence={"schema":"gace.ai-core.runtime-rollback/v1","binding_digest":binding.binding_digest,
                  "previous":before,"restored":restored,"authorization_digest":approval_digest}
        immutable_receipt(folder/("runtime-rollback-"+digest(evidence)+".json"),evidence)
        restore_route(folder,route_file,previous)
        emit({"phase":"abort","result":"PASS","runtime_id":restored["runtime_id"]})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--request-id",required=True)
    p.add_argument("--approval-digest",required=True)
    p.add_argument("--recover",action="store_true")
    args=p.parse_args()
    (recover_session if args.recover else session)(args.request_id,args.approval_digest)

if __name__=="__main__":main()
