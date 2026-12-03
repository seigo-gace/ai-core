#!/usr/bin/env python3
"""Existing Host Compose adapter loader. Private owner approval is mandatory.
Only the named existing AI Core model is recreated; the Gate holds its kernel
lease throughout trial, rollback verification and final activation.
"""
import argparse
import hashlib
import copy
import json
import os
from pathlib import Path
import select
import subprocess

ROOT=Path("/home/admin1/projects/ai-core")

def command(args,timeout=45):
    p=subprocess.run(args,capture_output=True,timeout=timeout,check=False)
    if p.returncode:raise RuntimeError("HOST_ADAPTER_COMMAND_FAILED_"+str(p.returncode))
    return p.stdout

def inspect(model):
    rows=json.loads(command(["docker","inspect","ai-"+model]))
    if len(rows)!=1:raise RuntimeError("HOST_ADAPTER_CONTAINER_INVALID")
    return rows[0]

def config_args(files):
    return ["docker","compose","-p","ai-core","--project-directory",str(ROOT)]+[arg for f in files for arg in ("-f",str(f))]

def compose_hash(files,model):
    return command(config_args(files)+["config","--hash",model]).decode().strip().split()[-1]

def candidate_config(old,plan):
    result=copy.deepcopy(old)
    model=plan["model"];svc=result["services"][model]
    previous=plan["previous"]
    expected=plan["base_command"]+([] if previous is None else ["--lora",previous["backend_path"]])
    if svc["command"]!=expected:raise RuntimeError("HOST_ADAPTER_COMMAND_CHANGED")
    svc["command"]=plan["base_command"]+["--lora",plan["candidate"]["backend_path"]]
    if previous is not None:
        svc["volumes"]=[v for v in svc["volumes"] if v.get("target")!=previous["backend_path"]]
    svc["volumes"].append({"type":"bind","source":plan["candidate"]["source_path"],
                           "target":plan["candidate"]["backend_path"],"read_only":True,
                           "bind":{"create_host_path":False}})
    return result

def write(path,value):
    with path.open("x") as f:
        os.fchmod(f.fileno(),0o600)
        json.dump(value,f,sort_keys=True,separators=(",",":"));f.flush();os.fsync(f.fileno())

class OwnerPhaseError(RuntimeError):pass
class OutcomeUnknown(RuntimeError):pass

def get(child,timeout=300):
    if not select.select([child.stdout],[],[],timeout)[0]:raise OutcomeUnknown("ADAPTER_OWNER_TIMEOUT")
    line=child.stdout.readline(16385)
    if not line or len(line)>16384:raise OutcomeUnknown("ADAPTER_OWNER_PROTOCOL_LOST")
    value=json.loads(line)
    if not isinstance(value,dict):raise RuntimeError("ADAPTER_OWNER_PROTOCOL_INVALID")
    return value

def send(child,phase,**fields):
    child.stdin.write((json.dumps({"phase":phase,**fields})+"\n").encode());child.stdin.flush()
    value=get(child)
    if value.get("phase")=="error":raise OwnerPhaseError("ADAPTER_OWNER_PHASE_FAILED")
    if value.get("phase")!=phase or value.get("result")!="PASS":
        raise OutcomeUnknown("ADAPTER_OWNER_PHASE_UNKNOWN")
    return value

def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def apply(path,model,expected_image,other,expected_sha):
    if sha(path)!=expected_sha:raise OutcomeUnknown("HOST_ADAPTER_CONFIG_BYTES_CHANGED")
    command(config_args([path])+["create","--no-build","--pull","never","--force-recreate",model],timeout=150)
    live=inspect(model)
    if live["Image"]!=expected_image or live["State"]["Running"]:raise RuntimeError("HOST_ADAPTER_CREATE_IDENTITY_CHANGED")
    if live["Config"]["Labels"]["com.docker.compose.config-hash"]!=compose_hash([path],model):
        raise RuntimeError("HOST_ADAPTER_CONFIG_HASH_CHANGED")
    for key,identity in other.items():
        c=inspect(key)
        if (c["Id"],c["State"]["Running"])!=identity:raise RuntimeError("HOST_ADAPTER_OTHER_MODEL_CHANGED")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--request-id",required=True)
    p.add_argument("--approval-digest",required=True)
    p.add_argument("--recover",action="store_true")
    args=p.parse_args()
    child=subprocess.Popen(["docker","exec","-i","ai-core-model-gate","python3","-B","-m","runtime.adapter_activation",
                            "--request-id",args.request_id,"--approval-digest",args.approval_digest]+(["--recover"] if args.recover else []),
                           stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    old_path=None;effect=False;plan=None;final_sent=False
    try:
        plan=get(child)
        if args.recover:
            if plan.get("phase")!="recovery" or plan.get("model") not in ("qwen35","coder"):
                raise OutcomeUnknown("HOST_ADAPTER_RECOVERY_PLAN_INVALID")
            model=plan["model"];expected=plan["previous_config_sha256"]
            if expected is not None:
                old_path=ROOT/".ai-core"/("adapter-cutover-"+plan["original_request_id"])/"previous.json"
                other={}
                for key in ("qwen35","coder","qwen3","granite","ministral"):
                    if key!=model:
                        c=inspect(key);other[key]=(c["Id"],c["State"]["Running"])
                apply(old_path,model,plan["image_id"],other,expected)
            result=send(child,"abort")
            if child.wait(timeout=15)!=0:raise OutcomeUnknown("ADAPTER_RECOVERY_FINAL_UNKNOWN")
            print(json.dumps(result,sort_keys=True))
            return
        if plan.get("phase")!="plan" or plan.get("model") not in ("qwen35","coder"):
            raise RuntimeError("HOST_ADAPTER_PLAN_INVALID")
        model=plan["model"];live=inspect(model)
        if live["Id"]!=plan["old_container_id"] or live["Image"]!=plan["image_id"]:
            raise RuntimeError("HOST_ADAPTER_PRIOR_CHANGED")
        labels=live["Config"]["Labels"]
        if labels["com.docker.compose.project"]!="ai-core" or labels["com.docker.compose.service"]!=model:
            raise RuntimeError("HOST_ADAPTER_COMPOSE_OWNER_CHANGED")
        files=[Path(p) for p in labels["com.docker.compose.project.config_files"].split(",")]
        if not files or any(not f.is_file() or not f.resolve().is_relative_to(ROOT) for f in files):
            raise RuntimeError("HOST_ADAPTER_COMPOSE_FILES_INVALID")
        if compose_hash(files,model)!=labels["com.docker.compose.config-hash"]:
            raise RuntimeError("HOST_ADAPTER_COMPOSE_SOURCE_CHANGED")
        old=json.loads(command(config_args(files)+["config","--format","json"]))
        if set(old["services"])!={"qwen35","coder","qwen3","granite","ministral"}:
            raise RuntimeError("HOST_ADAPTER_COMPOSE_SERVICES_INVALID")
        if any(set(s)&{"environment","env_file","secrets","configs"} for s in old["services"].values()):
            raise RuntimeError("HOST_ADAPTER_UNEXPECTED_SECRET_CONFIG")
        svc=old["services"][model]
        if command(["docker","image","inspect","--format","{{.Id}}",svc["image"]]).decode().strip()!=plan["image_id"]:
            raise RuntimeError("HOST_ADAPTER_IMAGE_TAG_CHANGED")
        directory=ROOT/".ai-core"/("adapter-cutover-"+args.request_id)
        directory.mkdir(mode=0o700)
        old_path=directory/"previous.json";new_path=directory/"candidate.json"
        write(old_path,old);write(new_path,candidate_config(old,plan))
        if compose_hash([old_path],model)!=labels["com.docker.compose.config-hash"]:
            raise RuntimeError("HOST_ADAPTER_ROLLBACK_CONFIG_NOT_EXACT")
        command(config_args([new_path])+["config","--quiet"])
        other={}
        for key in old["services"]:
            if key!=model:
                c=inspect(key);other[key]=(c["Id"],c["State"]["Running"])
        old_sha,new_sha=sha(old_path),sha(new_path)
        effect=True
        send(child,"prepared",previous_config_sha256=old_sha,candidate_config_sha256=new_sha)
        apply(new_path,model,plan["image_id"],other,new_sha);send(child,"trial")
        apply(old_path,model,plan["image_id"],other,old_sha);send(child,"rollback")
        apply(new_path,model,plan["image_id"],other,new_sha);final_sent=True;result=send(child,"final")
        if child.wait(timeout=15)!=0:raise OutcomeUnknown("ADAPTER_OWNER_FINAL_UNKNOWN")
        print(json.dumps(result,sort_keys=True))
    except BaseException as exc:
        # Unknown results may already have committed or still be executing.
        # Do not blindly stop or recreate an active backend in that case.
        unknown=isinstance(exc,(OutcomeUnknown,subprocess.TimeoutExpired,TimeoutError)) or (final_sent and not isinstance(exc,OwnerPhaseError))
        if not args.recover and not unknown and child.poll() is None and plan is not None:
            if effect and old_path is not None:apply(old_path,model,plan["image_id"],other,old_sha)
            try:
                child.stdin.write(b'{"phase":"abort"}\n');child.stdin.flush()
                value=get(child)
                if value.get("phase")=="error":value=get(child)
                if value.get("phase")!="abort" or value.get("result")!="PASS":
                    raise RuntimeError("ADAPTER_ROLLBACK_UNKNOWN")
            finally:
                child.stdin.close()
        raise
    finally:
        if child.poll() is None:
            if child.stdin and not child.stdin.closed:child.stdin.close()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=10)

if __name__=="__main__":main()
