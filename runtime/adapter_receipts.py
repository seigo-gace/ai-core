"""Owner-side adapter acceptance readback. No training, load or promotion effect.

Receipt readers are composed by the relevant existing owners, never by HTTP
caller JSON. The validation of a receipt is not its issuance or authorization.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import os
import re
import stat
import time
import tempfile

STAGES=("TRAINED","HOLDOUT_PASSED","LOADED","ACTIVE","PROMOTED")
FILES=("adapter_config.json","adapter_model.safetensors")
HASH=re.compile(r"[0-9a-f]{64}\Z")

class ReceiptError(ValueError): pass

def check(ok,code):
    if not ok: raise ReceiptError(code)

def sha(v):
    return isinstance(v,str) and bool(HASH.fullmatch(v))

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),
                                     ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def file_hash(path):
    # Open the exact regular file, refuse symbolic links and unstable bytes.
    try:
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,"rb") as f:
            before=os.fstat(f.fileno())
            check(stat.S_ISREG(before.st_mode),"ADAPTER_FILE_INVALID")
            h=hashlib.sha256()
            for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
            after=os.fstat(f.fileno())
            check((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
                  (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),
                  "ADAPTER_FILE_CHANGED")
            current=Path(path).lstat()
            check((current.st_dev,current.st_ino)==(after.st_dev,after.st_ino),
                  "ADAPTER_FILE_CHANGED")
            return h.hexdigest()
    except OSError as exc: raise ReceiptError("ADAPTER_FILE_UNAVAILABLE") from exc

@dataclass(frozen=True)
class CandidateBinding:
    run_id: str
    model: str
    checkpoint_revision: str
    dataset_version: str
    manifest_sha256: str
    artifact_sha256: str
    @property
    def binding_digest(self): return digest(asdict(self))

@dataclass(frozen=True)
class StageReceipt:
    stage: str
    binding_digest: str
    previous_digest: str
    owner: str
    evidence_digest: str
    observed_at: int
    result: str
    runtime_id: str = ""
    runtime_artifact_sha256: str = ""
    authorization_digest: str = ""
    rollback_digest: str = ""
    @property
    def receipt_digest(self): return digest(asdict(self))

def read_trained(run_dir,binding,now):
    check(isinstance(binding,CandidateBinding) and all(
        isinstance(v,str) and bool(v) for v in (binding.run_id,binding.model,
        binding.checkpoint_revision,binding.dataset_version)) and
        sha(binding.manifest_sha256) and sha(binding.artifact_sha256),
        "ADAPTER_BINDING_INVALID")
    root=Path(run_dir)
    check(root.is_dir() and not root.is_symlink(),"ADAPTER_RUN_INVALID")
    manifest=root/"training-result.json"
    try:
        raw=manifest.read_bytes()
        check(len(raw)<=4*1024*1024 and not manifest.is_symlink() and
              hashlib.sha256(raw).hexdigest()==binding.manifest_sha256 and
              file_hash(manifest)==binding.manifest_sha256,"ADAPTER_MANIFEST_MISMATCH")
        m=json.loads(raw)
    except (OSError,ValueError) as exc:
        if isinstance(exc,ReceiptError):raise
        raise ReceiptError("ADAPTER_MANIFEST_INVALID") from exc
    check(isinstance(m,dict) and m.get("schema")=="gace.qwen-lora-result.v1"
          and m.get("training_scope") in ("VERIFIED_KB_TEACHER","DIRECT_ORIGINAL_TEACHER")
          and (m.get("model"),m.get("checkpoint_revision"),m.get("dataset_version"))==
              (binding.model,binding.checkpoint_revision,binding.dataset_version)
          and type(m.get("optimizer_steps")) is int and m["optimizer_steps"]>0
          and type(m.get("supervised_tokens")) is int and m["supervised_tokens"]>0
          and sha(m.get("adapter_before_sha256")) and sha(m.get("adapter_after_sha256"))
          and m["adapter_before_sha256"]!=m["adapter_after_sha256"],
          "ADAPTER_TRAINING_NOT_VERIFIED")
    # Run identity is bound by the existing owner and the exact manifest hash.
    # Older manifests cannot be substituted by reusing a directory name.
    a=m.get("artifact_sha256")
    check(isinstance(a,dict) and set(a)==set(FILES) and all(sha(v) for v in a.values())
          and digest(a)==binding.artifact_sha256,"ADAPTER_ARTIFACT_BINDING_INVALID")
    for name in FILES:check(file_hash(root/name)==a[name],"ADAPTER_ARTIFACT_HASH_MISMATCH")
    check(file_hash(manifest)==binding.manifest_sha256,"ADAPTER_MANIFEST_MISMATCH")
    return StageReceipt("TRAINED",binding.binding_digest,"","training-owner",
                        binding.manifest_sha256,now,"PASS")

OWNER_BINDING_FIELDS={"run_id","writer_id","generation","binding_sha256","dispatch_request_id",
                      "dispatch_packet_digest","dataset_digest","holdout_digest","checkpoint_manifest_sha256"}

def validate_owner_binding(context):
    check(isinstance(context,dict) and set(context)==OWNER_BINDING_FIELDS and
          all(isinstance(context[k],str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}",context[k])
              for k in ("run_id","writer_id","dispatch_request_id")) and
          type(context["generation"]) is int and context["generation"]>0 and
          all(sha(context[k]) for k in OWNER_BINDING_FIELDS-
              {"run_id","writer_id","dispatch_request_id","generation"}),
          "ADAPTER_TRAINING_OWNER_BINDING_INVALID")

def immutable_receipt(path,value):
    path=Path(path)
    check(path.parent.is_dir() and not path.parent.is_symlink(),"ADAPTER_RECEIPT_DIRECTORY_INVALID")
    raw=json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode("utf-8")
    expected=hashlib.sha256(raw).hexdigest()
    fd,name=tempfile.mkstemp(prefix=".receipt-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
        try:os.link(name,path,follow_symlinks=False)
        except FileExistsError:
            check(file_hash(path)==expected,"ADAPTER_RECEIPT_CONFLICT")
        parent=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(parent)
        finally:os.close(parent)
    finally:
        os.unlink(name)

def publish_trained_receipt(run_dir,report,owner_binding,checkpoint_state,*,now=None):
    validate_owner_binding(owner_binding)
    check(isinstance(checkpoint_state,dict) and
          checkpoint_state.get("writer_id")==owner_binding["writer_id"] and
          checkpoint_state.get("epoch")==owner_binding["generation"] and
          callable(checkpoint_state.get("assert_current")) and
          report.get("owner_run_binding")==owner_binding,"ADAPTER_TRAINING_WRITER_BINDING_INVALID")
    def fence():
        check(checkpoint_state["assert_current"](owner_binding["writer_id"],owner_binding["generation"]) is True,
              "ADAPTER_TRAINING_WRITER_STALE")
    fence()
    root=Path(run_dir)
    path=root/"training-result.json"
    check(json.loads(path.read_bytes())==report,"ADAPTER_MANIFEST_MISMATCH")
    binding=CandidateBinding(owner_binding["run_id"],report["model"],report["checkpoint_revision"],
            report["dataset_version"],file_hash(path),digest(report["artifact_sha256"]))
    trained=read_trained(root,binding,int(time.time()) if now is None else now)
    value={"schema":"gace.ai-core.trained-receipt/v1","binding":asdict(binding),
           "owner_binding":owner_binding,"receipt":asdict(trained),"receipt_digest":trained.receipt_digest}
    fence()
    immutable_receipt(root/"trained-receipt.json",value)
    fence()
    return binding

def read_published_trained(root,binding,now):
    root=Path(root);path=root/"trained-receipt.json"
    check(path.is_file() and not path.is_symlink(),"ADAPTER_TRAINED_RECEIPT_MISSING")
    try:
        raw=path.read_bytes();check(len(raw)<=16384 and file_hash(path)==hashlib.sha256(raw).hexdigest(),
             "ADAPTER_TRAINED_RECEIPT_INVALID")
        value=json.loads(raw)
        check(isinstance(value,dict) and set(value)=={"schema","binding","owner_binding","receipt","receipt_digest"}
              and value["schema"]=="gace.ai-core.trained-receipt/v1" and value["binding"]==asdict(binding),
              "ADAPTER_TRAINED_RECEIPT_INVALID")
        owner=value["owner_binding"];validate_owner_binding(owner)
        m=json.loads((root/"training-result.json").read_bytes())
        check(owner["run_id"]==binding.run_id and m.get("owner_run_binding")==owner,
              "ADAPTER_TRAINING_OWNER_BINDING_INVALID")
        r=StageReceipt(**value["receipt"])
        check(type(r.observed_at) is int and 0<r.observed_at<=now and
              r==read_trained(root,binding,r.observed_at) and r.receipt_digest==value["receipt_digest"],
              "ADAPTER_TRAINED_RECEIPT_INVALID")
        return r
    except (OSError,TypeError,ValueError,KeyError) as exc:
        if isinstance(exc,ReceiptError):raise
        raise ReceiptError("ADAPTER_TRAINED_RECEIPT_INVALID") from exc

def inspect_acceptance(run_dir,binding,read_owner_receipt,*,now=None,max_live_age=60,persisted=True):
    """Independently read each stage, with exact predecessor and artifact binding.

    Missing downstream receipts do not invalidate a verified upstream stage.
    No stage follows from a loss improvement, a configured flag or a prior run.
    """
    check(callable(read_owner_receipt),"ADAPTER_RECEIPT_OWNER_REQUIRED")
    now=int(time.time()) if now is None else now
    check(type(now) is int and type(max_live_age) is int and 0<max_live_age<=300,
          "ADAPTER_READBACK_TIME_INVALID")
    # Formal default requires actual writer-issued durable receipt.
    # persisted=False is only legacy artifact observation; never promotion.
    if persisted:
        trained=read_published_trained(run_dir,binding,now)
        prev=trained.receipt_digest
    else:
        trained=read_trained(run_dir,binding,now)
        prev=digest({"stage":"TRAINED","binding":binding.binding_digest,
                     "evidence":trained.evidence_digest})
    result={stage:"NOT_VERIFIED" for stage in STAGES}
    result["TRAINED"]="PASS"
    owners={"HOLDOUT_PASSED":"independent-evaluator","LOADED":"model-loader",
            "ACTIVE":"runtime-owner","PROMOTED":"promotion-owner"}
    runtime=""
    observed_at=trained.observed_at if persisted else 0
    for stage in STAGES[1:]:
        r=read_owner_receipt(stage,binding,prev)
        # The owner call is a separate effect boundary; do not accept a
        # receipt against bytes replaced during that readback.
        if persisted:
            check(read_published_trained(run_dir,binding,now)==trained,
                  "ADAPTER_TRAINED_RECEIPT_CHANGED")
        else:read_trained(run_dir,binding,now)
        if r is None:break
        check(isinstance(r,StageReceipt) and r.stage==stage and
              r.binding_digest==binding.binding_digest and r.previous_digest==prev and
              r.owner==owners[stage] and sha(r.evidence_digest) and
              type(r.observed_at) is int and 0<r.observed_at<=now and
              r.observed_at>=observed_at,"ADAPTER_RECEIPT_BINDING_INVALID")
        check(r.result=="PASS","ADAPTER_"+stage+"_NOT_PASSED")
        if stage in ("LOADED","ACTIVE","PROMOTED"):
            check(bool(r.runtime_id) and r.runtime_artifact_sha256==binding.artifact_sha256,
                  "ADAPTER_RUNTIME_ARTIFACT_MISMATCH")
            if stage=="LOADED":runtime=r.runtime_id
            else:check(r.runtime_id==runtime,"ADAPTER_RUNTIME_ID_MISMATCH")
        if stage in ("LOADED","ACTIVE"):
            check(now-r.observed_at<=max_live_age,"ADAPTER_RUNTIME_RECEIPT_STALE")
        if stage=="PROMOTED":
            check(sha(r.authorization_digest) and sha(r.rollback_digest),
                  "ADAPTER_PROMOTION_EVIDENCE_MISSING")
        if persisted:
            folder=Path(run_dir)/"acceptance-receipts"
            folder.mkdir(mode=0o700,exist_ok=True)
            check(not folder.is_symlink() and folder.is_dir(),"ADAPTER_RECEIPT_DIRECTORY_INVALID")
            immutable_receipt(folder/(stage.lower()+"-"+r.receipt_digest+".json"),
                {"schema":"gace.ai-core.acceptance-receipt/v1","binding":asdict(binding),
                 "receipt":asdict(r),"receipt_digest":r.receipt_digest})
        result[stage]="PASS"
        observed_at=r.observed_at
        prev=r.receipt_digest
    return result


def read_completed_training_batch(run_dir, binding, read_job, *, now=None):
    """Return an authenticated owner-side consumption readback, not a grant.

    The caller must bind read_job to the existing private, pinned approval
    authority. A successful training receipt does not authorize promotion.
    """
    check(callable(read_job), "ADAPTER_CONSUMPTION_OWNER_REQUIRED")
    now=int(time.time()) if now is None else now
    root=Path(run_dir)
    trained=read_published_trained(root,binding,now)
    receipt_path=root/"trained-receipt.json"
    receipt_sha=file_hash(receipt_path)
    raw=receipt_path.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==receipt_sha,
          "ADAPTER_CONSUMPTION_RECEIPT_CHANGED")
    owner=json.loads(raw)["owner_binding"]
    validate_owner_binding(owner)
    job=read_job(owner["dispatch_packet_digest"])
    fields={"packet_digest","binding_sha256","dataset_version","dataset_digest",
            "dev_holdout_digest","checkpoint_manifest_sha256",
            "memory_reservation_bytes","params","rights_receipt_sha256"}
    check(isinstance(job,dict) and set(job)==fields and
          job["packet_digest"]==owner["dispatch_packet_digest"] and
          job["binding_sha256"]==owner["binding_sha256"] and
          job["dataset_version"]==binding.dataset_version and
          job["dataset_digest"]==owner["dataset_digest"] and
          job["dev_holdout_digest"]==owner["holdout_digest"] and
          job["checkpoint_manifest_sha256"]==owner["checkpoint_manifest_sha256"] and
          sha(job["rights_receipt_sha256"]),
          "ADAPTER_CONSUMPTION_JOB_BINDING_INVALID")
    pinned=json.loads(json.dumps(job,sort_keys=True,allow_nan=False))
    check(read_job(owner["dispatch_packet_digest"])==pinned and
          file_hash(receipt_path)==receipt_sha and
          read_published_trained(root,binding,now)==trained,
          "ADAPTER_CONSUMPTION_READBACK_CHANGED")
    body={"schema":"gace.ai-core.training-consumption/v1",
          "stage":"TRAINED","binding":asdict(binding),
          "owner_binding":owner,"trained_receipt_digest":trained.receipt_digest,
          "trained_receipt_sha256":receipt_sha,
          "rights_receipt_sha256":pinned["rights_receipt_sha256"]}
    return {**body,"consumption_digest":digest(body)}
