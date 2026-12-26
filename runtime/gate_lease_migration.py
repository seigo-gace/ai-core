"""Internal, reversible Gate journal format cutover; never deployment authority.

No CLI/HTTP route. The existing owner must hold the common exclusive lease
through its complete approved maintenance operation. Its trusted verifier must
revalidate the original private cutover plan, exact source and deployment
identities, genuine nontraining retirement and current Gate quiescence/legacy absence/idle
receipts under that SAME fd. This helper is not that verifier or permission to
stop/start a service. No caller-originated JSON or boolean grants authority.
"""
import base64
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

from . import model_gate
from .model_gate import AdmissionError
from .training_control import read_intent, reserve_intent, dispatch_path, stop_path
from .training_writer import read_record, require, HASH, SCHEMA, MAX_JOURNAL_BYTES
from .training_owner import private_directory, digest as owner_digest
from .training_job import _read_failed_writer_retirement_locked

OLD_KEYS=frozenset(("coder","qwen35","mimo9b","deepseek4b","qwen38","dasd4b"))
NEW_KEYS=frozenset(("mimo9b","deepseek4b","qwen38","dasd4b"))
JOURNAL="active-leases.json"
HANDOFF="handoff-state.json"
WRITER="training-writer-v1.json"
BACKUP_SCHEMA="gace.ai-core.gate-lease-cutover-backup/v1"
MAX_LEASE_BYTES=4096
MODE_SET=(0o400,0o600)
FOUR_MODE=0o600 # Existing Gate _persist_leases creates a private 0600 journal.


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hash(value):
    return isinstance(value,str) and HASH.fullmatch(value) is not None


def _object(raw):
    def unique(pairs):
        value={}
        for key,item in pairs:
            if key in value:raise ValueError("duplicate key")
            value[key]=item
        return value
    try:
        value=json.loads(raw,object_pairs_hook=unique)
        if not isinstance(value,dict):raise ValueError("object")
        return value
    except (ValueError,TypeError,UnicodeError) as exc:
        raise AdmissionError(409,"LEASE_CUTOVER_JSON_INVALID") from exc


def zero_lease_layout(raw):
    """Pure schema verifier, only exact observed six or target four zero counts."""
    value=_object(raw)
    require(set(value)=={"schema","active"} and type(value["schema"]) is int
            and value["schema"]==1 and isinstance(value["active"],dict),
            "LEASE_CUTOVER_LAYOUT_INVALID")
    counts=value["active"]
    require(all(type(v) is int and v==0 for v in counts.values()),
            "LEASE_CUTOVER_NOT_DRAINED")
    keys=frozenset(counts)
    require(keys in (OLD_KEYS,NEW_KEYS),"LEASE_CUTOVER_LAYOUT_INVALID")
    return "SIX" if keys==OLD_KEYS else "FOUR"


def canonical_four():
    # Exact format used by the existing model_gate._persist_leases().
    return json.dumps({"schema":1,"active":{m:0 for m in NEW_KEYS}},sort_keys=True).encode("utf-8")


@dataclass(frozen=True)
class _PrivateFile:
    raw: bytes
    mode: int
    device: int
    inode: int


def _read(path,maximum):
    try:
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
        with os.fdopen(fd,"rb") as stream:
            st=os.fstat(stream.fileno())
            require(stat.S_ISREG(st.st_mode) and st.st_uid==os.geteuid()
                    and st.st_nlink==1 and stat.S_IMODE(st.st_mode) in MODE_SET
                    and 0<st.st_size<=maximum,"LEASE_CUTOVER_PRIVATE_FILE_INVALID")
            raw=stream.read(maximum+1)
            after=os.fstat(stream.fileno())
        live=path.lstat()
        identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mode,s.st_uid,s.st_nlink,s.st_mtime_ns,s.st_ctime_ns)
        require(identity(st)==identity(after)==identity(live) and len(raw)==st.st_size,
                "LEASE_CUTOVER_FILE_CHANGED")
        return _PrivateFile(raw,stat.S_IMODE(st.st_mode),st.st_dev,st.st_ino)
    except OSError as exc:
        raise AdmissionError(409,"LEASE_CUTOVER_PRIVATE_FILE_UNAVAILABLE") from exc


def _optional_private(path,maximum):
    # Existing Gate treats literal absence as no handoff. A corrupt file,
    # dangling link or read error is never promoted to absence.
    try:path.lstat()
    except FileNotFoundError:return None
    return _read(path,maximum)


@dataclass(frozen=True)
class LockedLeaseObservation:
    direction: str
    layout: str
    lock_device: int
    lock_inode: int
    journal_sha256: str
    journal_mode: int
    handoff_sha256: str|None
    handoff_mode: int|None
    writer_sha256: str
    writer_mode: int
    writer_generation: int


@dataclass(frozen=True)
class VerifiedOwnerCutover:
    """Result type of a TRUSTED existing owner verifier, not an input schema.

    Hashes name verified immutable original evidence, not supplied assertions.
    The caller is responsible for their authentic private origin, expiry,
    exact old Gate/Owner/retired-backend identity and fresh idle observations.
    """
    observation: LockedLeaseObservation
    plan_sha256: str
    owner_approval_sha256: str
    old_gate_source_sha256: str
    new_gate_source_sha256: str
    legacy_absence_receipt_sha256: str
    idle_receipt_sha256: str
    retirement_receipt: dict
    original_journal_sha256: str
    original_journal_mode: int


def _lock(folder,fd):
    private_directory(folder,os.geteuid())
    require(folder.resolve(strict=True)==folder.absolute(),"LEASE_CUTOVER_DIRECTORY_INVALID")
    try:
        s=os.fstat(fd); live=(folder/"model-resource-v1.lock").lstat()
        require(stat.S_ISREG(live.st_mode) and live.st_uid==os.geteuid()
                and not live.st_mode&0o077 and live.st_nlink==1
                and (s.st_dev,s.st_ino)==(live.st_dev,live.st_ino),
                "LEASE_CUTOVER_COMMON_LOCK_MISMATCH")
        # Idempotent on the exact caller's descriptor; ensures a live EX
        # fence, and cannot succeed against another holder's lock.
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        after=(folder/"model-resource-v1.lock").lstat()
        require((after.st_dev,after.st_ino)==(s.st_dev,s.st_ino)
                and stat.S_ISREG(after.st_mode) and after.st_uid==os.geteuid()
                and not after.st_mode&0o077 and after.st_nlink==1,
                "LEASE_CUTOVER_COMMON_LOCK_MISMATCH")
        return s.st_dev,s.st_ino
    except OSError as exc:
        raise AdmissionError(429,"LEASE_CUTOVER_COMMON_LOCK_UNAVAILABLE") from exc


def _observe(folder,fd,direction):
    dev,ino=_lock(folder,fd)
    journal=_read(folder/JOURNAL,MAX_LEASE_BYTES)
    layout=zero_lease_layout(journal.raw)
    require(layout==("SIX" if direction=="MIGRATE" else "FOUR"),
            "LEASE_CUTOVER_DIRECTION_NOT_ADMITTED")
    handoff=_optional_private(folder/HANDOFF,MAX_LEASE_BYTES)
    if handoff is not None:
        h=_object(handoff.raw)
        require(set(h)=={"schema","handoff"} and type(h["schema"]) is int
                and h["schema"]==1 and h["handoff"] is None,"LEASE_CUTOVER_HANDOFF_NOT_IDLE")
    writer=_read(folder/WRITER,MAX_JOURNAL_BYTES)
    w=read_record(folder/WRITER)
    require(w==_object(writer.raw) and w.get("schema")==SCHEMA and w.get("state")=="FAILED"
            and w.get("model") in ("coder","qwen35") and w.get("generation")==w.get("epoch")
            and (w["lock_device"],w["lock_inode"])==(dev,ino),
            "LEASE_CUTOVER_WRITER_MISMATCH")
    generation=w["epoch"]
    require(read_intent(dispatch_path(folder,generation)) is None
            and read_intent(stop_path(folder,generation)) is None,
            "LEASE_CUTOVER_PENDING_INTENT")
    observed=LockedLeaseObservation(direction,layout,dev,ino,_sha(journal.raw),journal.mode,
                _sha(handoff.raw) if handoff else None,handoff.mode if handoff else None,
                _sha(writer.raw),writer.mode,generation)
    return observed,journal,handoff,writer,w


def _verified(plan,observed,w,folder,lock_fd):
    require(type(plan) is VerifiedOwnerCutover and plan.observation==observed
            and all(_hash(v) for v in (plan.plan_sha256,plan.owner_approval_sha256,
                plan.old_gate_source_sha256,plan.new_gate_source_sha256,
                plan.legacy_absence_receipt_sha256,plan.idle_receipt_sha256,
                plan.original_journal_sha256))
            and plan.original_journal_mode in MODE_SET
            and plan.old_gate_source_sha256!=plan.new_gate_source_sha256
            and plan.new_gate_source_sha256==_sha(Path(model_gate.__file__).read_bytes()),
            "LEASE_CUTOVER_VERIFIED_PLAN_REQUIRED",403)
    r=plan.retirement_receipt
    fields={"schema","state","scope","binding","approval_sha256","evidence_sha256",
            "decision_sha256","receipt_sha256"}
    require(isinstance(r,dict) and set(r)==fields and
            r["schema"]=="gace.ai-core.failed-writer-retirement/v1"
            and r["state"]=="RETIRED_FAILED_FOR_MAINTENANCE"
            and r["scope"]=="ABANDON_FAILED_TRAINING_FOR_MAINTENANCE"
            and all(_hash(r[k]) for k in ("approval_sha256","evidence_sha256","decision_sha256","receipt_sha256"))
            and r["receipt_sha256"]==owner_digest({k:v for k,v in r.items() if k!="receipt_sha256"})
            and isinstance(r["binding"],dict)
            and set(r["binding"])=={"generation","model","run_id","writer_id","binding_sha256","writer_sha256",
                 "packet_digest","rights_receipt_sha256","original_approval_sha256","job_sha256",
                 "dispatch_sha256","launch_sha256","spawn_sha256","worker_log_sha256"}
            and all(_hash(v) for k,v in r["binding"].items() if k not in ("generation","model","run_id","writer_id"))
            and all(r["binding"].get(k)==w[k] for k in ("generation","model","run_id","writer_id","binding_sha256"))
            and r["binding"].get("writer_sha256")==observed.writer_sha256,
            "LEASE_CUTOVER_RETIREMENT_RECEIPT_INVALID",403)
    # A well-formed callback receipt is not evidence of retirement. Re-read
    # the existing Owner's immutable approval/evidence/receipt and original
    # FAILED record under the same common EX fence before any replacement.
    actual=_read_failed_writer_retirement_locked(folder,
        expected_generation=observed.writer_generation,
        expected_writer_sha256=observed.writer_sha256,lock_fd=lock_fd)
    require(actual==r,"LEASE_CUTOVER_RETIREMENT_RECEIPT_INVALID",403)
    # Snapshot the verified input: independent repeated readback must be equal.
    return owner_digest({"plan_sha256":plan.plan_sha256,"owner_approval_sha256":plan.owner_approval_sha256,
             "old_gate_source_sha256":plan.old_gate_source_sha256,"new_gate_source_sha256":plan.new_gate_source_sha256,
             "legacy_absence_receipt_sha256":plan.legacy_absence_receipt_sha256,"idle_receipt_sha256":plan.idle_receipt_sha256,
             "retirement_receipt":r,"original_journal_sha256":plan.original_journal_sha256,
             "original_journal_mode":plan.original_journal_mode})


def _backup_fixed(plan,obs):
    return {"schema":BACKUP_SCHEMA,"plan_sha256":plan.plan_sha256,
            "owner_approval_sha256":plan.owner_approval_sha256,
            "old_gate_source_sha256":plan.old_gate_source_sha256,
            "new_gate_source_sha256":plan.new_gate_source_sha256,
            "retirement_receipt_sha256":plan.retirement_receipt["receipt_sha256"],
            "original_journal_sha256":plan.original_journal_sha256,
            "original_journal_mode":plan.original_journal_mode,
            "four_journal_sha256":_sha(canonical_four()),"four_journal_mode":FOUR_MODE,
            "lock_device":obs.lock_device,"lock_inode":obs.lock_inode,
            "handoff_sha256":obs.handoff_sha256,"handoff_mode":obs.handoff_mode,
            "writer_sha256":obs.writer_sha256,"writer_mode":obs.writer_mode,
            "writer_generation":obs.writer_generation}


def _read_backup(path):
    # reserve_intent writes exact canonical bytes, fsynced and no-clobber.
    # Missing is distinct from corrupt/symlink/changed serialization.
    try:path.lstat()
    except FileNotFoundError:return None,None
    saved=_read(path,16384)
    value=_object(saved.raw)
    require(saved.mode==0o600 and saved.raw==json.dumps(value,sort_keys=True,separators=(",",":")).encode("utf-8"),
            "LEASE_CUTOVER_BACKUP_SERIALIZATION_INVALID")
    return value,saved


def _original_from_backup(backup,plan,obs):
    fixed=_backup_fixed(plan,obs)
    require(isinstance(backup,dict) and set(backup)==set(fixed)|{
             "original_journal_base64","migration_legacy_absence_sha256",
             "migration_idle_receipt_sha256","backup_digest"}
            and all(backup.get(k)==v for k,v in fixed.items())
            and _hash(backup.get("migration_legacy_absence_sha256"))
            and _hash(backup.get("migration_idle_receipt_sha256"))
            and backup["backup_digest"]==owner_digest({k:v for k,v in backup.items() if k!="backup_digest"}),
            "LEASE_CUTOVER_BACKUP_BINDING_INVALID")
    try:
        raw=base64.b64decode(backup["original_journal_base64"],validate=True)
    except (ValueError,TypeError) as exc:
        raise AdmissionError(409,"LEASE_CUTOVER_BACKUP_INVALID") from exc
    require(0<len(raw)<=MAX_LEASE_BYTES and _sha(raw)==plan.original_journal_sha256
            and zero_lease_layout(raw)=="SIX","LEASE_CUTOVER_BACKUP_INVALID")
    return raw


def _replace_exact(folder,expected,raw,target_mode):
    """Only under the existing common EX owner fence. Preserve private mode."""
    target=folder/JOURNAL
    fd,name=tempfile.mkstemp(prefix=".gate-lease-cutover-",dir=folder)
    try:
        with os.fdopen(fd,"wb") as stream:
            os.fchmod(stream.fileno(),target_mode)
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        require(_read(target,MAX_LEASE_BYTES)==expected,"LEASE_CUTOVER_JOURNAL_CHANGED")
        os.replace(name,target)
        directory=os.open(folder,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:os.fsync(directory)
        finally:os.close(directory)
        current=_read(target,MAX_LEASE_BYTES)
        require(current.raw==raw and current.mode==target_mode,
                "LEASE_CUTOVER_READBACK_MISMATCH")
    except OSError as exc:
        # Backup retained. No automatic reverse, model operation or retry.
        raise AdmissionError(503,"LEASE_CUTOVER_WRITE_OUTCOME_UNKNOWN") from exc
    finally:
        if os.path.exists(name):os.unlink(name)


def migrate_gate_lease_journal_locked(folder,lock_fd,*,direction,verify_owner_plan):
    """Isolated candidate only; owner supplies genuine revalidation callback.

    verify_owner_plan(folder, lock_fd, observation) must read and verify the
    existing owner-approved plan, actual deployment/source/legacy absence and
    current idle receipt; additionally call the genuine retirement receipt
    verifier under this very fd. It must return VerifiedOwnerCutover, never
    consume a caller-provided boolean or unverified JSON. No production caller
    is wired by this module. The caller retains the EX fence across cutover.
    """
    require(direction in ("MIGRATE","ROLLBACK") and callable(verify_owner_plan),
            "LEASE_CUTOVER_VERIFIED_PLAN_REQUIRED",403)
    folder=Path(folder)
    observed,journal,handoff,writer,w=_observe(folder,lock_fd,direction)
    plan=verify_owner_plan(folder,lock_fd,observed)
    proof=_verified(plan,observed,w,folder,lock_fd)
    backup_path=folder/("active-leases-cutover-"+plan.plan_sha256+".json")
    backup,backup_file=_read_backup(backup_path)
    if direction=="MIGRATE":
        require(observed.journal_sha256==plan.original_journal_sha256
                and observed.journal_mode==plan.original_journal_mode,
                "LEASE_CUTOVER_ORIGINAL_JOURNAL_MISMATCH")
        if backup is None:
            backup={**_backup_fixed(plan,observed),
                    "original_journal_base64":base64.b64encode(journal.raw).decode("ascii"),
                    "migration_legacy_absence_sha256":plan.legacy_absence_receipt_sha256,
                    "migration_idle_receipt_sha256":plan.idle_receipt_sha256}
            backup["backup_digest"]=owner_digest(backup)
            reserve_intent(backup_path,backup)
            published,backup_file=_read_backup(backup_path)
            require(published==backup,"LEASE_CUTOVER_BACKUP_READBACK_MISMATCH")
        require(_original_from_backup(backup,plan,observed)==journal.raw,
                "LEASE_CUTOVER_BACKUP_INVALID")
        target=canonical_four();target_mode=FOUR_MODE
    else:
        require(backup is not None and journal.raw==canonical_four()
                and journal.mode==FOUR_MODE,
                "LEASE_CUTOVER_ROLLBACK_SOURCE_MISMATCH")
        target=_original_from_backup(backup,plan,observed);target_mode=plan.original_journal_mode
    # Re-read all private owner/lease bytes and authoritative current proof
    # before replacing. The private backup is durable and never overwritten.
    require(_observe(folder,lock_fd,direction)==(observed,journal,handoff,writer,w)
            and _read_backup(backup_path)==(backup,backup_file),"LEASE_CUTOVER_EVIDENCE_CHANGED")
    reverified=verify_owner_plan(folder,lock_fd,observed)
    require(_verified(reverified,observed,w,folder,lock_fd)==proof
            and _observe(folder,lock_fd,direction)==(observed,journal,handoff,writer,w)
            and _read_backup(backup_path)==(backup,backup_file),
            "LEASE_CUTOVER_EVIDENCE_CHANGED")
    _replace_exact(folder,journal,target,target_mode)
    # Same originals remain preserved; report only journal/backup digests.
    require(_lock(folder,lock_fd)==(observed.lock_device,observed.lock_inode)
            and _optional_private(folder/HANDOFF,MAX_LEASE_BYTES)==handoff
            and _read(folder/WRITER,MAX_JOURNAL_BYTES)==writer
            and read_record(folder/WRITER)==w
            and read_intent(dispatch_path(folder,w["epoch"])) is None
            and read_intent(stop_path(folder,w["epoch"])) is None
            and _read_backup(backup_path)==(backup,backup_file),
            "LEASE_CUTOVER_POST_WRITE_EVIDENCE_CHANGED")
    return {"status":"LEASE_JOURNAL_MIGRATED" if direction=="MIGRATE" else "LEASE_JOURNAL_RESTORED",
            "journal_sha256":_sha(target),"original_journal_sha256":plan.original_journal_sha256,
            "backup_digest":backup["backup_digest"],"backup_file_sha256":_sha(backup_file.raw),"writer_preserved":True,
            "deployment_authorized":False}
