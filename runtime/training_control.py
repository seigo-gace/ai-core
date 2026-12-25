"""Existing AI Core owner control interface. Never grants rights or starts a
trainer itself. Owner-composed admission and worker dispatch are mandatory.
Durable intents fence duplicate effects; they are NOT training receipts.
"""
import ctypes
import errno
import tempfile
import hashlib
import json
import os
from pathlib import Path
import stat
import time
import threading
if __package__:
    from .training_writer import read_record, write_record, require, HASH, IDENT
    from .model_gate import model_resource_lock, AdmissionError, scoped_training_locks_ready, training_execution_lock
else:
    from training_writer import read_record, write_record, require, HASH, IDENT
    from model_gate import model_resource_lock, AdmissionError, scoped_training_locks_ready, training_execution_lock

def identifier(v):
    return isinstance(v,str) and bool(IDENT.fullmatch(v))

def sha(v):
    return isinstance(v,str) and bool(HASH.fullmatch(v))

def read_intent(path,*,max_bytes=16384):
    try:
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise AdmissionError(503,"TRAINING_CONTROL_INTENT_UNAVAILABLE") from exc
    try:
        with os.fdopen(fd,"rb") as f:
            st=os.fstat(f.fileno())
            require(stat.S_ISREG(st.st_mode) and st.st_uid==os.geteuid() and st.st_nlink==1
                    and not st.st_mode&0o077,"TRAINING_CONTROL_INTENT_INVALID",503)
            raw=f.read(max_bytes+1)
        require(len(raw)<=max_bytes,"TRAINING_CONTROL_INTENT_INVALID",503)
        value=json.loads(raw)
        require(isinstance(value,dict),"TRAINING_CONTROL_INTENT_INVALID",503)
        return value
    except (OSError,ValueError,TypeError) as exc:
        raise AdmissionError(503,"TRAINING_CONTROL_INTENT_INVALID") from exc

def reserve_intent(path,value,*,max_bytes=16384):
    """Publish complete, durable bytes atomically, never replace an intent.

    Linux renameat2 NOREPLACE preserves a single-link inode and prevents a
    polling worker from observing a zero-length or partial stop request.
    """
    raw=json.dumps(value,sort_keys=True,separators=(",",":")).encode("utf-8")
    require(len(raw)<=max_bytes,"TRAINING_CONTROL_INTENT_INVALID",503)
    fd,name=tempfile.mkstemp(prefix=".training-intent-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        libc=ctypes.CDLL(None,use_errno=True)
        rename=getattr(libc,"renameat2",None)
        require(rename is not None,"TRAINING_CONTROL_ATOMIC_PUBLISH_UNAVAILABLE",503)
        rename.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
        rename.restype=ctypes.c_int
        if rename(-100,os.fsencode(name),-100,os.fsencode(path),1)!=0:
            code=ctypes.get_errno()
            if code==errno.EEXIST:
                raise AdmissionError(409,"TRAINING_CONTROL_EFFECT_ALREADY_RECORDED")
            raise AdmissionError(503,"TRAINING_CONTROL_ATOMIC_PUBLISH_FAILED")
        directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:
        if os.path.exists(name):os.unlink(name)

def stop_path(folder,generation):
    return Path(folder)/("training-stop-%d.json"%generation)

def stop_requested(folder,record):
    value=read_intent(stop_path(folder,record["epoch"]))
    if value is None:return False
    expected={"schema":"gace.ai-core.training-stop/v1","generation":record["epoch"],
              "writer_id":record["writer_id"],"run_id":record["run_id"],
              "binding_sha256":record["binding_sha256"]}
    require(set(value)==set(expected)|{"approval_digest","request_id"} and
            all(value.get(k)==v for k,v in expected.items()) and
            sha(value["approval_digest"]) and identifier(value["request_id"]),
            "TRAINING_STOP_INTENT_INVALID",503)
    return True

def writer_status(folder):
    folder=Path(folder)
    record=read_record(folder/"training-writer-v1.json")
    try:
        with model_resource_lock(folder,exclusive=False):
            if scoped_training_locks_ready(folder):
                with model_resource_lock(folder,scope="writer"):pass
            lock="SHARED_AVAILABLE"
    except AdmissionError as exc:
        if exc.code!="MODEL_RESOURCE_LEASE_BUSY":raise
        lock="EXCLUSIVE_HELD"
    state="NO_RECORD" if record is None else record["state"]
    if state=="ACTIVE" and lock=="SHARED_AVAILABLE":state="RECOVERY_REQUIRED"
    summary=None if record is None else {k:record.get(k) for k in
        ("schema","epoch","generation","writer_id","process_id","run_id","model","binding_sha256","gate_instance","state")}
    generation=0 if record is None else record["epoch"]
    pending=read_intent(dispatch_path(folder,generation))
    dispatch=None
    if pending is not None:
        validate_dispatch_intent(pending,generation)
        dispatch={"state":"OUTCOME_UNKNOWN" if pending["state"]=="RESERVED" else "ACKNOWLEDGED_WAITING_WRITER",
                  "request_id":pending["request_id"],"run_id":pending["run_id"],
                  "previous_generation":generation,"expires_at":pending["expires_at"]}
    stopping=False if record is None or record["state"]!="ACTIVE" else stop_requested(folder,record)
    require(read_record(folder/"training-writer-v1.json")==record,
            "TRAINING_WRITER_READBACK_CHANGED",503)
    return {"state":state,"kernel_lock":lock,"record":summary,
            "stop_requested":stopping,"dispatch":dispatch}

def dispatch_path(folder,generation):
    return Path(folder)/("training-dispatch-%d.json"%generation)

def pending_training_model(folder):
    folder=Path(folder)
    record=read_record(folder/"training-writer-v1.json")
    generation=0 if record is None else record["epoch"]
    intent=read_intent(dispatch_path(folder,generation))
    if intent is None:
        return None
    validate_dispatch_intent(intent,generation)
    # Expiration permits normal inference again, never a duplicate dispatch.
    # The worker rechecks the exact intent inside its writer lease.
    return intent["model"] if intent["expires_at"]>int(time.time()) else None

def pending_training_dispatch(folder):
    return pending_training_model(folder) is not None


def validate_dispatch_intent(value,generation):
    fields={"schema","request_id","run_id","expected_generation","packet_digest",
            "approval_digest","action","model","binding_sha256","expires_at","state"}
    ack=value.get("state")=="ACKNOWLEDGED"
    require(set(value)==fields|({"worker_receipt"} if ack else set()) and
            value.get("schema")=="gace.ai-core.training-dispatch/v1" and
            value.get("state") in ("RESERVED","ACKNOWLEDGED") and
            type(value.get("expected_generation")) is int and value["expected_generation"]==generation and
            identifier(value.get("request_id")) and identifier(value.get("run_id")) and
            value.get("action") in ("start","recovery") and value.get("model") in ("qwen35","coder") and
            all(sha(value.get(k)) for k in ("packet_digest","approval_digest","binding_sha256")) and
            type(value.get("expires_at")) is int and value["expires_at"]>0,
            "TRAINING_CONTROL_INTENT_INVALID",503)
    if ack:
        r=value["worker_receipt"]
        require(isinstance(r,dict) and set(r)=={"request_id","worker_id","evidence_sha256"} and
                r["request_id"]==value["request_id"] and identifier(r["worker_id"]) and
                sha(r["evidence_sha256"]),"TRAINING_CONTROL_INTENT_INVALID",503)

def verify_dispatch(folder,*,request_id,packet_digest,run_id,model,binding_sha256,previous_generation,recover):
    require(identifier(request_id) and sha(packet_digest),"TRAINING_CONTROL_APPROVED_DISPATCH_REQUIRED",403)
    value=read_intent(dispatch_path(folder,previous_generation))
    if value is not None:validate_dispatch_intent(value,previous_generation)
    require(isinstance(value,dict) and value.get("schema")=="gace.ai-core.training-dispatch/v1" and
            value.get("state") in ("RESERVED","ACKNOWLEDGED") and
            value.get("request_id")==request_id and value.get("packet_digest")==packet_digest and
            value.get("run_id")==run_id and value.get("model")==model and
            value.get("binding_sha256")==binding_sha256 and value.get("expected_generation")==previous_generation and
            value.get("action")==("recovery" if recover else "start") and
            type(value.get("expires_at")) is int and value["expires_at"]>int(time.time()) and
            sha(value.get("approval_digest")),"TRAINING_CONTROL_APPROVED_DISPATCH_REQUIRED",403)
    return value

class TrainingControl:
    """Composition boundary: owner readback + existing worker dispatcher.
    The HTTP body is only a request to look up an authorized action.
    No network call, worker or training state is fabricated on missing owner.
    """
    def __init__(self,folder,read_approved_action,dispatch_worker,*,prepare_training=None,prepare_next_replay=None,decision_qualify=None):
        require(callable(read_approved_action) and callable(dispatch_worker),
                "TRAINING_CONTROL_OWNER_NOT_CONNECTED",503)
        self.folder=Path(folder)
        self.read_approved_action=read_approved_action
        self.dispatch_worker=dispatch_worker
        require(prepare_training is None or callable(prepare_training),
                "TRAINING_PREPARE_INVALID",503)
        self.prepare_training=prepare_training
        require(prepare_next_replay is None or callable(prepare_next_replay),"TRAINING_PREPARE_INVALID",503)
        self.prepare_next_replay=prepare_next_replay
        require(decision_qualify is None or callable(decision_qualify),"DECISION_OWNER_INVALID",503)
        self._decision_qualify=decision_qualify
        self.decision_qualify=self.qualify_decision if decision_qualify is not None else None
        self.replay_thread=None
        self.replay_next_poll=0
        # Only serializes existing Gate dispatch and candidate qualification.
        # Never owns model memory or substitutes for the kernel leases.
        self.replay_admission=threading.Lock()

    def qualify_decision(self,request_json):
        if not self.replay_admission.acquire(blocking=False):
            raise AdmissionError(429,"DECISION_QUALIFICATION_ADMISSION_BUSY")
        try:
            # The authorized qualification may wait for the current complete
            # training slice, without starting another training dispatch.
            # No callback has been invoked yet, so there is no replay effect.
            deadline=time.monotonic()+30
            while True:
                status=writer_status(self.folder)
                if status["state"]!="ACTIVE" or status["kernel_lock"]!="EXCLUSIVE_HELD":
                    break
                if time.monotonic()>=deadline:
                    raise AdmissionError(429,"DECISION_QUALIFICATION_WRITER_BUSY")
                time.sleep(min(0.25,max(0,deadline-time.monotonic())))
            # Candidate-only qualification requires a completed existing
            # writer. An idle FAILED/STOPPED/orphan is not RELEASED, and a
            # current-generation dispatch (even an uncertain prior outcome)
            # cannot authorize candidate loading or lifecycle changes.
            # The actual callback still reacquires the same kernel lease
            # and rechecks the journal/artifact/resources; this readback is
            # a pre-callback refusal, never a new admission authority.
            require(status["state"]=="RELEASED" and status["kernel_lock"]=="SHARED_AVAILABLE" and status["dispatch"] is None,
                    "DECISION_QUALIFICATION_WRITER_BUSY",429)
            return self._qualify_decision_once(request_json)
        finally:
            self.replay_admission.release()

    def _qualify_decision_once(self,request_json):
        # The owner validates the pinned candidate and request BEFORE a
        # target-resident rejection. Never drain on malformed input, busy
        # work, unknown/timeout results, or an unconfigured owner.
        try:
            return self._decision_qualify(request_json)
        except AdmissionError as exc:
            if (exc.status!=429 or exc.code!="DECISION_QUALIFICATION_TARGET_RESIDENT"
                    or self.prepare_training is None):
                raise
        with training_execution_lock(self.folder,"qwen35"):
            status=writer_status(self.folder)
            require(status["state"]=="RELEASED" and status["dispatch"] is None,
                    "DECISION_QUALIFICATION_WRITER_BUSY",429)
            self.prepare_training("qwen35")
        # The owner reacquires the same lease and rechecks the actual target
        # residency, identity, writer and memory before loading. A new Qwen
        # request that wins this transition is never interrupted.
        return self._decision_qualify(request_json)

    def continue_replay_once(self):
        if not self.replay_admission.acquire(blocking=False):return None
        try:return self._continue_replay_once()
        finally:self.replay_admission.release()

    def _continue_replay_once(self):
        if self.prepare_next_replay is None:return None
        status=writer_status(self.folder)
        if status["state"] not in ("NO_RECORD","RELEASED","STOPPED") or status["kernel_lock"]!="SHARED_AVAILABLE" or status["dispatch"] is not None:
            return None
        result=self.prepare_next_replay()
        require(isinstance(result,dict),"TRAINING_AUTO_REPLAY_RESPONSE_INVALID",503)
        if result.get("state") in ("WAIT","DISABLED","NO_NEXT"):
            require(set(result)=={"state"},"TRAINING_AUTO_REPLAY_RESPONSE_INVALID",503)
            return None
        record=status["record"]
        native=result.get("state")=="NATIVE_READY"
        recovery=result.get("state")=="DECISION_RECOVERY_READY"
        require(set(result)=={"state","model","request"} and
                ((recovery and status["state"]=="STOPPED" and record is not None
                  and record["model"]==result["model"]=="qwen35" and isinstance(result["request"],dict)
                  and result["request"].get("run_id")==record["run_id"])
                 or (status["state"] in ("NO_RECORD","RELEASED") and
                     ((native and result["model"] in ("qwen35","coder")) or
                      (result["state"]=="READY" and record is not None and result["model"]==record["model"])))) and
                isinstance(result["request"],dict) and
                result["request"].get("expected_generation")== (record["epoch"] if record is not None else 0),
                "TRAINING_AUTO_REPLAY_RESPONSE_INVALID",503)
        # Recheck the exact writer and pending dispatch before the same
        # ordinary Gate admission/lease/reservation/dispatch path.
        if writer_status(self.folder)!=status:return None
        return self.execute("recovery" if recovery else "start",result["model"],result["request"])

    def _maintain_replay(self):
        try:
            self.continue_replay_once()
        except Exception as exc:
            code=getattr(exc,"code",type(exc).__name__)
            print(json.dumps({"status":"TRAINING_AUTO_REPLAY_PENDING","error":code}),flush=True)

    def poll_next_replay(self):
        # Called by the existing Gate maintenance loop. No second service,
        # scheduler, writer, or overlapping continuation thread.
        if self.prepare_next_replay is None:return
        if self.replay_thread is not None and self.replay_thread.is_alive():return
        now=time.monotonic()
        if now<self.replay_next_poll:return
        self.replay_next_poll=now+30
        self.replay_thread=threading.Thread(target=self._maintain_replay,daemon=True,name="training-auto-replay")
        self.replay_thread.start()

    def execute(self,action,model,request):
        fields={"request_id","run_id","expected_generation","packet_digest","approval_digest"}
        if action=="stop":fields=fields|{"writer_id"}
        require(action in ("start","stop","recovery") and model in ("qwen35","coder") and
                isinstance(request,dict) and set(request)==fields and
                identifier(request.get("request_id")) and identifier(request.get("run_id")) and
                type(request.get("expected_generation")) is int and request["expected_generation"]>=0 and
                sha(request.get("packet_digest")) and sha(request.get("approval_digest")) and
                (action!="stop" or identifier(request.get("writer_id"))),
                "TRAINING_CONTROL_REQUEST_INVALID",422)
        approved=self.read_approved_action(action,model,dict(request))
        require(isinstance(approved,dict) and set(approved)==fields|{"action","model","binding_sha256","expires_at"}
                and all(approved.get(k)==v for k,v in request.items()) and approved["action"]==action and
                approved["model"]==model and sha(approved["binding_sha256"]) and
                type(approved["expires_at"]) is int and approved["expires_at"]>int(time.time()),
                "TRAINING_CONTROL_ACTION_NOT_AUTHORIZED",403)
        g=request["expected_generation"]
        journal=self.folder/"training-writer-v1.json"
        if action=="stop":
            r=read_record(journal)
            observation=writer_status(self.folder)
            require(observation["state"]=="ACTIVE" and observation["kernel_lock"]=="EXCLUSIVE_HELD",
                    "TRAINING_CONTROL_NO_ACTIVE_WRITER",409)
            require(r is not None and r["state"]=="ACTIVE" and
                    (r["epoch"],r["run_id"],r["model"],r["writer_id"],r["binding_sha256"])==
                    (g,request["run_id"],model,request["writer_id"],approved["binding_sha256"]),
                    "TRAINING_CONTROL_STALE_WRITER",409)
            value={"schema":"gace.ai-core.training-stop/v1","generation":g,"writer_id":r["writer_id"],
                    "run_id":r["run_id"],"binding_sha256":r["binding_sha256"],
                    "approval_digest":request["approval_digest"],"request_id":request["request_id"]}
            path=stop_path(self.folder,g)
            old=read_intent(path)
            if old is None:reserve_intent(path,value)
            else:require(old==value,"TRAINING_CONTROL_STOP_CONFLICT",409)
            after=read_record(journal)
            # The same writer may consume our durable stop intent before
            # this readback. STOPPED is successful acceptance, not a stale
            # generation; any different writer or other outcome still fails.
            require(after==r or after=={**r,"state":"STOPPED"},
                    "TRAINING_CONTROL_STALE_WRITER",409)
            require(read_intent(path)==value,"TRAINING_CONTROL_STOP_CONFLICT",409)
            return {"state":"STOP_REQUESTED","request_id":request["request_id"],"generation":g}
        # A single reservation per current writer generation. The resource
        # lock is released before worker dispatch, and the worker must acquire
        # the SAME lock and consume the exact intent at its own entry.
        with training_execution_lock(self.folder,model):
            r=read_record(journal)
            require(g==(0 if r is None else r["epoch"]),"TRAINING_PACKET_GENERATION_STALE",409)
            if action=="start":
                require(r is None or (r["state"]=="RELEASED" and r["run_id"]!=request["run_id"] and
                        request["run_id"] not in r.get("completed_runs",{})),
                        "TRAINING_CONTROL_RECOVERY_REQUIRED",409)
            else:
                require(r is not None and r["state"] in ("ACTIVE","FAILED","STOPPED") and
                        (r["run_id"],r["model"],r["binding_sha256"])==
                        (request["run_id"],model,approved["binding_sha256"]),
                        "TRAINING_RECOVERY_BINDING_MISMATCH",409)
            path=dispatch_path(self.folder,g)
            value={"schema":"gace.ai-core.training-dispatch/v1",**approved,"state":"RESERVED"}
            require(read_intent(path) is None,"TRAINING_CONTROL_EFFECT_ALREADY_RECORDED",409)
            require(approved["expires_at"]>int(time.time()),"TRAINING_CONTROL_ACTION_EXPIRED",403)
            if self.prepare_training is not None:
                self.prepare_training(model)
            require(approved["expires_at"]>int(time.time()),"TRAINING_CONTROL_ACTION_EXPIRED",403)
            reserve_intent(path,value)
        # A lost acknowledgement stays RESERVED; never retry it automatically.
        # The actual worker readback, not a Boolean or caller JSON, supplies ACK.
        ack=self.dispatch_worker(dict(approved))
        require(isinstance(ack,dict) and set(ack)=={"request_id","worker_id","evidence_sha256"} and
                ack["request_id"]==request["request_id"] and identifier(ack["worker_id"]) and
                sha(ack["evidence_sha256"]),"TRAINING_CONTROL_DISPATCH_OUTCOME_UNKNOWN",503)
        require(read_intent(path)==value,"TRAINING_CONTROL_INTENT_CHANGED",503)
        write_record(path,{**value,"state":"ACKNOWLEDGED","worker_receipt":ack})
        return {"state":"DISPATCH_ACKNOWLEDGED","request_id":request["request_id"],
                "previous_generation":g,"worker_id":ack["worker_id"],"evidence_sha256":ack["evidence_sha256"]}
