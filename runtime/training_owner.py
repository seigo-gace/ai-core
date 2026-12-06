"""AI Core's local, authenticated owner transport, not a second scheduler.

The Gate owns reservations and the existing training writer owns execution.
An explicitly provisioned host owner reads approved actions and launches a
fixed worker. No HTTP request supplies a command, interpreter, path, rights
or resource allowance. The existing private state volume is the transport.
"""
import hashlib
import json
import os
from pathlib import Path
import socket
import socketserver
import signal
import stat
import struct
import subprocess
import threading
import time
if __package__:
    from .training_control import TrainingControl, read_intent, reserve_intent, verify_dispatch, identifier, sha, require
    from .model_gate import AdmissionError
else:
    from training_control import TrainingControl, read_intent, reserve_intent, verify_dispatch, identifier, sha, require
    from model_gate import AdmissionError

LIMIT=32768
SOCKET_NAME="training-owner.sock"
REQUEST_FIELDS={"request_id","run_id","expected_generation","packet_digest","approval_digest"}

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def peer_uid(sock):
    return struct.unpack("3i",sock.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))[1]

def read_message(stream):
    raw=stream.readline(LIMIT+1)
    require(0<len(raw)<=LIMIT and raw.endswith(b"\n"),"TRAINING_OWNER_PROTOCOL_INVALID",503)
    try:value=json.loads(raw)
    except (ValueError,UnicodeError) as exc:
        raise AdmissionError(503,"TRAINING_OWNER_PROTOCOL_INVALID") from exc
    require(isinstance(value,dict),"TRAINING_OWNER_PROTOCOL_INVALID",503)
    return value

def write_message(stream,value):
    raw=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n"
    require(len(raw)<=LIMIT,"TRAINING_OWNER_PROTOCOL_INVALID",503)
    stream.write(raw);stream.flush()

def private_directory(path,uid):
    s=Path(path).lstat()
    require(stat.S_ISDIR(s.st_mode) and s.st_uid==uid and not s.st_mode&0o077,
            "TRAINING_OWNER_DIRECTORY_INVALID",503)

class OwnerClient:
    def __init__(self,folder,uid):
        self.path=Path(folder)/SOCKET_NAME
        self.uid=uid

    def call(self,body,*,timeout=10):
        try:
            st=self.path.lstat()
            require(stat.S_ISSOCK(st.st_mode) and st.st_uid==self.uid and not st.st_mode&0o077,
                    "TRAINING_OWNER_SOCKET_INVALID",503)
            with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
                sock.settimeout(timeout)
                sock.connect(str(self.path))
                require(peer_uid(sock)==self.uid,"TRAINING_OWNER_PEER_INVALID",503)
                with sock.makefile("rwb") as stream:
                    write_message(stream,body);result=read_message(stream)
            if set(result)=={"status","error"}:
                code=result["error"];status=result["status"]
                require(isinstance(code,str) and identifier(code) and type(status) is int and 400<=status<=599,
                        "TRAINING_OWNER_PROTOCOL_INVALID",503)
                raise AdmissionError(status,code)
            require(set(result)=={"result"},"TRAINING_OWNER_PROTOCOL_INVALID",503)
            return result["result"]
        except (OSError,ValueError,TypeError) as exc:
            raise AdmissionError(503,"TRAINING_OWNER_UNAVAILABLE") from exc

    def read(self,action,model,request):
        return self.call({"op":"authorize","action":action,"model":model,"request":request})

    def dispatch(self,approved):
        return self.call({"op":"dispatch","approved":approved})

    def prepare_next_replay(self):
        return self.call({"op":"prepare_next_replay"},timeout=900)

    def start_practice(self,request):
        return self.call({"op":"practice_start","request":request})

    def practice_status(self,request):
        return self.call({"op":"practice_status","request":request})

    def qualify_decision(self,request_json):
        # Keep raw JSON: the existing RPC's sorted keys must not change the
        # trained choice-label order.
        return self.call({"op":"decision_qualify","request_json":request_json},timeout=300)

    def read_consumption(self,binding):
        """Read only from the existing private authenticated owner socket."""
        return self.call({"op":"read_consumption","binding":binding})

def prepare_shared_training_state(folder,uid):
    """Tighten only the existing dedicated Gate volume, not arbitrary paths.

    Keep the existing inode/lock and private 0600 intent/journal protocol.
    The Gate, owner and worker must use the same effective UID.
    No backend socket, model or venv permission is modified.
    """
    require(uid==os.geteuid(),"TRAINING_SHARED_STATE_UID_MISMATCH",503)
    folder=Path(folder)
    fd=os.open(folder,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        st=os.fstat(fd)
        require(st.st_uid==uid,"TRAINING_OWNER_DIRECTORY_INVALID",503)
        mode=stat.S_IMODE(st.st_mode)
        if mode==0o700:
            return
        require(mode==0o755 and folder==Path("/run/ai-core") and os.path.ismount(folder),
                "TRAINING_OWNER_DIRECTORY_INVALID",503)
        # The prior Gate creates this exact lock. Do not initialize a second one.
        lockfd=os.open("model-resource-v1.lock",os.O_RDWR|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=fd)
        try:
            lock=os.fstat(lockfd)
            require(stat.S_ISREG(lock.st_mode) and lock.st_uid==uid and
                    stat.S_IMODE(lock.st_mode)==0o600 and lock.st_nlink==1,
                    "MODEL_RESOURCE_LOCK_INVALID",503)
            os.fchmod(fd,0o700)
            require(stat.S_IMODE(os.fstat(fd).st_mode)==0o700,
                    "TRAINING_OWNER_DIRECTORY_INVALID",503)
        finally:
            os.close(lockfd)
    finally:
        os.close(fd)


def connect_training_owner(folder,uid_setting,*,prepare_training=None):
    # Unconfigured Gate still serves ordinary inference, and mutations 503.
    if uid_setting is None or uid_setting=="":return None
    require(isinstance(uid_setting,str) and uid_setting.isascii() and uid_setting.isdecimal()
            and len(uid_setting)<=10 and int(uid_setting)<=2**32-2,
            "TRAINING_OWNER_UID_INVALID",503)
    uid=int(uid_setting)
    # Control intents and writer journals are deliberately owner-only (0600).
    # A different effective UID cannot share that authority safely.
    require(uid==os.geteuid(),"TRAINING_SHARED_STATE_UID_MISMATCH",503)
    prepare_shared_training_state(folder,uid)
    client=OwnerClient(folder,uid)
    return TrainingControl(folder,client.read,client.dispatch,prepare_training=prepare_training,
                           prepare_next_replay=client.prepare_next_replay,decision_qualify=client.qualify_decision)

class PrivateApprovalReader:
    """Read owner-provisioned immutable approval files, never caller JSON.
    The existing owner must create these after real packet/rights admission.
    This class does not issue approvals or import a dataset.
    """
    def __init__(self,folder,*,check_model=None):
        self.folder=Path(folder)
        private_directory(self.folder,os.geteuid())
        require(check_model is None or callable(check_model),"TRAINING_MODEL_CHECK_INVALID",503)
        self.check_model=check_model

    def __call__(self,action,model,request):
        if not isinstance(request,dict) or not identifier(request.get("request_id")):return None
        private_directory(self.folder,os.geteuid())
        if read_intent(self.folder/(request["request_id"]+".prelease-failed.json")) is not None:
            return None
        approved=read_intent(self.folder/(request["request_id"]+".json"))
        fields=REQUEST_FIELDS|({"writer_id"} if action=="stop" else set())
        if (not isinstance(approved,dict) or set(request)!=fields or
            set(approved)!=fields|{"action","model","binding_sha256","expires_at"} or
            approved.get("action")!=action or approved.get("model")!=model or
            any(approved.get(k)!=v for k,v in request.items()) or
            not sha(approved.get("binding_sha256")) or type(approved.get("expires_at")) is not int or
            approved["expires_at"]<=int(time.time())):return None
        if self.check_model is not None and action in ("start","recovery"):
            self.check_model(model)
        return approved

class ProcessDispatcher:
    """Launch a fixed, locally configured worker, not an HTTP-supplied command.
    The worker itself consumes the Gate dispatch reservation before lease/model
    acquisition. ACK is process spawn evidence only, never a training result.
    """
    def __init__(self,folder,argv_prefix,*,cwd,env,worker_identity=None):
        require(isinstance(argv_prefix,(tuple,list)) and len(argv_prefix)>=2 and
                all(isinstance(x,str) and x for x in argv_prefix) and Path(argv_prefix[0]).is_absolute(),
                "TRAINING_OWNER_WORKER_CONFIG_INVALID",503)
        self.folder=Path(folder)
        self.argv=tuple(argv_prefix)
        self.cwd=Path(cwd)
        self.env=dict(env)
        self.children={}
        self.worker_identity=worker_identity

    def __call__(self,approved):
        if self.worker_identity is not None:
            script,expected=self.worker_identity
            st=Path(script).lstat()
            require(stat.S_ISREG(st.st_mode) and st.st_uid==os.geteuid() and not st.st_mode&0o022 and
                    sha(expected) and hashlib.sha256(Path(script).read_bytes()).hexdigest()==expected,
                    "TRAINING_OWNER_WORKER_HASH_MISMATCH",503)
        g=approved["expected_generation"]
        path=self.folder/("training-owner-launch-%d.json"%g)
        intent={"schema":"gace.ai-core.owner-launch/v1","approved_digest":digest(approved),
                "request_id":approved["request_id"],"state":"RESERVED"}
        reserve_intent(path,intent)
        # No shell. No request-controlled argv other than the already validated
        # numeric generation identifying the durable Gate intent.
        argv=[*self.argv,"--generation",str(g)]
        logfd=os.open(self.folder/("training-owner-worker-%d.log"%g),
                      os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
        with os.fdopen(logfd,"wb") as log:
            proc=subprocess.Popen(argv,cwd=self.cwd,env=self.env,stdin=subprocess.DEVNULL,
                                  stdout=log,stderr=subprocess.STDOUT,close_fds=True)
        self.children[proc.pid]=proc
        try:
            fields=Path("/proc/%d/stat"%proc.pid).read_text().rsplit(")",1)[1].split()
            start_ticks=int(fields[19])
            require(proc.poll() is None and start_ticks>0,"TRAINING_OWNER_WORKER_EXITED",503)
        except (OSError,ValueError,IndexError) as exc:
            raise AdmissionError(503,"TRAINING_OWNER_DISPATCH_OUTCOME_UNKNOWN") from exc
        evidence={**intent,"state":"SPAWNED","pid":proc.pid,"start_ticks":start_ticks,
                  "argv_sha256":digest(argv),"worker_source_sha256":None if self.worker_identity is None else self.worker_identity[1]}
        # Preserve separate immutable evidence, not a replacement reservation.
        reserve_intent(self.folder/("training-owner-spawn-%d.json"%g),evidence)
        return {"request_id":approved["request_id"],"worker_id":"pid-%d-%d"%(proc.pid,start_ticks),
                "evidence_sha256":digest(evidence)}

    def reap(self):
        for pid,proc in list(self.children.items()):
            if proc.poll() is not None:self.children.pop(pid)

def owner_server(folder,allowed_gate_uid,read_approved,dispatch_worker,*,read_consumption=None,kb_session=None,completed_reconciler=None,prepare_next_replay=None,practice_execution=None,native_education=None,decision_prelease_reconciler=None,decision_qualify=None):
    """Owner process entrypoint. Caller must compose a real worker/rights
    authority, not infer approval from local file names. No implicit launch.
    """
    folder=Path(folder)
    private_directory(folder,os.geteuid())
    require(type(allowed_gate_uid) is int and callable(read_approved) and callable(dispatch_worker),
            "TRAINING_CONTROL_OWNER_NOT_CONNECTED",503)
    require(read_consumption is None or callable(read_consumption),"TRAINING_CONSUMPTION_OWNER_INVALID",503)
    require(prepare_next_replay is None or callable(prepare_next_replay),"TRAINING_PREPARE_INVALID",503)
    path=folder/SOCKET_NAME
    require(not path.exists() and not path.is_symlink(),"TRAINING_OWNER_SOCKET_ALREADY_EXISTS",409)
    operation_lock=threading.RLock()
    if __package__:
        from .training_kb_transport import SCHEMA as KB_SCHEMA,write_frame
    else:
        from training_kb_transport import SCHEMA as KB_SCHEMA,write_frame
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.request.settimeout(10)
            locked=False
            try:
                require(peer_uid(self.request)==allowed_gate_uid,"TRAINING_OWNER_PEER_INVALID",403)
                body=read_message(self.rfile)
                if body.get("op")=="kb_session":
                    require(kb_session is not None and body=={"op":"kb_session","schema":KB_SCHEMA},
                            "TRAINING_KB_SESSION_NOT_CONFIGURED",503)
                    kb_session.attach(self.request,self.rfile,self.wfile)
                    return
                if body.get("op")=="kb_call":
                    require(kb_session is not None and set(body)=={"op","operation","args"},
                            "TRAINING_KB_SESSION_NOT_CONFIGURED",503)
                    self.request.settimeout(130)
                    operation,args=body["operation"],body["args"]
                    if operation=="record_kb_consumption":
                        require(isinstance(args,list) and len(args)==1 and isinstance(args[0],dict),
                                "TRAINING_KB_OPERATION_INVALID",422)
                        require(read_consumption is not None,
                                "TRAINING_CONSUMPTION_OWNER_NOT_CONNECTED",503)
                        receipt=read_consumption(args[0])
                        require(isinstance(receipt,dict) and receipt.get("stage")=="TRAINED"
                                and receipt.get("binding")==args[0],
                                "TRAINING_CONSUMPTION_NOT_VERIFIED",409)
                        args=[args[0],receipt]
                    value=kb_session.invoke(operation,args)
                    write_frame(self.wfile,{"result":value})
                    return
                if body.get("op")=="decision_qualify":
                    require(decision_qualify is not None,"DECISION_OWNER_NOT_CONFIGURED",503)
                    require(set(body)=={"op","request_json"} and isinstance(body["request_json"],str),
                            "DECISION_OWNER_PROTOCOL_INVALID",422)
                    self.request.settimeout(300)
                    result=decision_qualify(json.loads(body["request_json"]))
                    write_message(self.wfile,{"result":result})
                    return
                # Preserve the previous single-threaded authorization/dispatch
                # ordering even while a KB SSH session remains connected.
                operation_lock.acquire()
                locked=True
                if body.get("op")=="prepare_next_replay":
                    require(body=={"op":"prepare_next_replay"},"TRAINING_OWNER_PROTOCOL_INVALID",422)
                    if prepare_next_replay is None:
                        result={"state":"DISABLED"}
                    else:
                        self.request.settimeout(900)
                        result=prepare_next_replay()
                elif body.get("op") in ("practice_start","practice_status"):
                    require(set(body)=={"op","request"},"TRAINING_OWNER_PROTOCOL_INVALID",422)
                    require(practice_execution is not None,"TRAINING_PRACTICE_OWNER_NOT_CONNECTED",503)
                    result=(practice_execution.start(body["request"]) if body["op"]=="practice_start"
                            else practice_execution.status(body["request"]))
                elif body.get("op")=="authorize":
                    require(set(body)=={"op","action","model","request"},"TRAINING_OWNER_PROTOCOL_INVALID",422)
                    result=read_approved(body["action"],body["model"],body["request"])
                elif body.get("op")=="dispatch":
                    require(set(body)=={"op","approved"} and isinstance(body["approved"],dict),
                            "TRAINING_OWNER_PROTOCOL_INVALID",422)
                    a=body["approved"]
                    require(a.get("action") in ("start","recovery") and a.get("model") in ("qwen35","coder")
                            and type(a.get("expected_generation")) is int and a["expected_generation"]>=0
                            and all(k in a for k in REQUEST_FIELDS),"TRAINING_OWNER_PROTOCOL_INVALID",422)
                    request={k:a[k] for k in REQUEST_FIELDS}
                    require(read_approved(a["action"],a["model"],request)==a,
                            "TRAINING_CONTROL_ACTION_NOT_AUTHORIZED",403)
                    verify_dispatch(folder,request_id=a["request_id"],packet_digest=a["packet_digest"],
                        run_id=a["run_id"],model=a["model"],binding_sha256=a["binding_sha256"],
                        previous_generation=a["expected_generation"],recover=a["action"]=="recovery")
                    result=dispatch_worker(a)
                elif body.get("op")=="read_consumption":
                    require(set(body)=={"op","binding"} and isinstance(body["binding"],dict),
                            "TRAINING_OWNER_PROTOCOL_INVALID",422)
                    require(read_consumption is not None,"TRAINING_CONSUMPTION_OWNER_NOT_CONNECTED",503)
                    b=body["binding"]
                    require(set(b)=={"run_id","model","checkpoint_revision","dataset_version","manifest_sha256","artifact_sha256"} and
                            identifier(b["run_id"]) and identifier(b["dataset_version"]) and
                            isinstance(b["checkpoint_revision"],str) and 0<len(b["checkpoint_revision"])<=256 and
                            b["model"] in ("Qwen/Qwen3.5-4B","Qwen/Qwen2.5-Coder-7B-Instruct") and
                            sha(b["manifest_sha256"]) and sha(b["artifact_sha256"]),
                            "TRAINING_CONSUMPTION_BINDING_REQUIRED",422)
                    result=read_consumption(b)
                else:raise AdmissionError(422,"TRAINING_OWNER_PROTOCOL_INVALID")
                write_message(self.wfile,{"result":result})
            except AdmissionError as exc:
                write_message(self.wfile,{"status":exc.status,"error":exc.code})
            except (OSError,ValueError,TypeError,KeyError):
                write_message(self.wfile,{"status":503,"error":"TRAINING_OWNER_OUTCOME_UNKNOWN"})
            finally:
                if locked:operation_lock.release()
    # Private directory + mode 0600 + peer UID. No stale socket unlink.
    class OwnerUnixServer(socketserver.ThreadingMixIn,socketserver.UnixStreamServer):
        daemon_threads=True
        block_on_close=False
        bound_inode=None
        next_prelease_poll=0
        def service_actions(self):
            if operation_lock.acquire(blocking=False):
                try:
                    reap=getattr(dispatch_worker,"reap",None)
                    if callable(reap):reap()
                    # Never race the live worker's own final receipt handoff.
                    # The maintenance thread is bounded and does not block RPC.
                    if not getattr(dispatch_worker,"children",{}):
                        if decision_prelease_reconciler is not None and time.monotonic()>=self.next_prelease_poll:
                            self.next_prelease_poll=time.monotonic()+30
                            try:
                                receipt=decision_prelease_reconciler()
                                if receipt is not None:
                                    print(json.dumps({"status":"DECISION_PRELEASE_RETIRED","receipt":receipt}),flush=True)
                            except Exception as exc:
                                print(json.dumps({"status":"DECISION_PRELEASE_PENDING","error":getattr(exc,"code",type(exc).__name__)}),flush=True)
                        if completed_reconciler is not None:completed_reconciler.poll()
                        if native_education is not None:native_education.poll()
                finally:operation_lock.release()
        def server_close(self):
            super().server_close()
            if self.bound_inode is not None:
                try:
                    st=path.lstat()
                    if stat.S_ISSOCK(st.st_mode) and (st.st_dev,st.st_ino)==self.bound_inode:
                        path.unlink()
                except FileNotFoundError:pass
    server=OwnerUnixServer(str(path),Handler,bind_and_activate=False)
    try:
        server.server_bind()
        st=path.lstat();server.bound_inode=(st.st_dev,st.st_ino)
        os.chmod(path,0o600)
        server.server_activate()
        return server
    except BaseException:
        server.server_close()
        raise

def execute_formal_worker(folder,generation,*,read_job,read_authorized_verified_batch,read_dev_holdout,teacher_only=False):
    """Actual SFT entry, called ONLY by the already authenticated host owner.
    All three functions must come from existing trusted owners. No raw JSONL
    fallback, no acceptance/FINAL holdout supplied to the trainer.
    """
    if __package__:
        from .training_control import dispatch_path
        from .run_teacher_sft_v1 import main,INITIAL_SFT_PARAMS
    else:
        from training_control import dispatch_path
        from run_teacher_sft_v1 import main,INITIAL_SFT_PARAMS
    require(all(callable(x) for x in (read_job,read_authorized_verified_batch,read_dev_holdout)),
            "TRAINING_FORMAL_OWNER_NOT_CONNECTED",503)
    a=read_intent(dispatch_path(folder,generation))
    require(isinstance(a,dict) and a.get("model") in ("qwen35","coder") and a.get("action") in ("start","recovery"),
            "TRAINING_CONTROL_APPROVED_DISPATCH_REQUIRED",403)
    verify_dispatch(folder,request_id=a["request_id"],packet_digest=a["packet_digest"],run_id=a["run_id"],
        model=a["model"],binding_sha256=a["binding_sha256"],previous_generation=generation,recover=a["action"]=="recovery")
    job=read_job(a["packet_digest"])
    from runtime.training_job import valid_job_fields
    from runtime.training_writer import native_generation_run
    native_dynamic=(isinstance(job,dict) and "memory_reservation_bytes" not in job and
                    a["model"]=="qwen35" and a["run_id"]==job.get("dataset_version") and
                    native_generation_run(a["run_id"]) and isinstance(job.get("params"),dict)
                    and "objective" not in job["params"])
    decision=isinstance(job,dict) and isinstance(job.get("params"),dict) and job["params"].get("objective")=="decision-v1"
    require(valid_job_fields(job) and job["packet_digest"]==a["packet_digest"] and
            job["binding_sha256"]==a["binding_sha256"] and
            all(sha(job[k]) for k in ("dataset_digest","dev_holdout_digest","checkpoint_manifest_sha256","rights_receipt_sha256")) and
            ((decision and "memory_reservation_bytes" not in job) or native_dynamic or
             (type(job.get("memory_reservation_bytes")) is int and job["memory_reservation_bytes"]>0)),
            "TRAINING_FORMAL_PACKET_NOT_ADMITTED",403)
    if __package__:
        from .training_job import validate_sft_params
    else:
        from training_job import validate_sft_params
    if isinstance(job["params"],dict) and job["params"].get("objective")=="decision-v1":
        from runtime.decision_job import execute
        return execute(folder,generation,dispatch=a,job=job,read_job=read_job,
            read_authorized_verified_batch=read_authorized_verified_batch,read_dev_holdout=read_dev_holdout)
    validate_sft_params(folder,a["model"],job["params"],direct=job["dataset_version"].startswith(("direct-native-","native-education-")),**({"education":True} if job["dataset_version"].startswith("native-education-") else {}))
    # The existing owner is authoritative. Bind the *current* grant to the
    # immutable approved job each time the trainer reads data, including its
    # second read immediately before optimization. Never trust a bare list or
    # a caller-provided boolean as evidence of current rights.
    snapshot=json.loads(json.dumps(job,sort_keys=True,allow_nan=False))
    def revalidate_job():
        live=read_job(a["packet_digest"])
        require(live==snapshot,"TRAINING_FORMAL_PACKET_OR_RIGHTS_CHANGED",403)
        return json.loads(json.dumps(snapshot,sort_keys=True,allow_nan=False))
    def bound_batch(version):
        require(version==snapshot["dataset_version"],"TRAINING_FORMAL_DATASET_VERSION_CHANGED",403)
        current=revalidate_job()
        batch=read_authorized_verified_batch(current)
        fields={"dataset_version","dataset_digest","rights_receipt_sha256","rows"}
        require(isinstance(batch,dict) and set(batch) in (fields,fields|{"retained_replay_asset_ids"}) and
            batch["dataset_version"]==current["dataset_version"] and
            batch["dataset_digest"]==current["dataset_digest"] and
            batch["rights_receipt_sha256"]==current["rights_receipt_sha256"] and
            isinstance(batch["rows"],list) and bool(batch["rows"]),
            "TRAINING_FORMAL_BATCH_RIGHTS_BINDING_MISMATCH",403)
        if teacher_only:
            if __package__:
                from .training_job import require_teacher_derived_rows
            else:
                from training_job import require_teacher_derived_rows
            require_teacher_derived_rows(batch["rows"],batch.get("retained_replay_asset_ids"))
        revalidate_job()
        return batch["rows"]
    # KB creates and verifies its immutable formal snapshot when supplying
    # the batch. The independent DEV reader requires that exact snapshot.
    # Consume the first validated batch once; keep the fresh pre-optimizer
    # owner read in the existing trainer unchanged.
    first_rows=json.loads(json.dumps(bound_batch(snapshot["dataset_version"]),allow_nan=False))
    dev=read_dev_holdout(snapshot["dataset_version"],snapshot["dev_holdout_digest"])
    require(isinstance(dev,list) and bool(dev),"TRAINING_DEV_HOLDOUT_NOT_ADMITTED",403)
    revalidate_job()
    def trainer_batch(version):
        nonlocal first_rows
        require(version==snapshot["dataset_version"],"TRAINING_FORMAL_DATASET_VERSION_CHANGED",403)
        revalidate_job()
        if first_rows is not None:
            rows=first_rows
            first_rows=None
            return rows
        return bound_batch(version)
    return main(read_authorized_verified_batch=trainer_batch,holdout_rows=dev,
        owner_run_id=a["run_id"],memory_reservation_bytes=job.get("memory_reservation_bytes"),recover=a["action"]=="recovery",
        dataset_version=job["dataset_version"],expected_dataset_digest=job["dataset_digest"],
        expected_holdout_digest=job["dev_holdout_digest"],expected_checkpoint_manifest_sha256=job["checkpoint_manifest_sha256"],
        expected_previous_generation=generation,dispatch_request_id=a["request_id"],dispatch_packet_digest=a["packet_digest"],
        owner_gate_state_dir=folder,**({"model_key":"coder"} if a["model"]=="coder" else {}),
        **({"approved_params":job["params"]} if job["params"]!=INITIAL_SFT_PARAMS else {}))


def preflight_model_assets(model):
    """Read only the selected model's actual mounted checkpoint assets.
    Called before a formal dispatch can drain inference. Full manifest/hash
    validation remains in the existing trainer before optimizer allocation.
    """
    if __package__:
        from . import run_teacher_sft_v1 as trainer
    else:
        import run_teacher_sft_v1 as trainer
    require(model in ("qwen35","coder"),"TRAINING_MODEL_INVALID",422)
    base=trainer.BASE if model=="qwen35" else trainer.CODER_BASE
    try:
        shards=sorted(base.glob("*.safetensors"))
        require(base.is_dir() and not base.is_symlink() and bool(shards),
                "TRAINING_MODEL_CHECKPOINT_UNAVAILABLE",503)
        for p in [base/"config.json",base.with_name(base.name+".manifest.json"),*shards]:
            require(p.is_file() and not p.is_symlink(),"TRAINING_MODEL_CHECKPOINT_UNAVAILABLE",503)
            with p.open("rb") as stream:
                require(bool(stream.read(1)),"TRAINING_MODEL_CHECKPOINT_UNAVAILABLE",503)
    except OSError as exc:
        raise AdmissionError(503,"TRAINING_MODEL_CHECKPOINT_UNAVAILABLE") from exc


def preflight_formal_owner(folder,gate_uid):
    """Verify actual Gate identity and reuse existing model/training environment.
    No lease grant, model load, optimizer or authority creation.
    """
    import sys
    if __package__:
        from . import model_gate,run_teacher_sft_v1 as trainer
        from .training_writer import resource_snapshot,live_status
    else:
        import model_gate,run_teacher_sft_v1 as trainer
        from training_writer import resource_snapshot,live_status
    require(gate_uid==os.geteuid(),"TRAINING_SHARED_STATE_UID_MISMATCH",503)
    private_directory(folder,gate_uid)
    resource_snapshot()
    key=os.environ.get("AI_CORE_API_KEY","")
    with model_gate.model_resource_lock(folder) as fd:
        observed=live_status(model_gate.load_policy(model_gate.DEFAULT_POLICY)["models"]["qwen35"]["gate_port"],key)
        st=os.fstat(fd)
        require(observed.get("owner_configured") is True and observed.get("schema")==1 and
                observed.get("source_sha256")==hashlib.sha256(Path(model_gate.__file__).read_bytes()).hexdigest() and
                (observed.get("lock_device"),observed.get("lock_inode"))==(st.st_dev,st.st_ino),
                "TRAINING_GATE_IDENTITY_MISMATCH",503)
    require(trainer.RUNS.is_dir() and not trainer.RUNS.is_symlink() and
            os.access(trainer.RUNS,os.W_OK|os.X_OK),"TRAINING_OUTPUT_ROOT_UNAVAILABLE",503)
    preflight_model_assets("qwen35")
    preflight_training_imports(sys.executable)


def preflight_training_imports(executable):
    # PEFT import alone can consume most of the former 30-second deadline
    # on the CPU Host. Distinguish timeouts from genuine import failures.
    # This is only a bounded library import, not a checkpoint/optimizer load.
    try:
        subprocess.run([executable,"-B","-c","import torch,transformers,peft"],
                       check=True,timeout=90,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        raise AdmissionError(503,"TRAINING_MODEL_OR_VENV_IMPORT_TIMEOUT") from exc
    except (OSError,subprocess.SubprocessError) as exc:
        raise AdmissionError(503,"TRAINING_MODEL_OR_VENV_UNAVAILABLE") from exc


def main(argv=None):
    import argparse,sys
    parser=argparse.ArgumentParser(description="AI Core existing host training owner")
    parser.add_argument("--state-dir",required=True)
    parser.add_argument("--approvals-dir",required=True)
    parser.add_argument("--gate-uid",required=True,type=int)
    parser.add_argument("--worker-script",required=True)
    parser.add_argument("--worker-sha256",required=True)
    parser.add_argument("--authority-module")
    parser.add_argument("--authority-sha256")
    args=parser.parse_args(argv)
    script=Path(args.worker_script)
    require(script.is_absolute() and not script.is_symlink() and script.is_file() and
            sha(args.worker_sha256),"TRAINING_OWNER_WORKER_CONFIG_INVALID",503)
    st=script.stat()
    require(st.st_uid==os.geteuid() and not st.st_mode&0o022 and
            hashlib.sha256(script.read_bytes()).hexdigest()==args.worker_sha256,
            "TRAINING_OWNER_WORKER_HASH_MISMATCH",503)
    folder=Path(args.state_dir)
    formal=script.name=="training_owner_worker.py"
    approvals=Path(args.approvals_dir)
    if formal and approvals==folder/"training-owner"/"approvals":
        # Provision only the existing private owner directories, never a
        # job, grant, dataset or substitute authority.
        private_directory(folder,os.geteuid())
        for directory in (approvals.parent,approvals):
            directory.mkdir(mode=0o700,exist_ok=True)
            private_directory(directory,os.geteuid())
    check_model=None
    worker_env={**os.environ,"AI_CORE_TRAINING_STATE_DIR":str(folder)}
    consumption_reader=None
    completed_reconciler=None
    if formal:
        if __package__:
            from .training_owner_worker import authority_source,configured_authority,read_completed_batch,CompletedBatchReconciler
            from .adapter_receipts import CandidateBinding,ReceiptError
        else:
            from training_owner_worker import authority_source,configured_authority,read_completed_batch,CompletedBatchReconciler
            from adapter_receipts import CandidateBinding,ReceiptError
        # The control socket must be available even before KB authority
        # provisioning. No formal start/recovery can pass without a pinned
        # real authority, and an existing stop remains available.
        if args.authority_sha256:
            authority_source(args.authority_module,args.authority_sha256)
        preflight_formal_owner(folder,args.gate_uid)
        def check_model(model):
            configured_authority(args.authority_module,args.authority_sha256)
            preflight_model_assets(model)
        def consumption_reader(binding):
            try:
                return read_completed_batch(CandidateBinding(**binding),args.authority_module,args.authority_sha256)
            except ReceiptError as exc:
                raise AdmissionError(409,"TRAINING_CONSUMPTION_NOT_VERIFIED") from exc
        if args.authority_sha256:
            completed_reconciler=CompletedBatchReconciler(folder,args.authority_module,args.authority_sha256)
        worker_env.update(AI_CORE_TRAINING_AUTHORITY_MODULE=args.authority_module or "",
                          AI_CORE_TRAINING_AUTHORITY_SHA256=args.authority_sha256 or "")
    else:
        require(args.authority_module is None and args.authority_sha256 is None,
                "TRAINING_FORMAL_WORKER_CONFIG_INVALID",503)
    reader=PrivateApprovalReader(approvals,check_model=check_model)
    dispatcher=ProcessDispatcher(folder,[sys.executable,"-B",str(script)],cwd=script.parent,
                                 env=worker_env,
                                 worker_identity=(script,args.worker_sha256))
    kb_session=None
    next_replay=None
    practice_execution=None
    native_education=None
    if formal:
        if __package__:
            from .training_kb_transport import KBSession
        else:
            from training_kb_transport import KBSession
        kb_session=KBSession()
        if args.authority_sha256:
            if __package__:
                from .training_owner_worker import StudentPracticeExecution,NativeEducationContinuation
            else:
                from training_owner_worker import StudentPracticeExecution,NativeEducationContinuation
            # Only the explicitly configured native-teacher queue is automatic.
            # Legacy teacher-free replay remains disabled.
            if __package__:
                from .training_owner_worker import prepare_next_native_training
            else:
                from training_owner_worker import prepare_next_native_training
            next_replay=lambda:prepare_next_native_training(folder,args.authority_module,
                                                           args.authority_sha256,kb_session)
            practice_execution=StudentPracticeExecution(folder,args.authority_module,args.authority_sha256)
            native_education=NativeEducationContinuation(folder,args.authority_module,args.authority_sha256,kb_session)
    decision_prelease_reconciler=None
    if formal and args.authority_sha256:
        from runtime.training_job import reconcile_automatic_decision_prelease
        decision_prelease_reconciler=lambda:reconcile_automatic_decision_prelease(folder)
    decision_qualify=None
    decision_run=os.environ.get("AI_CORE_DECISION_QUALIFICATION_RUN_ID")
    decision_manifest=os.environ.get("AI_CORE_DECISION_QUALIFICATION_MANIFEST_SHA256")
    if formal and decision_run and decision_manifest:
        require(identifier(decision_run) and decision_run.startswith("decision-") and sha(decision_manifest),
                "DECISION_QUALIFICATION_PIN_INVALID",503)
        def decision_qualify(request):
            from runtime.decision_inference import qualify_candidate_batch
            return qualify_candidate_batch(folder,os.environ["AI_CORE_API_KEY"],decision_run,decision_manifest,request)
    server=owner_server(folder,args.gate_uid,reader,dispatcher,read_consumption=consumption_reader,
                        kb_session=kb_session,completed_reconciler=completed_reconciler,prepare_next_replay=next_replay,
                        practice_execution=practice_execution,native_education=native_education,
                        decision_prelease_reconciler=decision_prelease_reconciler,decision_qualify=decision_qualify)
    # Compose's ordinary SIGTERM must close the existing Unix socket, so
    # a controlled owner restart does not leave a stale endpoint behind.
    old_term=signal.getsignal(signal.SIGTERM)
    def terminate(signum,frame):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM,terminate)
    try:server.serve_forever(poll_interval=.2)
    finally:
        server.server_close()
        signal.signal(signal.SIGTERM,old_term)
    return 0

if __name__=="__main__":raise SystemExit(main())
