"""AI Core owner-side exclusive training writer; no public mutation endpoint.

The existing Gate's shared resource lock, private state volume and authenticated
readback are mandatory. This does not grant dataset rights or select a memory
reservation. The owner supplies the verified run binding and reservation.
"""
import contextlib
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import stat
import tempfile
import time

if __package__:
    from .model_gate import AdmissionError, DEFAULT_POLICY, load_policy, model_resource_lock, training_execution_lock, scoped_lock_path
    from . import model_gate
else:
    import model_gate
    from model_gate import AdmissionError, DEFAULT_POLICY, load_policy, model_resource_lock, training_execution_lock, scoped_lock_path

GIB = 1024 ** 3
DECISION_MEMORY_MARGIN = 2 * GIB  # existing parent High/Max gap; no per-job allocation
PARENT = "/ai.slice/ai-core.slice"
LEGACY_SCHEMA = "gace.ai-core.training-writer/v1"
SCHEMA = "gace.ai-core.training-writer/v2"
MAX_JOURNAL_BYTES=4*1024*1024
HASH = re.compile(r"[0-9a-f]{64}")
IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


def require(condition, code, status=409):
    if not condition:
        raise AdmissionError(status, code)


def live_status(port, api_key):
    require(type(port) is int and 1 <= port <= 65535 and isinstance(api_key,str)
            and len(api_key) >= 16, "TRAINING_GATE_CREDENTIAL_REQUIRED", 503)
    conn = http.client.HTTPConnection("127.0.0.1",port,timeout=4)
    try:
        conn.request("GET","/internal/training/status",headers={"Authorization":"Bearer "+api_key})
        resp=conn.getresponse()
        require(resp.status == 200,"TRAINING_GATE_READBACK_DENIED",503)
        data=resp.read(16385)
        require(len(data)<=16384,"TRAINING_GATE_READBACK_TOO_LARGE",503)
        result=json.loads(data)
        require(isinstance(result,dict),"TRAINING_GATE_READBACK_INVALID",503)
        return result
    except (OSError,ValueError,http.client.HTTPException) as exc:
        raise AdmissionError(503,"TRAINING_GATE_READBACK_UNAVAILABLE") from exc
    finally:
        conn.close()


def resource_snapshot():
    # Host-side trainer must actually belong to the deployed parent, not
    # merely read a named cgroup from outside that resource boundary.
    root=Path("/sys/fs/cgroup")
    folder=root / PARENT.lstrip("/")
    try:
        unified=[l.split(":",2)[2] for l in Path("/proc/self/cgroup").read_text().splitlines()
                 if l.startswith("0::")]
        require(len(unified)==1 and (unified[0]==PARENT or unified[0].startswith(PARENT+"/")),
                "TRAINING_PROCESS_OUTSIDE_AI_CORE_CGROUP",503)
        high=int((folder/"memory.high").read_text())
        maximum=int((folder/"memory.max").read_text())
        current=int((folder/"memory.current").read_text())
        child=root / unified[0].lstrip("/")
        owner_current=int((child/"memory.current").read_text())
        owner_max_raw=(child/"memory.max").read_text().strip()
        owner_max=None if owner_max_raw=="max" else int(owner_max_raw)
        swap=int((folder/"memory.swap.current").read_text())
        quota,period=map(int,(folder/"cpu.max").read_text().split())
        events=dict(line.split() for line in (folder/"memory.events").read_text().splitlines())
        oom,kill=int(events["oom"]),int(events["oom_kill"])
    except (OSError,ValueError,KeyError,IndexError) as exc:
        raise AdmissionError(503,"TRAINING_CGROUP_READBACK_UNAVAILABLE") from exc
    require(high==34*GIB and maximum==36*GIB and period>0 and quota==6*period,
            "TRAINING_PARENT_POLICY_MISMATCH",503)
    require(min(current,swap,oom,kill)>=0,"TRAINING_CGROUP_COUNTER_INVALID",503)
    try:
        info=dict(line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
        fields=info["MemAvailable"].split()
        require(len(fields)==2 and fields[1]=="kB" and int(fields[0])>0,
                "TRAINING_HOST_MEMORY_READBACK_INVALID",503)
        available=int(fields[0])*1024
    except (OSError,ValueError,KeyError,IndexError) as exc:
        raise AdmissionError(503,"TRAINING_HOST_MEMORY_READBACK_UNAVAILABLE") from exc
    return {"high":high,"current":current,"swap":swap,"oom":oom,"oom_kill":kill,
            "host_available":available,
            **({"owner_current":owner_current,"owner_max":owner_max} if child!=folder else {})}


def native_generation_run(run_id):
    """The existing direct original and subsequent native teacher jobs only."""
    return isinstance(run_id,str) and (
        run_id.startswith("native-education-") or
        (run_id.startswith("direct-native-") and not run_id.startswith("direct-native-decision-")))


def decision_live_memory_ready(s, additional_bytes=0):
    """Check real available capacity, not a projected per-job reservation."""
    keys=("current","high","owner_current","owner_max","swap","host_available")
    return (type(additional_bytes) is int and additional_bytes>=0
            and all(type(s.get(k)) is int and s[k]>=0 for k in keys)
            and s["high"]>DECISION_MEMORY_MARGIN
            and s["owner_max"]>DECISION_MEMORY_MARGIN
            and s["swap"]==0 and s["host_available"]>=4*GIB+additional_bytes
            and s["current"]+additional_bytes+DECISION_MEMORY_MARGIN<=s["high"]
            and s["owner_current"]+additional_bytes+DECISION_MEMORY_MARGIN<=s["owner_max"])


def decision_model_load_bytes(root, dtype):
    """Estimate the next base-load stage from actual local shard sizes.

    This is a capacity check, not a reservation or a lifetime ceiling.
    BF16 loads use the complete on-disk tensor payload as a conservative
    first bound. FP32 may expand BF16 tensors by two. The verified loader
    still owns model integrity and the actual cgroup checks.
    """
    require(dtype in ("bfloat16","float32"),"DECISION_LOAD_DTYPE_INVALID",422)
    root=Path(root)
    manifest=json.loads(root.with_name(root.name+".manifest.json").read_bytes())
    names=[name for name in manifest["sha256"] if name.endswith(".safetensors")]
    require(bool(names),"DECISION_LOAD_SHARDS_MISSING",503)
    total=0
    for name in names:
        require(Path(name).name==name,"DECISION_LOAD_SHARD_INVALID",503)
        p=root/name
        st=p.lstat()
        require(stat.S_ISREG(st.st_mode) and st.st_size>0,"DECISION_LOAD_SHARD_INVALID",503)
        total+=st.st_size
    return total*(2 if dtype=="float32" else 1)


def decision_prepare_capacity(guard, live, *, additional_bytes=0, reclaim=False):
    """Use the existing exclusive target lease, never reclaim a live peer."""
    initial=resource_snapshot()
    if initial["swap"]==0 and (reclaim or not decision_live_memory_ready(initial,additional_bytes)):
        before=initial
        guard.check_gate(admission=True)
        release_inactive_model_cache(model=guard.model)
        for attempt in range(5):
            initial=resource_snapshot()
            require(initial["oom"]==before["oom"] and initial["oom_kill"]==before["oom_kill"],
                    "TRAINING_RESOURCE_BOUNDARY_CHANGED",503)
            if decision_live_memory_ready(initial,additional_bytes):break
            if attempt<4:time.sleep(1)
        guard.check_gate(admission=True)
        print(json.dumps({"status":"DECISION_MODEL_CACHE_RECLAIM",
                          "before":before["current"],"after":initial["current"],
                          "next_stage_bytes":additional_bytes}),flush=True)
    if not decision_live_memory_ready(initial,additional_bytes):
        print(json.dumps({"status":"DECISION_LIVE_HEADROOM_WAIT",
                          "next_stage_bytes":additional_bytes,
                          "current":initial["current"],"owner_current":initial.get("owner_current")}),flush=True)
        raise AdmissionError(429,"DECISION_LIVE_HEADROOM_UNAVAILABLE")
    return initial


def release_inactive_model_cache(model=None):
    """Drop only clean cache for existing read-only model files.

    With model=None the caller has drained all backends under the existing
    writer boundary. With a model key it holds that target's exclusive
    lease and has confirmed the target is not resident. Other model files
    remain untouched. Never change cgroup limits or global cache.
    """
    require(model in (None,"qwen35","coder"),"TRAINING_CACHE_MODEL_INVALID",422)
    if __package__:
        from .run_teacher_sft_v1 import BASE,CODER_BASE
    else:
        from run_teacher_sft_v1 import BASE,CODER_BASE
    paths=[]
    selected=(BASE,CODER_BASE) if model is None else ((BASE,) if model=="qwen35" else (CODER_BASE,))
    for base in selected:
        if not base.is_dir() or base.is_symlink():
            continue
        manifest=json.loads(base.with_name(base.name+".manifest.json").read_bytes())
        for name in manifest["sha256"]:
            require(isinstance(name,str) and Path(name).name==name,
                    "TRAINING_CACHE_MANIFEST_INVALID",503)
            if name.endswith(".safetensors"):
                paths.append(base/name)
    names={"qwen35":"Qwen3.5-4B-Q4_K_M.gguf","coder":"qwen2.5-coder-7b-instruct-q4_k_m.gguf"}
    paths.extend(BASE.parent/name for key,name in names.items() if model is None or key==model)
    for path in paths:
        if not path.is_file():
            continue
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
        try:
            require(stat.S_ISREG(os.fstat(fd).st_mode),
                    "TRAINING_CACHE_FILE_INVALID",503)
            os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def read_record(path):
    try:
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise AdmissionError(503,"TRAINING_WRITER_JOURNAL_UNAVAILABLE") from exc
    try:
        with os.fdopen(fd,"rb") as f:
            st=os.fstat(f.fileno())
            require(stat.S_ISREG(st.st_mode) and st.st_uid==os.geteuid() and not st.st_mode&0o077 and st.st_nlink==1,
                    "TRAINING_WRITER_JOURNAL_INVALID",503)
            raw=f.read(MAX_JOURNAL_BYTES+1)
        require(len(raw)<=MAX_JOURNAL_BYTES,"TRAINING_WRITER_JOURNAL_INVALID",503)
        d=json.loads(raw)
        fields={"schema","epoch","writer_id","run_id","model",
                "binding_sha256","gate_instance","state"}
        require(isinstance(d,dict) and (
                (set(d)==fields and d.get("schema")==LEGACY_SCHEMA) or
                (set(d) in (fields|{"generation","process_id","lock_device","lock_inode"},
                             fields|{"generation","process_id","lock_device","lock_inode","completed_runs"}) and
                 d.get("schema")==SCHEMA and type(d.get("generation")) is int and
                 d["generation"]==d.get("epoch") and all(type(d.get(k)) is int and d[k]>0
                 for k in ("process_id","lock_device","lock_inode")) )) and
                type(d["epoch"]) is int and d["epoch"]>0 and
                all(isinstance(d[k],str) and IDENT.fullmatch(d[k])
                    for k in ("writer_id","run_id","model","gate_instance")) and
                isinstance(d["binding_sha256"],str) and HASH.fullmatch(d["binding_sha256"]) and
                d["state"] in ("ACTIVE","RELEASED","FAILED","STOPPED"),
                "TRAINING_WRITER_JOURNAL_INVALID",503)
        history=d.get("completed_runs",{})
        require(isinstance(history,dict),"TRAINING_WRITER_JOURNAL_INVALID",503)
        for run,record in history.items():
            require(isinstance(run,str) and IDENT.fullmatch(run) and isinstance(record,dict) and
                set(record)=={"generation","binding_sha256","model"} and
                type(record["generation"]) is int and 0<record["generation"]<=d["epoch"] and
                isinstance(record["binding_sha256"],str) and HASH.fullmatch(record["binding_sha256"]) and
                isinstance(record["model"],str) and IDENT.fullmatch(record["model"]),
                "TRAINING_WRITER_JOURNAL_INVALID",503)
        require(d["state"]=="RELEASED" or d["run_id"] not in history,
                "TRAINING_WRITER_JOURNAL_INVALID",503)
        return d
    except (OSError,ValueError,TypeError,KeyError) as exc:
        raise AdmissionError(503,"TRAINING_WRITER_JOURNAL_INVALID") from exc


def write_record(path, record):
    fd,name=tempfile.mkstemp(prefix=".training-writer-",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            raw=json.dumps(record,sort_keys=True,separators=(",",":"))
            require(len(raw.encode("utf-8"))<=MAX_JOURNAL_BYTES,"TRAINING_WRITER_JOURNAL_CAPACITY",503)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name,path)
        directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class TrainingWriter:
    def __init__(self, folder, fd, model, api_key, reservation_bytes, scoped_fd=None):
        self.folder=Path(folder)
        self.fd=fd
        self.scoped_fd=scoped_fd
        self.model=model
        self.api_key=api_key
        self.reservation=reservation_bytes
        self.policy=load_policy(DEFAULT_POLICY)["models"]
        require(model in self.policy and model in ("qwen35","coder"),"TRAINING_MODEL_NOT_ADMITTED")
        self.port=self.policy[model]["gate_port"]
        self.source=hashlib.sha256(Path(model_gate.__file__).read_bytes()).hexdigest()
        self.path=self.folder/"training-writer-v1.json"
        self.record=None
        self.process_id=os.getpid()
        self.initial=None
        self.open=True

    def check_gate(self, *, admission=False,allow_idle_residents=False):
        d=live_status(self.port,self.api_key)
        st=os.fstat(self.fd)
        local=os.stat(self.folder/"model-resource-v1.lock",follow_symlinks=False)
        require((local.st_dev,local.st_ino)==(st.st_dev,st.st_ino),"TRAINING_RESOURCE_LOCK_REPLACED",503)
        if self.scoped_fd is not None:
            scoped=os.fstat(self.scoped_fd)
            target=os.stat(scoped_lock_path(self.folder,self.model),follow_symlinks=False)
            require((target.st_dev,target.st_ino)==(scoped.st_dev,scoped.st_ino),
                    "TRAINING_RESOURCE_LOCK_REPLACED",503)
        require(d.get("schema")==1 and d.get("source_sha256")==self.source and
                type(d.get("lock_device")) is int and type(d.get("lock_inode")) is int and
                (d["lock_device"],d["lock_inode"])==(st.st_dev,st.st_ino) and
                isinstance(d.get("instance"),str) and IDENT.fullmatch(d["instance"]),
                "TRAINING_GATE_IDENTITY_MISMATCH",503)
        counts=d.get("active")
        residents=d.get("resident")
        other=d.get("coexecution_model")
        allowed=({other} if self.scoped_fd is not None
                 and other in self.policy and other!=self.model else set())
        require(isinstance(residents,list) and all(isinstance(m,str) and m in self.policy for m in residents)
                and len(residents)==len(set(residents)) and (allow_idle_residents or set(residents)<=allowed),
                "TRAINING_GATE_NOT_DRAINED",429)
        require(isinstance(counts,dict) and set(counts)==set(self.policy) and
                all(type(n) is int and n>=0 and (m in allowed or n==0) for m,n in counts.items()) and
                d.get("handoff") is False and isinstance(d.get("pending"),list) and
                set(d["pending"])<=(set() if admission else allowed) and isinstance(d.get("transitioning"),list) and
                set(d["transitioning"])<=(set() if admission else allowed),
                "TRAINING_GATE_NOT_DRAINED",429)
        if admission:
            queued=d.get("queued")
            by_model=d.get("queued_by_model")
            require(type(queued) is int and queued>=0 and
                    (queued==0 or (self.scoped_fd is not None and isinstance(by_model,dict)
                     and set(by_model)==set(self.policy) and
                     all(type(n) is int and n>=0 and (m in allowed or n==0) for m,n in by_model.items())
                     and sum(by_model.values())==queued)),
                    "TRAINING_INFERENCE_WAITERS_PRESENT",429)
        if self.record is not None:
            require(d["instance"]==self.record["gate_instance"],"TRAINING_GATE_EPOCH_CHANGED",503)
        return d

    def assert_current(self, writer_id, epoch):
        require(self.open and os.getpid()==self.process_id and self.record is not None and
                self.record.get("generation")==epoch and self.record.get("process_id")==self.process_id and
                writer_id==self.record["writer_id"] and type(epoch) is int and
                epoch==self.record["epoch"] and read_record(self.path)==self.record,
                "TRAINING_STALE_WRITER",503)
        self.check_gate()
        if __package__:
            from .training_control import stop_requested
        else:
            from training_control import stop_requested
        require(not stop_requested(self.folder,self.record),"TRAINING_STOP_REQUESTED",409)
        s=resource_snapshot()
        require(s["current"]<=s["high"] and s["swap"]==0 and
                s["oom"]==self.initial["oom"] and s["oom_kill"]==self.initial["oom_kill"],
                "TRAINING_RESOURCE_BOUNDARY_CHANGED",503)
        return True

    def checkpoint_state(self, root):
        self.assert_current(self.record["writer_id"],self.record["epoch"])
        return {"root":root,"writer_id":self.record["writer_id"],"epoch":self.record["epoch"],
                "assert_current":self.assert_current}


@contextlib.contextmanager
def acquire_training_writer(*, gate_state_dir, model, api_key, run_id, binding_sha256,
                            reservation_bytes, recover=False, expected_previous_generation=None, load_bytes=0):
    require(isinstance(run_id,str) and IDENT.fullmatch(run_id) and
            isinstance(binding_sha256,str) and HASH.fullmatch(binding_sha256) and
            (type(reservation_bytes) is int and 0<reservation_bytes<34*GIB
             or (reservation_bytes is None and model=="qwen35" and
                 (run_id.startswith("decision-") or (native_generation_run(run_id) and load_bytes>0)))) and
            type(load_bytes) is int and load_bytes>=0 and
            type(recover) is bool and (expected_previous_generation is None or
                type(expected_previous_generation) is int and expected_previous_generation>=0),
            "TRAINING_OWNER_BINDING_INVALID",422)
    with training_execution_lock(gate_state_dir,model) as (fd, scoped_fd):
        w=TrainingWriter(gate_state_dir,fd,model,api_key,reservation_bytes,scoped_fd=scoped_fd)
        live=w.check_gate(admission=True)
        w.initial=resource_snapshot()
        if reservation_bytes is None:
            try:
                w.initial=decision_prepare_capacity(w,live,additional_bytes=load_bytes,reclaim=recover)
            except AdmissionError as exc:
                if exc.code!="DECISION_LIVE_HEADROOM_UNAVAILABLE":raise
                # Retain the established prelease failure contract for old
                # immutable dispatch receipts; the decision is live capacity.
                raise AdmissionError(429,"TRAINING_MEMORY_RESERVATION_DENIED") from exc
        else:
            if (not live["resident"] and w.initial["swap"]==0 and
                    w.initial["current"]+reservation_bytes>w.initial["high"]):
                # The Gate has drained resident models while reserving this job.
                # Reclaim cached model files here, inside the same writer lock,
                # not before dispatch when inference can legitimately reload.
                before=w.initial
                release_inactive_model_cache()
                for attempt in range(5):
                    w.initial=resource_snapshot()
                    require(w.initial["oom"]==before["oom"] and w.initial["oom_kill"]==before["oom_kill"],
                            "TRAINING_RESOURCE_BOUNDARY_CHANGED",503)
                    if w.initial["current"]+reservation_bytes<=w.initial["high"]:
                        break
                    if attempt<4:time.sleep(1)
                w.check_gate(admission=True)
                print(json.dumps({"status":"MODEL_CACHE_RECLAIM","before":before["current"],
                                  "after":w.initial["current"],"reservation":reservation_bytes},
                                 sort_keys=True),flush=True)
            require(w.initial["current"]+reservation_bytes<=w.initial["high"] and
                    w.initial["swap"]==0,"TRAINING_MEMORY_RESERVATION_DENIED",429)
            require(type(w.initial.get("host_available")) is int and
                    w.initial["host_available"]>=reservation_bytes+4*GIB,
                    "TRAINING_HOST_MEMORY_RESERVATION_DENIED",429)
        old=read_record(w.path)
        previous_generation=0 if old is None else old["epoch"]
        require(expected_previous_generation is None or expected_previous_generation==previous_generation,
                "TRAINING_PACKET_GENERATION_STALE",409)
        history={} if old is None else dict(old.get("completed_runs",{}))
        if old is not None and old["state"]=="RELEASED":
            history[old["run_id"]]={"generation":old["epoch"],"binding_sha256":old["binding_sha256"],"model":old["model"]}
        require(run_id not in history,"TRAINING_RUN_ALREADY_COMPLETED",409)
        if old is not None and old["state"] in ("ACTIVE","FAILED","STOPPED"):
            require(recover and (old["run_id"],old["model"],old["binding_sha256"])==
                    (run_id,model,binding_sha256),"TRAINING_ORPHAN_RECOVERY_REQUIRED",503)
        if old is not None and old["state"]=="RELEASED":
            require(old["run_id"]!=run_id,"TRAINING_RUN_ALREADY_COMPLETED",409)
        if old is not None and old.get("schema")==SCHEMA:
            st=os.fstat(fd)
            require((old["lock_device"],old["lock_inode"])==(st.st_dev,st.st_ino),
                    "TRAINING_RESOURCE_LOCK_REPLACED",503)
        if recover:
            require(old is not None and old["state"] in ("ACTIVE","FAILED","STOPPED") and
                    (old["run_id"],old["model"],old["binding_sha256"])==
                    (run_id,model,binding_sha256),"TRAINING_RECOVERY_BINDING_MISMATCH",503)
        generation=1 if old is None else old["epoch"]+1
        st=os.fstat(fd)
        record={"schema":SCHEMA,"epoch":generation,"generation":generation,
                "writer_id":secrets.token_hex(16),"run_id":run_id,"model":model,
                "binding_sha256":binding_sha256,"gate_instance":live["instance"],"state":"ACTIVE",
                "process_id":os.getpid(),"lock_device":st.st_dev,"lock_inode":st.st_ino,
                "completed_runs":history}
        write_record(w.path,record)
        w.record=record
        completed=False
        stopped=False
        try:
            w.assert_current(record["writer_id"],record["epoch"])
            yield w
            w.assert_current(record["writer_id"],record["epoch"])
            completed=True
        except AdmissionError as exc:
            stopped=exc.code in ("TRAINING_STOP_REQUESTED","TRAINING_DECISION_RESOURCE_PAUSE")
            raise
        finally:
            w.open=False
            # A forked child cannot release or overwrite the parent's lease.
            require(os.getpid()==w.process_id and read_record(w.path)==record,
                    "TRAINING_STALE_WRITER",503)
            final={**record,"state":"RELEASED" if completed else "STOPPED" if stopped else "FAILED"}
            if completed:
                final["completed_runs"]={**history,run_id:{"generation":generation,
                       "binding_sha256":binding_sha256,"model":model}}
            write_record(w.path,final)
