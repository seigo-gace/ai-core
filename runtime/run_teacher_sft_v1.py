"""Teacher-verified synthetic SFT. Not the one-example optimizer qualification."""
import fcntl
import hashlib
import re
import stat
import json
import os
import time
from pathlib import Path

ROOT = Path("/home/admin1/projects/ai-core")
# Resolve the same installed Source as the authenticated owner/worker.
# A direct script must not inject a different mutable Host worktree.
if __package__:
    from .qwen_distillation import DistillationError, digest, run_sft, read_verified_batch, validate_examples, MODEL, CODER_MODEL
    from .training_writer import acquire_training_writer,native_generation_run,decision_model_load_bytes
    from .training_control import verify_dispatch
else:
    from qwen_distillation import DistillationError, digest, run_sft, read_verified_batch, validate_examples, MODEL, CODER_MODEL
    from training_writer import acquire_training_writer,native_generation_run,decision_model_load_bytes
    from training_control import verify_dispatch

RUNS = ROOT / ".ai-core/runs"
BASE = ROOT / "models/Qwen3.5-4B-hf-851bf6e8"
CODER_BASE = ROOT / "models/Qwen2.5-Coder-7B-Instruct-hf-c03e6d35"
INITIAL_SFT_PARAMS={"device":"cpu","dtype":"float32","epochs":1,"max_length":2048,
                    "accumulation":4,"cpu_threads":6,"seed":42,"learning_rate":1e-4}
RUN_ID=re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}\Z")
SHA=re.compile(r"[0-9a-f]{64}\Z")


def run_paths(run_id,root=RUNS,model_key="qwen35"):
    if model_key not in ("qwen35","coder"):
        raise DistillationError("TEACHER_SFT_MODEL_INVALID")
    if not isinstance(run_id,str) or not RUN_ID.fullmatch(run_id):
        raise DistillationError("TEACHER_SFT_OWNER_RUN_BINDING_REQUIRED")
    output=Path(root)/(model_key+"-formal-"+run_id)
    return output,output.with_name(output.name+".lock")


def check_input_binding(normalized,holdout_rows,expected_dataset_digest,expected_holdout_digest):
    # Exact owner packet binding. No self-authored default holdout, no raw
    # candidate JSONL fallback. Family-level isolation remains KB owner proof.
    if not (isinstance(expected_dataset_digest,str) and SHA.fullmatch(expected_dataset_digest)
            and isinstance(expected_holdout_digest,str) and SHA.fullmatch(expected_holdout_digest)
            and digest(normalized)==expected_dataset_digest
            and digest(holdout_rows)==expected_holdout_digest):
        raise DistillationError("TEACHER_SFT_PACKET_DIGEST_MISMATCH")
    train_cases={r[0] for r in normalized}
    train_prompts={digest([m for m in r[2] if m["role"] in ("system","user")]) for r in normalized}
    direct_prompts={digest(m["content"]) for r in normalized if len(r)==4 and r[3].get("direct_original") for m in r[2] if m["role"]=="user" and isinstance(m.get("content"),str)}
    holdout_cases=set()
    holdout_prompts=set()
    for row in holdout_rows:
        if not isinstance(row,(tuple,list)) or len(row)!=3:
            raise DistillationError("TEACHER_SFT_HOLDOUT_INVALID")
        case,sha,messages=row
        if (not isinstance(case,str) or not case or not isinstance(messages,list) or len(messages)!=3
                or any(not isinstance(m,dict) or set(m)!={"role","content"} or m["role"]!=role
                       or not isinstance(m["content"],str) or not m["content"].strip()
                       for m,role in zip(messages,("system","user","assistant")))
                or sha!=digest(messages)):
            raise DistillationError("TEACHER_SFT_HOLDOUT_INVALID")
        prompt=digest(messages[:2])
        if case in train_cases or case in holdout_cases or prompt in train_prompts or prompt in holdout_prompts:
            raise DistillationError("TEACHER_SFT_HOLDOUT_LEAKAGE")
        if digest(messages[1]["content"]) in direct_prompts:
            raise DistillationError("TEACHER_SFT_HOLDOUT_LEAKED")
        holdout_cases.add(case);holdout_prompts.add(prompt)
    return expected_dataset_digest


def main(*, read_authorized_verified_batch=None, holdout_rows=None,
         owner_run_id=None, memory_reservation_bytes=None, recover=False,
         dataset_version=None, expected_dataset_digest=None, expected_holdout_digest=None,
         expected_checkpoint_manifest_sha256=None, expected_previous_generation=None,
         dispatch_request_id=None, dispatch_packet_digest=None, owner_gate_state_dir=None,model_key="qwen35",approved_params=None):
    # Owner-side entrypoint only. Never load the historical raw JSONL or
    # accept a caller-created checkpoint fence. The rights reader and
    # independent holdout must be composed by the existing owners.
    if not callable(read_authorized_verified_batch):
        raise DistillationError("TEACHER_SFT_AUTHORIZED_READER_REQUIRED")
    if not holdout_rows:
        raise DistillationError("TEACHER_SFT_INDEPENDENT_HOLDOUT_REQUIRED")
    native_dynamic=(memory_reservation_bytes is None and model_key=="qwen35"
                    and dataset_version==owner_run_id and native_generation_run(owner_run_id))
    if (not isinstance(owner_run_id,str) or not owner_run_id or
            (not native_dynamic and (type(memory_reservation_bytes) is not int or memory_reservation_bytes<=0))
            or type(recover) is not bool):
        raise DistillationError("TEACHER_SFT_OWNER_RUN_BINDING_REQUIRED")
    output,lock_path=run_paths(owner_run_id,model_key=model_key)
    model_id,base=(MODEL,BASE) if model_key=="qwen35" else (CODER_MODEL,CODER_BASE)
    gate_key = os.environ.get("AI_CORE_API_KEY","")
    if len(gate_key)<16:
        raise DistillationError("TEACHER_SFT_GATE_CREDENTIAL_REQUIRED")
    if (not isinstance(dataset_version,str) or not dataset_version.strip()
            or not isinstance(expected_checkpoint_manifest_sha256,str)
            or not SHA.fullmatch(expected_checkpoint_manifest_sha256)
            or type(expected_previous_generation) is not int or expected_previous_generation<0):
        raise DistillationError("TEACHER_SFT_APPROVED_PACKET_REQUIRED")
    if not (isinstance(dispatch_request_id,str) and RUN_ID.fullmatch(dispatch_request_id) and
            isinstance(dispatch_packet_digest,str) and SHA.fullmatch(dispatch_packet_digest)):
        raise DistillationError("TEACHER_SFT_APPROVED_DISPATCH_REQUIRED")
    version=dataset_version
    # This reads the existing owner-validated dataset, not a user-uploaded
    # declaration of permission. Bind the exact validated batch before
    # allocating the model resources, then re-read it immediately at SFT.
    normalized=read_verified_batch(read_authorized_verified_batch,version,model_id)
    dataset_digest=check_input_binding(normalized,holdout_rows,expected_dataset_digest,expected_holdout_digest)
    manifest_bytes=base.with_name(base.name+".manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest()!=expected_checkpoint_manifest_sha256:
        raise DistillationError("TEACHER_SFT_BASE_MANIFEST_CHANGED")
    manifest=json.loads(manifest_bytes)
    params=dict(INITIAL_SFT_PARAMS if approved_params is None else approved_params)
    binding=digest({"model":model_id.split("/",1)[1],"dataset_version":version,
                    "dataset_digest":dataset_digest,"holdout_digest":digest(holdout_rows),
                    "revision":manifest["revision"],"checkpoint_sha256":manifest["sha256"],
                    "params":params,"output":str(output),"run_id":owner_run_id})
    gate_state_dir=Path("/var/lib/docker/volumes/ai-core-gate_gate_state/_data") if owner_gate_state_dir is None else Path(owner_gate_state_dir)
    def verify_owner_dispatch():
        return verify_dispatch(gate_state_dir,request_id=dispatch_request_id,
            packet_digest=dispatch_packet_digest,run_id=owner_run_id,model=model_key,
            binding_sha256=binding,previous_generation=expected_previous_generation,recover=recover)
    verify_owner_dispatch()
    output.parent.mkdir(mode=0o700,exist_ok=True)
    if output.exists() or output.is_symlink() or output.parent.is_symlink():
        raise DistillationError("TEACHER_SFT_OUTPUT_ALREADY_EXISTS")
    for suffix in (".optimizer",".partial"):
        previous=output.with_name(output.name+suffix)
        if previous.is_symlink() or (previous.exists() and not recover):
            raise DistillationError("TEACHER_SFT_RUN_RECOVERY_REQUIRED")
    # The local per-job lock remains as a compatibility guard. The actual
    # global resource lock and durable writer epoch are issued by AI Core.
    fd=os.open(lock_path,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"a+") as lock:
        st=os.fstat(lock.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.geteuid() or st.st_nlink!=1 or st.st_mode&0o077:
            raise DistillationError("TEACHER_SFT_LOCK_INVALID")
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({"status":"ALREADY_RUNNING"}),flush=True)
            return 2
        with acquire_training_writer(
            gate_state_dir=gate_state_dir,
            model=model_key,api_key=gate_key,run_id=owner_run_id,
            binding_sha256=binding,reservation_bytes=memory_reservation_bytes,
            recover=recover,expected_previous_generation=expected_previous_generation,
            **({"load_bytes":decision_model_load_bytes(base,params["dtype"])} if native_dynamic else {}),
        ) as writer:
            verify_owner_dispatch()
            started=time.monotonic()
            state=writer.checkpoint_state(output.with_name(output.name+".optimizer"))
            partial=output.with_name(output.name+".partial")
            partial.mkdir(mode=0o700,exist_ok=True)

            def fence():
                return writer.assert_current(state["writer_id"],state["epoch"])

            def reader(requested_version):
                fence()
                if requested_version!=version:
                    raise DistillationError("DISTILLATION_DATASET_VERSION_INVALID")
                rows=read_authorized_verified_batch(requested_version)
                if digest(validate_examples(rows,model_id))!=dataset_digest:
                    raise DistillationError("TEACHER_SFT_DATASET_CHANGED")
                fence()
                return rows

            def on_step(model,step):
                fence()
                dest=partial/f"step-{step:04d}"
                stage=partial/f".step-{step:04d}"
                if dest.exists() or stage.exists():
                    raise DistillationError("TEACHER_SFT_STEP_ARTIFACT_CONFLICT")
                model.save_pretrained(stage,safe_serialization=True)
                fence()
                stage.rename(dest)
                print(json.dumps({"status":"STEP_SAVED","step":step,
                    "elapsed_s":round(time.monotonic()-started,1)}),flush=True)
                if native_dynamic:
                    # Optimizer, RNG and adapter have been durably committed
                    # before this existing callback. Yield only at that boundary.
                    from runtime.decision_job import decision_step_boundary
                    from runtime.training_control import read_intent
                    total=((len(normalized)+params["accumulation"]-1)//params["accumulation"])*params["epochs"]
                    decision_step_boundary(writer,state["root"],dispatch_packet_digest,
                        read_intent(state["root"]/"latest.json"),step,total,gate_status=writer.check_gate)

            print(json.dumps({"status":"STARTED_OWNER_VALIDATED_ENTRY",
                              "examples":len(normalized),"writer_epoch":state["epoch"]}),flush=True)
            receipt_context={"run_id":owner_run_id,"writer_id":state["writer_id"],"generation":state["epoch"],
                "binding_sha256":binding,"dispatch_request_id":dispatch_request_id,"dispatch_packet_digest":dispatch_packet_digest,
                "dataset_digest":dataset_digest,"holdout_digest":expected_holdout_digest,
                "checkpoint_manifest_sha256":expected_checkpoint_manifest_sha256}
            report=run_sft(
                read_authorized_verified_batch=reader,dataset_version=version,
                checkpoint_dir=base,checkpoint_revision=manifest["revision"],
                checkpoint_sha256=manifest["sha256"],output_dir=output,
                holdout_rows=holdout_rows,on_step=on_step,checkpoint_state=state,
                # The owner callback persists adapter weights and progress only.
                # Release gradients before the durable optimizer save, not after
                # both overlapping step artifacts. Legacy callers keep their API.
                retain_step_gradients=False,
                resume_checkpoint=recover,receipt_context=receipt_context,model_id=model_id,**params)
            fence()
            print(json.dumps({
                "status":"FINISHED","optimizer_steps":report["optimizer_steps"],
                "supervised_tokens":report["supervised_tokens"],
                "mean_training_loss":report["mean_training_loss"],
                "holdout_loss_before":report.get("holdout_loss_before"),
                "holdout_loss_after":report.get("holdout_loss_after"),
                "independent_quality_status":report["independent_quality_status"],
                "adapter_changed":report["adapter_before_sha256"]!=report["adapter_after_sha256"],
                "elapsed_s":round(time.monotonic()-started,1),"output":str(output),
            },ensure_ascii=False),flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "error": type(exc).__name__, "detail": str(exc)[:300]}), flush=True)
        raise
