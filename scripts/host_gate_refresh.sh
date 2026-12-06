#!/usr/bin/env bash
# Existing Core deployment-owner entry: refresh Gate + formal Owner together.
# Use the already authorized Compose files and environment; no credential
# extraction, registry changes, new service, backend stop or new deployment path.
set -Eeuo pipefail
preflight=false
if [[ $# == 3 && "$3" == --preflight ]]; then
  preflight=true
  set -- "$1" "$2"
fi
if [[ $# != 2 || ! "$1" =~ ^[0-9a-f]{40}$ || ! "$2" =~ ^ai-core-model-gate:offline-[0-9a-f]{7,40}$ ]]; then
  echo AI_CORE_GATE_REFRESH_INVALID_SHA; exit 64
fi
head="$1"; image="$2"; suffix="${image##*-}"
paused_run="${AI_CORE_REFRESH_PAUSED_RUN:-}"
paused_hash="${AI_CORE_REFRESH_PAUSED_CHECKPOINT_SHA256:-}"
decision_run="${AI_CORE_REFRESH_DECISION_RUN_ID:-}"
decision_manifest="${AI_CORE_REFRESH_DECISION_MANIFEST_SHA256:-}"
if [[ -n "$decision_run" || -n "$decision_manifest" ]]; then
  [[ "$decision_run" =~ ^decision-[a-f0-9]+$ && "$decision_manifest" =~ ^[a-f0-9]{64}$ ]]
fi
if [[ -n "$paused_run" || -n "$paused_hash" ]]; then
  [[ "$paused_run" =~ ^decision-[a-f0-9]+$ && "$paused_hash" =~ ^[a-f0-9]{64}$ ]]
fi
[[ "$head" == "$suffix"* ]]
root=/home/admin1/projects/ai-core
checkout="$(cd "$(dirname "$0")/.." && pwd)"
[[ "$(git -C "$checkout" rev-parse HEAD)" == "$head" ]]
[[ -z "$(git -C "$checkout" status --porcelain --untracked-files=all)" ]]
[[ "$(docker image inspect --format '{{index .Config.Labels "org.gace.ai-core.head"}}' "$image")" == "$head" ]]
# The existing deployment owner supplies its exact Compose configuration;
# do not reconstruct private overrides or read secret values from containers.
: "${COMPOSE_FILE:?Existing owner Compose configuration required}"
: "${AI_CORE_TRAINING_WORKER_SHA256:?Existing owner worker binding required}"
: "${AI_CORE_TRAINING_AUTHORITY_SHA256:?Existing owner authority binding required}"
[[ "$AI_CORE_TRAINING_WORKER_SHA256" =~ ^[a-f0-9]{64}$ && "$AI_CORE_TRAINING_AUTHORITY_SHA256" =~ ^[a-f0-9]{64}$ ]]
IFS=: read -r -a files <<< "$COMPOSE_FILE"
args=(docker compose --project-directory "$root" --env-file "$root/.env" -p ai-core-gate --profile formal-training)
gate=ai-core-model-gate; owner=ai-core-training-owner
for name in "$gate" "$owner"; do
  [[ "$(docker inspect --format '{{.State.Running}}' "$name")" == true ]]
  [[ "$(docker inspect --format '{{index .Config.Labels "com.docker.compose.project"}}' "$name")" == ai-core-gate ]]
done
old_id="$(docker inspect --format '{{.Image}}' "$gate")"
[[ "$(docker inspect --format '{{.Image}}' "$owner")" == "$old_id" ]]
new_id="$(docker image inspect --format '{{.Id}}' "$image")"
old_gate_ref="$(docker inspect --format '{{.Config.Image}}' "$gate")"
old_owner_ref="$(docker inspect --format '{{.Config.Image}}' "$owner")"
# Persist only the image release overlay and an optional non-secret,
# owner-verified candidate identity. No credential is copied.
# The existing application state directory must exist.
state_dir="$root/.ai-core"
[[ -d "$state_dir" && ! -L "$state_dir" ]]
# A preflight must never leave a production Compose overlay behind. Only
# image-only scratch files are created, with no secret/config value copied.
overlay_dir="$state_dir"
if $preflight; then
  overlay_dir="$(mktemp -d)"
  trap 'rm -rf -- "$overlay_dir"' EXIT
fi
image_overlay() {
  printf 'services:\n  gate:\n    image: "%s"\n  training-owner:\n    image: "%s"\n' "$1" "$2"
  if [[ -n "${3:-}" || -n "${4:-}" ]]; then
    [[ "${3:-}" =~ ^decision-[a-f0-9]+$ && "${4:-}" =~ ^[a-f0-9]{64}$ ]] || return 1
    printf '    environment:\n      AI_CORE_DECISION_QUALIFICATION_RUN_ID: "%s"\n      AI_CORE_DECISION_QUALIFICATION_MANIFEST_SHA256: "%s"\n' "$3" "$4"
  fi
}
matches_release_overlay() {
  local file="$1" gate_ref="$2" owner_ref="$3" prior_run prior_manifest
  if image_overlay "$gate_ref" "$owner_ref" | cmp -s - "$file"; then return 0; fi
  prior_run="$(sed -nE 's/^      AI_CORE_DECISION_QUALIFICATION_RUN_ID: "(decision-[a-f0-9]+)"$/\1/p' "$file")"
  prior_manifest="$(sed -nE 's/^      AI_CORE_DECISION_QUALIFICATION_MANIFEST_SHA256: "([a-f0-9]{64})"$/\1/p' "$file")"
  [[ "$prior_run" =~ ^decision-[a-f0-9]+$ && "$prior_manifest" =~ ^[a-f0-9]{64}$ ]] || return 1
  image_overlay "$gate_ref" "$owner_ref" "$prior_run" "$prior_manifest" | cmp -s - "$file" || return 1
  if [[ -z "$decision_run" && -z "$decision_manifest" ]]; then
    decision_run="$prior_run"; decision_manifest="$prior_manifest"
  fi
}
valid_image_ref() {
  [[ "$1" =~ ^ai-core-model-gate:[a-zA-Z0-9_.-]+$ || "$1" =~ ^sha256:[a-f0-9]{64}$ ]]
}
persist_overlay() {
  local file="$1" gate_ref="$2" owner_ref="$3" run="${4:-}" manifest="${5:-}"
  valid_image_ref "$gate_ref" && valid_image_ref "$owner_ref" || return 1
  if [[ -n "$run" || -n "$manifest" ]]; then
    [[ "$run" =~ ^decision-[a-f0-9]+$ && "$manifest" =~ ^[a-f0-9]{64}$ ]] || return 1
  fi
  if [[ -e "$file" || -L "$file" ]]; then
    [[ -f "$file" && ! -L "$file" ]] || return 1
    image_overlay "$gate_ref" "$owner_ref" "$run" "$manifest" | cmp -s - "$file"
  else
    (umask 077; set -o noclobber; image_overlay "$gate_ref" "$owner_ref" "$run" "$manifest" > "$file")
  fi
}
valid_image_ref "$old_gate_ref" && valid_image_ref "$old_owner_ref" || exit 64
[[ "$(docker image inspect --format '{{.Id}}' "$old_gate_ref")" == "$old_id" &&
   "$(docker image inspect --format '{{.Id}}' "$old_owner_ref")" == "$old_id" ]]
# A prior Compose invocation used -f - for its final image-only overlay.
# Reconstruct only that known shape and require the exact live hashes below.
# Any other lost override remains a hard failure, never a guessed config.
base_args=("${args[@]}")
baseline_overlay=""
for ((i=0;i<${#files[@]};i++)); do
  f="${files[i]}"
  if [[ "$f" == - || "$f" == /dev/stdin ]]; then
    [[ "$i" == "$((${#files[@]}-1))" ]]
    baseline_overlay="$overlay_dir/pair-compose-baseline-${old_id#sha256:}.yml"
    persist_overlay "$baseline_overlay" "$old_gate_ref" "$old_owner_ref"
    args+=(-f "$baseline_overlay")
  else
    [[ -f "$f" && ! -L "$f" ]]
    args+=(-f "$f")
    if [[ "$i" == "$((${#files[@]}-1))" ]] &&
       matches_release_overlay "$f" "$old_gate_ref" "$old_owner_ref"; then
      baseline_overlay="$f"
    else
      # The baseline remains exact for rollback. On an explicitly
      # checkpoint-fenced resource release, use the verified candidate
      # source's existing owner Compose definition, keeping private overrides.
      if [[ -n "$paused_run" && "$i" == 0 ]]; then
        [[ "${f##*/}" == compose.gate.yml ]]
        base_args+=(-f "$checkout/compose.gate.yml")
      else
        base_args+=(-f "$f")
      fi
    fi
  fi
done
candidate_overlay="$overlay_dir/pair-compose-release-$head.yml"
if [[ -n "$decision_run" ]]; then
  docker exec "$owner" python3 -B -c '
import sys
from pathlib import Path
from runtime.decision_job import reconcile_completed
from runtime.run_teacher_sft_v1 import run_paths
from runtime.training_job import read_job
folder=Path("/run/ai-core");run=sys.argv[1]
root,_=run_paths(run,model_key="qwen35")
receipt=reconcile_completed(root,run,read_job=lambda packet:read_job(folder,packet),folder=folder)
assert receipt["manifest_sha256"]==sys.argv[2]
' "$decision_run" "$decision_manifest"
fi
persist_overlay "$candidate_overlay" "$image" "$image" "$decision_run" "$decision_manifest"
old_worker="$AI_CORE_TRAINING_WORKER_SHA256"
new_worker="$(sha256sum "$checkout/runtime/training_owner_worker.py" | cut -d ' ' -f1)"
[[ "$(docker exec "$owner" sha256sum /app/runtime/training_owner_worker.py | cut -d ' ' -f1)" == "$old_worker" ]]
[[ "$(docker exec "$owner" sha256sum /run/ai-core/training-owner/authority.py | cut -d ' ' -f1)" == "$AI_CORE_TRAINING_AUTHORITY_SHA256" ]]
# The baseline must be the exact existing deployment configuration, including
# private overrides. No update is allowed to replace an unrelated live config.
for entry in "gate:$gate" "training-owner:$owner"; do
  service="${entry%%:*}"; name="${entry#*:}"
  live_hash="$(docker inspect --format '{{index .Config.Labels "com.docker.compose.config-hash"}}' "$name")"
  [[ -n "$live_hash" && "$("${args[@]}" config --hash "$service" | awk '{print $NF}')" == "$live_hash" ]]
done
idle() {
  local mode="${1:-idle}"
  docker exec "$owner" python3 -B -c '
import sys,hashlib
from pathlib import Path
from runtime.training_control import writer_status,stop_requested,read_intent
folder=Path("/run/ai-core");w=writer_status(folder)
assert w["dispatch"] is None and w["kernel_lock"]==("EXCLUSIVE_HELD" if sys.argv[3]=="fenced" else "SHARED_AVAILABLE")
if sys.argv[1]:
    from runtime.run_teacher_sft_v1 import run_paths
    from runtime.qwen_distillation import OptimizerCheckpoint
    r=w["record"]
    assert r and r["run_id"]==sys.argv[1] and r["model"]=="qwen35"
    manual=stop_requested(folder,r)
    assert w["state"] in ("STOPPED","FAILED","RECOVERY_REQUIRED") if manual else w["state"]=="STOPPED"
    output,_=run_paths(r["run_id"],model_key=r["model"])
    assert not output.exists() and not output.is_symlink()
    cp=output.with_name(output.name+".optimizer")
    ref=read_intent(cp/"latest.json")
    assert ref["step"]>0
    if manual:
        assert ref["epoch"]==r["epoch"] and ref["writer_id"]==r["writer_id"]
    assert ref["state_sha256"]==sys.argv[2] and ref["directory"]=="step-{:08d}-{}".format(ref["step"],ref["state_sha256"])
    if not manual:
        from runtime.training_job import read_job
        from runtime.training_control import dispatch_path,validate_dispatch_intent
        m=read_intent(cp/("resource-pause-%d.json"%r["epoch"]))
        assert m and m.get("schema") in ("gace.decision-resource-pause/v1","gace.decision-resource-pause/v2")
        assert m.get("run_id")==r["run_id"] and m.get("generation")==r["epoch"]
        assert m.get("writer_id")==r["writer_id"] and m.get("binding_sha256")==r["binding_sha256"] and m.get("checkpoint")==ref
        if ref["epoch"]!=r["epoch"]:
            from runtime.decision_job import pause_checkpoint_lineage
            assert pause_checkpoint_lineage(folder,cp,m["packet_digest"],r,ref)
        else:
            assert ref["writer_id"]==r["writer_id"]
        assert 0<ref["step"]<=m["total_steps"] and m["current_bytes"]+m["margin_bytes"]>m["high_bytes"]
        job=read_job(folder,m["packet_digest"])
        assert job["binding_sha256"]==r["binding_sha256"] and job["params"].get("objective")=="decision-v1"
        prior=read_intent(dispatch_path(folder,r["epoch"]-1));validate_dispatch_intent(prior,r["epoch"]-1)
        assert prior["state"]=="ACKNOWLEDGED" and prior["run_id"]==r["run_id"] and prior["packet_digest"]==m["packet_digest"]
    f=cp/ref["directory"]/"state.pt"
    OptimizerCheckpoint._private(f.parent,directory=True);OptimizerCheckpoint._private(f)
    with f.open("rb") as stream:assert hashlib.file_digest(stream,"sha256").hexdigest()==sys.argv[2]
    assert writer_status(folder)==w and read_intent(cp/"latest.json")==ref
else:
    assert w["state"] in ("NO_RECORD","RELEASED")
' "${paused_run:-}" "${paused_hash:-}" "$mode" || return 1
  [[ "$mode" != writer-only ]] || return 0
  docker exec "$gate" python3 -B -c '
import json,os,urllib.request
from runtime.model_gate import backend_http_connection
h={"Authorization":"Bearer "+os.environ["AI_CORE_API_KEY"]}
for path in ("/internal/handoff/status","/internal/resources/status"):
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18184"+path,headers=h),timeout=8) as f:
        v=json.load(f)
    assert not any(v["active"].values()) and not v["recovery_pending"]
    if path == "/internal/handoff/status":
        assert v["handoff"] is None
    else:
        assert v["queued"] == 0 and v["admission_inflight"] == 0 and not v["transitioning"]
' || return 1
  local running
  running="$(docker ps --filter label=com.docker.compose.project=ai-core --format '{{.Names}}')" || return 1
  for name in ai-granite ai-qwen3 ai-ministral; do
    if grep -Fxq "$name" <<< "$running"; then echo RETIRED_BACKEND_STILL_RUNNING; return 1; fi
  done
  for model in coder qwen35; do
    if grep -Fxq "ai-$model" <<< "$running"; then
      docker exec "$gate" python3 -B -c '
import json,sys
from runtime.model_gate import backend_http_connection
c=backend_http_connection({"backend_socket":"/run/ai-core-backend/"+sys.argv[1]+".sock"},timeout=5)
try:
    c.request("GET","/slots"); r=c.getresponse()
    slots=json.loads(r.read(65536)) if r.status==200 else None
    assert isinstance(slots,list) and slots and all(x.get("is_processing") is False for x in slots)
finally: c.close()
' "$model" || return 1
    fi
  done
}
# Preserve the exact old images via their immutable IDs; use a Compose
# override only for the two images and the existing worker checksum.
release() {
  local target="$1" worker="$2"; shift 2
  [[ "$target" == "$image" ]]
  AI_CORE_TRAINING_WORKER_SHA256="$worker" "${base_args[@]}" -f "$candidate_overlay" "$@"
}
gate_ready() {
  local expected="$1"
  for _ in {1..40}; do
    if [[ "$(docker inspect --format '{{.Image}}' "$gate")" == "$expected" ]] &&
      docker exec "$gate" python3 -B -c 'import yaml,urllib.request; p=yaml.safe_load(open("/app/runtime/model-policy.yaml")); [urllib.request.urlopen("http://127.0.0.1:%d/health"%v["gate_port"],timeout=2).close() for v in p["models"].values()]' >/dev/null 2>&1; then return 0; fi
    sleep 2
  done
  return 1
}
owner_probe_state() {
  local expected="$1" require_idle="$2"
  [[ "$(docker inspect --format '{{.Image}}' "$owner")" == "$expected" ]] || return 1
  timeout 8 docker exec "$owner" python3 -B -c '
import os,sys
from pathlib import Path
from runtime.model_gate import AdmissionError
from runtime.training_control import writer_status
from runtime.training_kb_transport import call
folder=Path("/run/ai-core")
w=writer_status(folder)
if sys.argv[1] in ("idle","fenced"):
    assert w["dispatch"] is None and w["kernel_lock"]==("EXCLUSIVE_HELD" if sys.argv[1]=="fenced" else "SHARED_AVAILABLE")
    if len(sys.argv)>2 and sys.argv[2]:
        from runtime.training_control import stop_requested
        assert w["state"] in ("STOPPED","FAILED","RECOVERY_REQUIRED")
        assert w["record"]["run_id"]==sys.argv[2]
        # The full idle() checkpoint proof distinguishes manual from resource pause.
        assert w["state"]=="STOPPED" or stop_requested(folder,w["record"])
    else:
        assert w["state"] in ("NO_RECORD","RELEASED")
try:
    p=call(folder,os.geteuid(),"probe")
except AdmissionError as exc:
    # An unknown outcome of a read-only probe may have released a broken
    # peer. Read once again; never infer absence from the first error, and
    # never repeat a training RPC or relax owner authentication.
    if exc.status!=503 or exc.code!="TRAINING_KB_OUTCOME_UNKNOWN":
        if exc.status!=503 or exc.code!="TRAINING_KB_SESSION_UNAVAILABLE":raise
        p=None
    else:
        try:
            p=call(folder,os.geteuid(),"probe")
        except AdmissionError as followup:
            if followup.status!=503 or followup.code!="TRAINING_KB_SESSION_UNAVAILABLE":raise
            p=None
if p is None:
    print("KB_ABSENT")
else:
    assert p["state"]=="OWNER_READERS_CONFIGURED" and "read_teacher_case_input" in p["operations"]
    ops=set(p["operations"])
    print("KB_NATIVE_READY" if {"read_next_native_training","read_next_native_training_interleaved","read_next_native_training_alternate","prepare_formal_batch","read_authorized_verified_batch","read_dev_holdout"}<=ops else "KB_READY")
' "$require_idle" "${paused_run:-}"
}
owner_ready() {
  local expected="$1" state
  # A newly attached peer may start native learning immediately. Do not
  # mistake valid active training after cutover for a failed deployment.
  for _ in {1..60}; do
    if state="$(owner_probe_state "$expected" any 2>/dev/null)" &&
      [[ "$state" == KB_NATIVE_READY ]]; then return 0; fi
    sleep 2
  done
  return 1
}
baseline_owner_restored() {
  local state
  for _ in {1..60}; do
    if state="$(owner_probe_state "$old_id" idle 2>/dev/null)" &&
      { [[ "$state" == KB_READY || "$state" == KB_NATIVE_READY ]] || [[ "$old_peer_state" == KB_ABSENT && "$state" == KB_ABSENT ]]; }; then
      echo "AI_CORE_ROLLBACK_KB_STATE=$state"
      return 0
    fi
    sleep 2
  done
  return 1
}
# Close the check/redispatch race using the existing common resource lock.
# The one-shot child owns only this lease; it never issues a stop or job.
# Exit/EOF releases it. A running writer or inference keeps the lock busy.
cutover_fence_pid=""
cutover_fence_in=""
cutover_fence_out=""
release_cutover_fence() {
  if [[ -n "$cutover_fence_pid" ]]; then
    # A fence child may have already closed its stdin (e.g. a rejected
    # lease or timeout). SIGPIPE from a builtin must not terminate this
    # shell before the failed acquisition is reported. Isolate the write;
    # acquisition still requires the exact HELD marker and a live child.
    (printf 'release\n' >&"$cutover_fence_in") 2>/dev/null || true
    wait "$cutover_fence_pid" 2>/dev/null || true
    cutover_fence_pid=""
  fi
}
acquire_cutover_fence() {
  local line
  coproc CUTOVER_FENCE { docker exec -i "$owner" python3 -B -c '
import sys,time,select
from pathlib import Path
from runtime.model_gate import model_resource_lock,AdmissionError
from runtime.training_writer import read_record
from runtime.training_control import read_intent,dispatch_path
folder=Path("/run/ai-core")
deadline=time.monotonic()+90
while True:
    try:
        with model_resource_lock(folder,exclusive=True):
            r=read_record(folder/"training-writer-v1.json")
            g=0 if r is None else r["epoch"]
            if read_intent(dispatch_path(folder,g)) is not None or (r is not None and r["state"]=="ACTIVE"):
                raise AdmissionError(429,"MODEL_RESOURCE_LEASE_BUSY")
            print("CUTOVER_FENCE_HELD",flush=True)
            ready,_,_=select.select([sys.stdin],[],[],75)
            assert ready and sys.stdin.readline().strip()=="release"
            break
    except AdmissionError as e:
        if e.code!="MODEL_RESOURCE_LEASE_BUSY" or time.monotonic()>=deadline:raise
        time.sleep(.5)
'; }
  cutover_fence_pid="$CUTOVER_FENCE_PID"
  cutover_fence_in="${CUTOVER_FENCE[1]}"
  cutover_fence_out="${CUTOVER_FENCE[0]}"
  if ! IFS= read -r -t 95 line <&"$cutover_fence_out" || [[ "$line" != CUTOVER_FENCE_HELD ]]; then
    release_cutover_fence
    echo AI_CORE_CUTOVER_FENCE_UNAVAILABLE
    return 1
  fi
  kill -0 "$cutover_fence_pid"
}
[[ "$(docker run --rm --pull never --network none --read-only --cap-drop ALL --security-opt no-new-privileges --entrypoint sha256sum "$image" /app/runtime/training_owner_worker.py | cut -d ' ' -f1)" == "$new_worker" ]]
release "$image" "$new_worker" config -q
# A previously unavailable KB peer must not prevent repairing the old
# release. Only the exact unavailable code is accepted, never an unknown
# protocol/permission error. Local writer and Gate idleness stay mandatory.
if $preflight; then
  old_peer_state="$(owner_probe_state "$old_id" idle)"
  [[ "$old_peer_state" == KB_READY || "$old_peer_state" == KB_NATIVE_READY || "$old_peer_state" == KB_ABSENT ]]
  echo "AI_CORE_BASELINE_KB_STATE=$old_peer_state"
  idle
  # This is compatibility/idleness evidence, not deploy authorization or
  # proof that the newly connected KB will supply a batch.
  echo "AI_CORE_PAIR_PREFLIGHT=PASS SOURCE_HEAD=$head MUTATION_PERFORMED=false"
  exit 0
fi
trap release_cutover_fence EXIT
acquire_cutover_fence
old_peer_state="$(owner_probe_state "$old_id" fenced)"
[[ "$old_peer_state" == KB_READY || "$old_peer_state" == KB_NATIVE_READY || "$old_peer_state" == KB_ABSENT ]]
echo "AI_CORE_BASELINE_KB_STATE=$old_peer_state"
idle fenced
kill -0 "$cutover_fence_pid"
echo AI_CORE_CUTOVER_FENCE_VERIFIED
old_gate_stopped=false
old_owner_stopped=false
new_gate_attempted=false
restore() {
  local code=$?
  trap - ERR; set +e
  release_cutover_fence
  # If both old services are stopped under the verified fence and no new
  # Gate was attempted, no model work can have been admitted since cutover.
  # In every other case retain the existing positive idleness requirement.
  if ! { $old_gate_stopped && $old_owner_stopped && ! $new_gate_attempted; }; then
    if ! idle; then
      echo AI_CORE_PAIR_ROLLBACK=BLOCKED_ACTIVE_OR_UNKNOWN
      exit "$code"
    fi
  fi
  # Restore the verified baseline Compose configuration, not an image-ID alias.
  if AI_CORE_TRAINING_WORKER_SHA256="$old_worker" "${args[@]}" up -d --no-deps --no-build --pull never --force-recreate gate >/dev/null &&
     gate_ready "$old_id" &&
     AI_CORE_TRAINING_WORKER_SHA256="$old_worker" "${args[@]}" up -d --no-deps --no-build --pull never --force-recreate training-owner >/dev/null &&
     baseline_owner_restored; then echo AI_CORE_PAIR_ROLLBACK=PASS; else echo AI_CORE_PAIR_ROLLBACK=FAIL; fi
  exit "$code"
}
trap restore ERR
# Stop only the old, idle control plane while the common fence is held.
# Never stop model backends or an active worker. With the old Gate down,
# release the lease so the new Gate can initialize its existing locks.
# Retire the old Owner before the new Gate could auto-dispatch against it.
docker stop --time 15 "$gate" >/dev/null
[[ "$(docker inspect --format '{{.State.Running}}' "$gate")" == false ]]
old_gate_stopped=true
release_cutover_fence
idle writer-only
docker stop --time 15 "$owner" >/dev/null
[[ "$(docker inspect --format '{{.State.Running}}' "$owner")" == false ]]
old_owner_stopped=true
# The new owner checks the live Gate source during startup.
new_gate_attempted=true
release "$image" "$new_worker" up -d --no-deps --no-build --pull never --force-recreate gate >/dev/null
gate_ready "$new_id"
release "$image" "$new_worker" up -d --no-deps --no-build --pull never --force-recreate training-owner >/dev/null
owner_ready "$new_id"
if [[ -n "$paused_run" ]]; then
  # The paused writer must still be the same verified checkpoint after
  # both replacements. No resume, model stop or parent CPU mutation here.
  [[ "$(docker inspect --format '{{.HostConfig.NanoCpus}}|{{.HostConfig.CpusetCpus}}|{{.HostConfig.Memory}}|{{.HostConfig.MemorySwap}}' "$owner")" == '3000000000|0-5|24696061952|24696061952' ]]
  # Resource-paused learning is allowed to resume automatically after
  # the new owner connects. Reconcile the immutable checkpoint or its
  # directly committed successor instead of requiring it to remain idle.
  docker exec "$owner" python3 -B -c '
import sys,hashlib
from pathlib import Path
from runtime.training_writer import read_record
from runtime.training_control import read_intent
from runtime.run_teacher_sft_v1 import run_paths
from runtime.qwen_distillation import OptimizerCheckpoint
folder=Path("/run/ai-core");run=sys.argv[1];expected=sys.argv[2]
out,_=run_paths(run,model_key="qwen35");cp=out.with_name(out.name+".optimizer")
OptimizerCheckpoint._private(cp,directory=True)
ref=read_intent(cp/"latest.json")
assert ref and ref["schema"]==OptimizerCheckpoint.SCHEMA
assert ref["directory"]=="step-{:08d}-{}".format(ref["step"],ref["state_sha256"])
assert ref["state_sha256"]==expected or ref.get("previous",{}).get("state_sha256")==expected
f=cp/ref["directory"]/"state.pt";OptimizerCheckpoint._private(f.parent,directory=True);OptimizerCheckpoint._private(f)
with f.open("rb") as stream:assert hashlib.file_digest(stream,"sha256").hexdigest()==ref["state_sha256"]
r=read_record(folder/"training-writer-v1.json")
assert r and (r["run_id"]==run or run in r.get("completed_runs",{}))
print("AI_CORE_PAUSED_CHECKPOINT_RETAINED_OR_ADVANCED")
' "$paused_run" "$paused_hash"
fi
trap - ERR
echo "AI_CORE_PAIR_REFRESH=PASS SOURCE_HEAD=$head"
