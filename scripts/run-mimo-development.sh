#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 /absolute/repository/path \"development task\" [harness options...]" >&2
  exit 64
fi

repo_path=$1
task=$2
shift 2

if [[ "$repo_path" != /* || ! -d "$repo_path" ]]; then
  echo "repository path must be an existing absolute directory" >&2
  exit 64
fi

repo_path=$(realpath "$repo_path")
if [[ -n "${MIMO_CANDIDATE_HOST:-}" ]]; then
  candidate_path=$MIMO_CANDIDATE_HOST
else
  candidate_path="/tmp/mimo-candidates/mimo-$(date -u +%Y%m%dT%H%M%SZ)-$$"
fi
mkdir -p "$candidate_path"
candidate_path=$(realpath "$candidate_path")
supervision_log="$candidate_path/supervision.log"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/.." && pwd)
compose_file="${MIMO_COMPOSE_FILE:-$script_dir/../compose.mimo-harness.yml}"
compose_file_args=(-f "$compose_file")
if [[ -n "${MIMO_COMPOSE_OVERRIDE:-}" ]]; then
  [[ -f "$MIMO_COMPOSE_OVERRIDE" ]] || { echo "MIMO_COMPOSE_OVERRIDE must be an existing file" >&2; exit 64; }
  compose_file_args+=(-f "$MIMO_COMPOSE_OVERRIDE")
fi
if [[ -z "${AI_CORE_API_KEY:-}" ]]; then
  credential_err=$(mktemp)
  if ! AI_CORE_API_KEY=$(cd -- "$repo_root" && python3 -m runtime.mimo_gate_credential --value 2>"$credential_err"); then
    err_code=$(<"$credential_err")
    rm -f "$credential_err"
    printf '%s\n' "$err_code" >&2
    exit 1
  fi
  rm -f "$credential_err"
  export AI_CORE_API_KEY
fi
export MIMO_SOURCE_HOST="$repo_path"
export MIMO_CANDIDATE_HOST="$candidate_path"
compose_env_args=()
if [[ -n "${MIMO_ENV_FILE:-}" ]]; then
  [[ -f "$MIMO_ENV_FILE" ]] || { echo "MIMO_ENV_FILE must be an existing file" >&2; exit 64; }
  compose_env_args+=(--env-file "$MIMO_ENV_FILE")
fi
compose_debug_env_args=()
if [[ -n "${MIMO_PHASE_A_DEBUG_LOG:-}" ]]; then
  compose_debug_env_args+=(-e "MIMO_PHASE_A_DEBUG_LOG=$MIMO_PHASE_A_DEBUG_LOG")
fi
compose_resume_env_args=()
if [[ -n "${MIMO_RESUME_MANIFEST:-}" || -n "${MIMO_RESUME_MANIFEST_SHA256:-}" ]]; then
  if [[ -z "${MIMO_RESUME_MANIFEST:-}" || -z "${MIMO_RESUME_MANIFEST_SHA256:-}" ]]; then
    echo "MIMO_RESUME_BINDING_REQUIRED" >&2
    exit 1
  fi
  compose_resume_env_args+=(
    -e "MIMO_RESUME_MANIFEST=$MIMO_RESUME_MANIFEST"
    -e "MIMO_RESUME_MANIFEST_SHA256=$MIMO_RESUME_MANIFEST_SHA256"
  )
fi
compose_timeout_env_args=()
printf '[%s] harness_wrapper_start outer_timeout=%s kill_after=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  "${MIMO_RUN_TIMEOUT_SECONDS:-none}" "${MIMO_RUN_KILL_AFTER_SECONDS:-none}" >&2
printf '[%s] harness_wrapper_start outer_timeout=%s kill_after=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  "${MIMO_RUN_TIMEOUT_SECONDS:-none}" "${MIMO_RUN_KILL_AFTER_SECONDS:-none}" >> "$supervision_log"
if [[ -n "${MIMO_RUN_TIMEOUT_SECONDS:-}" ]]; then
  if [[ ! "${MIMO_RUN_TIMEOUT_SECONDS}" =~ ^[0-9]+([.][0-9]+)?$ || "${MIMO_RUN_TIMEOUT_SECONDS}" == 0 ]]; then
    echo "MIMO_RUN_TIMEOUT_SECONDS must be a positive number" >&2
    exit 64
  fi
  kill_after="${MIMO_RUN_KILL_AFTER_SECONDS:-20}"
  if [[ ! "$kill_after" =~ ^[0-9]+([.][0-9]+)?$ || "$kill_after" == 0 ]]; then
    echo "MIMO_RUN_KILL_AFTER_SECONDS must be a positive number" >&2
    exit 64
  fi
  compose_timeout_env_args+=(
    -e "MIMO_RUN_TIMEOUT_SECONDS=$MIMO_RUN_TIMEOUT_SECONDS"
    -e "MIMO_RUN_KILL_AFTER_SECONDS=$kill_after"
  )
fi
run_prefix=(docker compose "${compose_env_args[@]}" "${compose_file_args[@]}" --profile mimo-harness run)
run_args=(
  -e MIMO_SOURCE_HOST="$repo_path" \
  -e MIMO_CANDIDATE_HOST="$candidate_path" \
  "${compose_timeout_env_args[@]}" \
  "${compose_debug_env_args[@]}" \
  "${compose_resume_env_args[@]}" \
  mimo-harness \
  --task "$task" --repo /workspace --receipt /candidate/receipt.json "$@"
)

if [[ -z "${MIMO_RUN_TIMEOUT_SECONDS:-}" ]]; then
  exec "${run_prefix[@]}" --rm "${run_args[@]}" \
    2> >(while IFS= read -r line; do
    stamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    printf '[%s] %s\n' "$stamp" "$line" >> "$supervision_log"
    printf '[%s] %s\n' "$stamp" "$line" >&2
  done)
fi

# A GNU timeout around `docker compose run` only signals the client. Compose
# may leave the detached run container alive, so the harness never receives
# SIGTERM and cannot publish its receipt. Own the container explicitly for a
# bounded run: start detached, send TERM to the container, wait its declared
# grace period, then send KILL only if it is still running.
container_id=$("${run_prefix[@]}" -d "${run_args[@]}" 2>>"$supervision_log")
container_id=${container_id##*$'\n'}
if [[ -z "$container_id" ]]; then
  echo "MIMO_HARNESS_CONTAINER_ID_MISSING" >&2
  exit 1
fi
printf '[%s] detached_container_started id=%s timeout=%s kill_after=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$container_id" \
  "$MIMO_RUN_TIMEOUT_SECONDS" "$kill_after" >> "$supervision_log"

wait_output=$(mktemp)
docker wait "$container_id" >"$wait_output" 2>>"$supervision_log" &
wait_pid=$!
started_epoch=$(date +%s.%N)
term_sent=0
while kill -0 "$wait_pid" 2>/dev/null; do
  now_epoch=$(date +%s.%N)
  elapsed=$(awk -v now="$now_epoch" -v start="$started_epoch" 'BEGIN { print now - start }')
  if [[ "$term_sent" == 0 ]] && awk -v elapsed="$elapsed" -v limit="$MIMO_RUN_TIMEOUT_SECONDS" 'BEGIN { exit !(elapsed >= limit) }'; then
    term_sent=1
    printf '[%s] timeout_send_term id=%s elapsed=%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$container_id" "$elapsed" >> "$supervision_log"
    docker kill --signal TERM "$container_id" >>"$supervision_log" 2>&1 || true
    grace_deadline=$(awk -v now="$now_epoch" -v grace="$kill_after" 'BEGIN { print now + grace }')
    while docker inspect -f '{{.State.Running}}' "$container_id" 2>/dev/null | grep -qx true; do
      current_epoch=$(date +%s.%N)
      if awk -v now="$current_epoch" -v deadline="$grace_deadline" 'BEGIN { exit !(now >= deadline) }'; then
        printf '[%s] timeout_send_kill id=%s\n' \
          "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$container_id" >> "$supervision_log"
        docker kill --signal KILL "$container_id" >>"$supervision_log" 2>&1 || true
        break
      fi
      sleep 0.2
    done
  fi
  sleep 0.2
done
wait "$wait_pid" || true
docker logs "$container_id" 2>&1 | while IFS= read -r line; do
  stamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf '[%s] %s\n' "$stamp" "$line" >> "$supervision_log"
  printf '[%s] %s\n' "$stamp" "$line" >&2
done
run_status=$(tr -d '[:space:]' <"$wait_output" || true)
rm -f "$wait_output"
docker rm "$container_id" >>"$supervision_log" 2>&1 || true
if [[ "$run_status" =~ ^[0-9]+$ ]]; then
  exit "$run_status"
fi
exit 1
