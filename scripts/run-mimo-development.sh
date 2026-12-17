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
compose_file="$script_dir/../compose.mimo-harness.yml"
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
run_prefix=()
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
  # --foreground keeps TERM on the compose client rather than moving it to a
  # detached process group; Compose can then stop the run container using its
  # declared SIGTERM/20s grace contract.
  run_prefix=(timeout --foreground --verbose --signal=TERM --kill-after="${kill_after}" "${MIMO_RUN_TIMEOUT_SECONDS}")
fi
exec "${run_prefix[@]}" docker compose "${compose_env_args[@]}" -f "$compose_file" --profile mimo-harness run --rm \
  -e MIMO_SOURCE_HOST="$repo_path" \
  -e MIMO_CANDIDATE_HOST="$candidate_path" \
  "${compose_timeout_env_args[@]}" \
  "${compose_debug_env_args[@]}" \
  "${compose_resume_env_args[@]}" \
  mimo-harness \
  --task "$task" --repo /workspace --receipt /candidate/receipt.json "$@" \
  2> >(while IFS= read -r line; do
    stamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    printf '[%s] %s\n' "$stamp" "$line" >> "$supervision_log"
    printf '[%s] %s\n' "$stamp" "$line" >&2
  done)
