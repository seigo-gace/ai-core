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

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
compose_file="$script_dir/../compose.mimo-harness.yml"
export MIMO_SOURCE_HOST="$repo_path"
export MIMO_CANDIDATE_HOST="$candidate_path"
compose_env_args=()
if [[ -n "${MIMO_ENV_FILE:-}" ]]; then
  [[ -f "$MIMO_ENV_FILE" ]] || { echo "MIMO_ENV_FILE must be an existing file" >&2; exit 64; }
  compose_env_args+=(--env-file "$MIMO_ENV_FILE")
fi
exec docker compose "${compose_env_args[@]}" -f "$compose_file" --profile mimo-harness run --rm \
  -e MIMO_SOURCE_HOST="$repo_path" \
  -e MIMO_CANDIDATE_HOST="$candidate_path" \
  mimo-harness \
  --task "$task" --repo /workspace --receipt /candidate/receipt.json "$@"
