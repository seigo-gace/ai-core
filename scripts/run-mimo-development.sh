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
candidate_path=${MIMO_CANDIDATE_HOST:-/tmp/mimo-candidates}
mkdir -p "$candidate_path"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
compose_file="$script_dir/../compose.mimo-harness.yml"
exec docker compose -f "$compose_file" --profile mimo-harness run --rm \
  -e MIMO_SOURCE_HOST="$repo_path" \
  -e MIMO_CANDIDATE_HOST="$candidate_path" \
  mimo-harness \
  --task "$task" --repo /workspace --receipt /candidate/receipt.json "$@"
