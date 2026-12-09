#!/usr/bin/env bash
# Fetch exactly one public, checksum-pinned GGUF into an existing models directory.
# A time-limited transfer keeps .part for a subsequent invocation.
set -Eeuo pipefail
[[ $# == 2 ]] || { echo 'usage: fetch-distilled-weight.sh MODEL EXISTING_MODELS_DIR' >&2; exit 64; }
id="$1"
cd -- "$2"
case "$id" in
  deepseek4b) repo='mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-GGUF'; file='DeepSeek-V4-Pro-Qwen3.5-4B.Q4_K_M.gguf'; digest='533c6a3c834ee4ba1779871f4f991b4eb1e6e48cf26db304ce8646675b8916a2' ;;
  qwen38) repo='empero-ai/Qwen3.8-4B-Distill-GGUF'; file='Qwen3.8-4B-Q4_K_M.gguf'; digest='dec96e8cf2e11b613bb46513dec485377f9ca5a351e71712ee0e244f287c6790' ;;
  mimo9b) repo='bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF'; file='MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf'; digest='4bca6f18c73f72270c7a20c2ea2bea581de8246e318714277120369d34048c81' ;;
  dasd4b) repo='mradermacher/DASD-4B-Thinking-GGUF'; file='DASD-4B-Thinking.Q4_K_M.gguf'; digest='11e95b9455d84dff393e43d161c238ab65ded003bc85c3f29b628e2461c8879d' ;;
  *) echo 'UNKNOWN_MODEL' >&2; exit 64 ;;
esac
[[ ! -L "$file" && ! -L "$file.part" && ! -L "$file.lock" ]] || exit 65
exec 9>"$file.lock"
flock -n 9 || exit 75
verify() { printf '%s  %s\n' "$digest" "$1" | sha256sum -c --status; }
if [[ -e "$file" ]]; then
  verify "$file" || { echo 'EXISTING_WEIGHT_HASH_MISMATCH' >&2; exit 65; }
  echo "WEIGHT_VERIFIED=$id"; exit 0
fi
if [[ ! -e "$file.part" ]] || ! verify "$file.part"; then
  curl --fail --location --silent --show-error --connect-timeout 10 \
    --max-time "${AI_CORE_DOWNLOAD_SECONDS:-35}" --continue-at - \
    --output "$file.part" "https://huggingface.co/$repo/resolve/main/$file"
fi
verify "$file.part" || { echo 'WEIGHT_HASH_MISMATCH' >&2; exit 65; }
# Same filesystem, never overwrite an existing model.
ln -- "$file.part" "$file"
rm -- "$file.part"
echo "WEIGHT_VERIFIED=$id"
