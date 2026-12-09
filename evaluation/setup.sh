#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

case "${1:-}" in
    mmae) requirements=(-r "$EVAL_DIR/mmae/requirements.txt") ;;
    data) requirements=(pyarrow huggingface_hub) ;;
    omni) requirements=(-r "$EVAL_DIR/editbench/omni/requirements.txt") ;;
    metrics) requirements=(-r "$EVAL_DIR/editbench/objective/requirements.txt") ;;
    *) echo "Usage: bash setup.sh {mmae|data|omni|metrics}" >&2; exit 2 ;;
esac
python="${PYTHON:-python3}"
"$python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else "Select Python 3.11 with the PYTHON environment variable.")'
env_dir="$WORK_DIR/envs/$1"
if [[ ! -x "$env_dir/bin/python" ]]; then
    "$python" -m venv "$env_dir"
fi
"$env_dir/bin/python" -m pip install "${requirements[@]}"

if [[ ! -f "$WORK_DIR/evaluation.env" ]]; then
    (umask 077; set -C; cat > "$WORK_DIR/evaluation.env" <<'SETTINGS'
# Generate MMAE edits through SkyAudio. You can also export the key in your shell.
# SKYAUDIO_API_KEY=""
# SKYAUDIO_BASE_URL=""
# To use an existing remote MMAE judge, override both local defaults.
# MMAE_JUDGE_URL=""
# MMAE_JUDGE_MODEL=""

# EditBench: optional existing dataset and prediction directories (absolute paths).
# DATASET_DIR=""
# PREDICTIONS_DIR=""
# HF_TOKEN=""

# Optional: reuse existing model directories instead of downloading into work/models.
# JUDGE_WEIGHTS=""
# ASR=""
# ALIGNER=""
SETTINGS
    ) || [[ -f "$WORK_DIR/evaluation.env" ]]
fi
fetch_model() {
    local name="$1" revision="$2" destination="$3"
    if [[ "$destination" != "$MODEL_DIR/$name" ]]; then
        [[ -f "$destination/config.json" ]] || { echo "Missing model configuration in $destination" >&2; return 1; }
        echo "Using existing weights: $destination"
        return
    fi
    echo "Downloading Qwen/$name to $destination"
    "$env_dir/bin/python" - "$name" "$revision" "$destination" <<'MODEL'
import sys
from huggingface_hub import snapshot_download

name, revision, destination = sys.argv[1:]
snapshot_download("Qwen/" + name, revision=revision, local_dir=destination,
                  allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja", "*.py"])
MODEL
}

case "$1" in
    omni)
        fetch_model Qwen3-Omni-30B-A3B-Instruct 26291f793822fb6be9555850f06dfe95f2d7e695 "$JUDGE_WEIGHTS"
        ;;
    metrics)
        fetch_model Qwen3-ASR-1.7B 7278e1e70fe206f11671096ffdd38061171dd6e5 "$ASR"
        fetch_model Qwen3-ForcedAligner-0.6B c7cbfc2048c462b0d63a45797104fc9db3ad62b7 "$ALIGNER"
        ;;
esac
echo "Ready. Local settings: $WORK_DIR/evaluation.env"
