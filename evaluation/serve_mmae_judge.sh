#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
gpu_count="${1-1}"
if (( $# > 1 )) || ! [[ "$gpu_count" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash serve_mmae_judge.sh [positive GPU count]" >&2
    exit 2
fi
python="$(python_for omni)"
[[ -f "$JUDGE_WEIGHTS/config.json" ]] || { echo "Install the judge first: bash setup.sh omni" >&2; exit 1; }
export VLLM_WORKER_MULTIPROC_METHOD=spawn
exec "$python" -m vllm.entrypoints.openai.api_server \
    --model "$JUDGE_WEIGHTS" --served-model-name audio-judge \
    --host 127.0.0.1 --port 8000 --dtype bfloat16 \
    --tensor-parallel-size "$gpu_count" --max-model-len 32768 \
    --limit-mm-per-prompt '{"audio":3,"image":0,"video":0}' \
    --enforce-eager
