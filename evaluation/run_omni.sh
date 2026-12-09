#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
if (( $# > 1 )); then echo "Usage: bash run_omni.sh [row-file]" >&2; exit 2; fi
check_editbench_inputs
[[ -d "$JUDGE_WEIGHTS" ]] || { echo "Judge directory not found: $JUDGE_WEIGHTS. Run bash setup.sh omni" >&2; exit 1; }
data_python="$(python_for data)"
judge_python="$(python_for omni)"
subset=()
if [[ -n "${1:-}" ]]; then subset=(--rows "$1"); fi
run="$(new_run omni)"
echo "Omni run: $run"
"$data_python" "$EVAL_DIR/editbench/prepare.py" omni --dataset "$DATASET" --cache "$CACHE" \
    --candidates "$PREDICTIONS" --out "$run/cases.jsonl" "${subset[@]}"
"$judge_python" "$EVAL_DIR/editbench/omni/score.py" --cases "$run/cases.jsonl" \
    --weights "$JUDGE_WEIGHTS" --out "$run/scores"
"$judge_python" "$EVAL_DIR/editbench/omni/summarize.py" --cases "$run/cases.jsonl" \
    --scores "$run/scores" --out "$run/tables"
echo "Summary: $run/tables/by_model.csv"
