#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
if (( $# > 1 )); then echo "Usage: bash run_metrics.sh [row-file]" >&2; exit 2; fi
check_editbench_inputs
data_python="$(python_for data)"
python="$(python_for metrics)"
subset=()
if [[ -n "${1:-}" ]]; then subset=(--rows "$1"); fi
run="$(new_run metrics)"
echo "Quantitative run: $run"
bench="$EVAL_DIR/editbench"
"$data_python" "$bench/prepare.py" objective --dataset "$DATASET" --cache "$CACHE" \
    --candidates "$PREDICTIONS" --out "$run/cases.jsonl" "${subset[@]}"

predictions="$(cd "$PREDICTIONS" && pwd)"
model="$(basename "$predictions")"
text_args=()
needs_text="$("$python" - "$bench/objective" "$run/cases.jsonl" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from inputs import needs_transcript, read_samples

print(int(any(needs_transcript(row) for row in read_samples(Path(sys.argv[2])))))
PY
)"
if [[ "$needs_text" == 1 ]]; then
    [[ -d "$ASR" && -d "$ALIGNER" ]] || { echo "Install the speech models first: bash setup.sh metrics" >&2; exit 1; }
    transcribe=("$python" "$bench/objective/transcribe.py" --manifest "$run/cases.jsonl" --asr "$ASR" --aligner "$ALIGNER")
    "${transcribe[@]}" --gt --audio-root "$CACHE" --out "$run/gt.json"
    "${transcribe[@]}" --candidate "$predictions" --out "$run/transcripts/$model.json"
    text_args=(--gt-transcripts "$run/gt.json" --transcripts "$run/transcripts")
fi
"$python" "$bench/objective/evaluate.py" --manifest "$run/cases.jsonl" --audio-root "$CACHE" \
    --candidates "$(dirname "$predictions")" --models "$model" --out "$run/tables" "${text_args[@]}"
echo "Summary: $run/tables/summary.csv"
