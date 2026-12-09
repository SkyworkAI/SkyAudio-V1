# Shared paths for the evaluation launchers.
EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${SKYAUDIO_WORK_DIR:-$(dirname "$EVAL_DIR")/work}"
mkdir -p "$WORK_DIR"
WORK_DIR="$(cd "$WORK_DIR" && pwd)"
if [[ -f "$WORK_DIR/evaluation.env" ]]; then
    set -a
    source "$WORK_DIR/evaluation.env"
    set +a
fi
DATASET="${DATASET_DIR:-$WORK_DIR/dataset}"
EDITBENCH_CSV_SHA256="abea7cbd1cf8ea2beb4805feb94140ff7752908b20e5289100e6341213cec372"
MODEL_DIR="$WORK_DIR/models"
JUDGE_WEIGHTS="${JUDGE_WEIGHTS:-$MODEL_DIR/Qwen3-Omni-30B-A3B-Instruct}"
ASR="${ASR:-$MODEL_DIR/Qwen3-ASR-1.7B}"
ALIGNER="${ALIGNER:-$MODEL_DIR/Qwen3-ForcedAligner-0.6B}"
CACHE="$WORK_DIR/audio"
PREDICTIONS="${PREDICTIONS_DIR:-$WORK_DIR/predictions/submission}"

python_for() {
    local interpreter="$WORK_DIR/envs/$1/bin/python"
    if [[ ! -x "$interpreter" ]]; then
        echo "Set up this environment first: bash setup.sh $1" >&2
        return 1
    fi
    printf '%s\n' "$interpreter"
}

check_editbench_dataset() {
    local manifest="$DATASET/metadata/benchmark.csv"
    local python
    python="$(python_for data)" || return 1
    if [[ ! -f "$manifest" ]] || ! "$python" - "$manifest" "$EDITBENCH_CSV_SHA256" <<'PY'
import hashlib
import sys

with open(sys.argv[1], "rb") as manifest:
    digest = hashlib.file_digest(manifest, "sha256").hexdigest()
sys.exit(digest != sys.argv[2])
PY
    then
        echo "Expected the 2,220-request SkyAudio-EditBench release in $DATASET. Check DATASET_DIR." >&2
        return 1
    fi
}

check_editbench_inputs() {
    check_editbench_dataset || return 1
    [[ -d "$PREDICTIONS" ]] || { echo "Place audio files named by CSV row number in $PREDICTIONS first." >&2; return 1; }
}

new_run() {
    mkdir -p "$WORK_DIR/runs"
    mktemp -d "$WORK_DIR/runs/$1.XXXXXX"
}
