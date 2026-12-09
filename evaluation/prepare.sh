#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
python="$(python_for data)"
case "${1:-both}" in
    both) snapshots=(omni metrics) ;;
    omni|metrics|full) snapshots=("$1") ;;
    *) echo "Usage: bash prepare.sh [omni|metrics|full] [row-file]" >&2; exit 2 ;;
esac
if (( $# > 2 )); then echo "Expected a snapshot and an optional file of CSV row numbers." >&2; exit 2; fi

if [[ -z "${DATASET_DIR:-}" ]]; then
    "$python" - "$DATASET" "$EDITBENCH_CSV_SHA256" <<'PY'
import hashlib
import sys
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

repo = "Skywork/SkyAudio-EditBench"
revision = HfApi().dataset_info(repo).sha
manifest = hf_hub_download(repo, "metadata/benchmark.csv", repo_type="dataset", revision=revision)
with open(manifest, "rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != sys.argv[2]:
        sys.exit("The Hub snapshot does not match this evaluator. Set DATASET_DIR to the matching 2,220-request release.")
snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=sys.argv[1])
PY
fi
check_editbench_dataset
input_args=(--dataset "$DATASET" --cache "$CACHE")
if [[ -n "${2:-}" ]]; then input_args+=(--rows "$2"); fi
run="$(new_run inputs)"
for snapshot in "${snapshots[@]}"; do
    out="$run/$snapshot.jsonl"
    "$python" "$EVAL_DIR/editbench/prepare.py" inputs --snapshot "$snapshot" \
        "${input_args[@]}" --out "$out"
    echo "Model inputs: $out"
done
echo "If the API rejects an audio submission, try converting the source to a 48 kHz stereo WAV file with 32-bit floating-point PCM and resubmitting it. For mono input, copy the samples to both channels at the original level."
