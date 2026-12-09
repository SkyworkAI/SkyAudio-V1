#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
python="$(python_for mmae)"
exec "$python" "$EVAL_DIR/mmae/run.py" --work-dir "$WORK_DIR/mmae" "$@"
