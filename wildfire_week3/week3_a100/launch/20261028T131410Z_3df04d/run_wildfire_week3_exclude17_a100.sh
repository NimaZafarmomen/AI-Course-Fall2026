#!/bin/bash
# Run this submission helper with bash, NOT sbatch.
# It calls sbatch for the GPU stages and their CPU dependencies.
# Usage: bash run_wildfire_week3_exclude17_a100.sh prepare
#        bash run_wildfire_week3_exclude17_a100.sh submit
#        bash run_wildfire_week3_exclude17_a100.sh status
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false

if [[ "${1:-}" == "--worker" ]]; then
    [[ $# == 6 ]] || { echo 'ERROR: Invalid worker arguments.' >&2; exit 2; }
    [[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'ERROR: No Slurm allocation.' >&2; exit 2; }
    SCRIPT_PATH="$2"
    PROJECT_DIR="$3"
    RESULTS_DIR="$4"
    ACTION="$5"
    MODEL="$6"
    cd -- "$PROJECT_DIR"
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
    exec "$PROJECT_DIR/.venv-week3/bin/python" -u "$SCRIPT_PATH" worker \
        --project "$PROJECT_DIR" --results "$RESULTS_DIR" \
        --job-action "$ACTION" --model "$MODEL"
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR="${WORKDIR:-$PWD}"
cd -- "$PROJECT_DIR"
PROJECT_DIR="$PWD"
PYTHON_BIN="$PROJECT_DIR/.venv-week3/bin/python"
[[ -x "$PYTHON_BIN" ]] || {
    echo 'ERROR: Run from /home/nzafarm/results2/AgenticAI with the existing .venv-week3.' >&2
    exit 1
}
[[ -f "$SCRIPT_DIR/wildfire_week3_exclude17_a100.py" ]] || {
    echo 'ERROR: Keep wildfire_week3_exclude17_a100.py beside this .sh file.' >&2; exit 1;
}
ACTION="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
exec "$PYTHON_BIN" -u "$SCRIPT_DIR/wildfire_week3_exclude17_a100.py" "$ACTION" \
    --project "$PROJECT_DIR" --shell-script "$SCRIPT_DIR/run_wildfire_week3_exclude17_a100.sh" "$@"
