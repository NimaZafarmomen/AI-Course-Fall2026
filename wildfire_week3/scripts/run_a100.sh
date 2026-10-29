#!/bin/bash
#SBATCH --job-name=wildfire_rerun
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48gb
#SBATCH --gpus=a100:1
#SBATCH --time=12:00:00
#SBATCH --output=wildfire-rerun-%j.out
#SBATCH --error=wildfire-rerun-%j.err

# Submit from the Week3 directory:
# sbatch scripts/run_a100.sh stage_a 3b /absolute/path/to/new_run/config.json
set -euo pipefail
if [ "$#" -ne 3 ]; then
    echo "Usage: sbatch scripts/run_a100.sh stage_a|stage_b|baseline_t0 3b|7b CONFIG" >&2
    exit 2
fi
case "$1" in stage_a|stage_b|baseline_t0) ;; *) echo "Invalid GPU action" >&2; exit 2;; esac
case "$2" in 3b|7b) ;; *) echo "Model must be 3b or 7b" >&2; exit 2;; esac
[ -n "${SLURM_JOB_ID:-}" ] || { echo "Submit this file with sbatch." >&2; exit 2; }
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR}}"
cd "$PROJECT_DIR"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/.venv-week3/bin/python}"
[ -x "$PYTHON_BIN" ] || { echo "Missing inference environment: $PYTHON_BIN" >&2; exit 1; }
[ -f scripts/run_week3.py ] || { echo "Submit from the Week3 directory, or set PROJECT_DIR." >&2; exit 1; }
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
exec "$PYTHON_BIN" -u scripts/run_week3.py "$1" --model "$2" --config "$3"
