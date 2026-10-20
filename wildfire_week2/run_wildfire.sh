#!/bin/bash
#SBATCH --job-name=wildfire_bench
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48gb
#SBATCH --gpus=a100:1
#SBATCH --time=04:00:00
#SBATCH --output=wildfire-%j.out
#SBATCH --error=wildfire-%j.err

# After preparation, run from your project directory:
#   bash run_wildfire.sh submit
# It submits: smoke test of BOTH models -> separate 3B and 7B GPU jobs
# -> CPU evaluation after BOTH succeed. Models can run concurrently if scheduled.
# Plain sbatch run_wildfire.sh runs only the two-model smoke test.
set -euo pipefail

WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
cd "$WORKDIR" || { echo "ERROR: cannot cd to $WORKDIR" >&2; exit 1; }
WORKDIR="$PWD"
PYTHON_BIN="$WORKDIR/.venv/bin/python"
RUNNER="$WORKDIR/wildfire_one_cell.py"
RUN_ACTION="${RUN_ACTION:-smoke_test}"
OFFLINE="${OFFLINE:-1}"
MANIFEST="${MANIFEST:-manifests/figlib500.jsonl}"
RUN_DIR="${RUN_DIR:-runs/baseline_native}"
REPORT_DIR="${REPORT_DIR:-reports/baseline_native}"
MAX_PIXELS="${MAX_PIXELS:-12845056}"
MIN_PIXELS="${MIN_PIXELS:-3136}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.05}"
TEMPERATURE="${TEMPERATURE:-0.5}"
SEED="${SEED:-42}"

export WORKDIR OFFLINE MANIFEST RUN_DIR REPORT_DIR MAX_PIXELS MIN_PIXELS REPETITION_PENALTY TEMPERATURE SEED
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export HF_HOME="${HF_HOME:-$WORKDIR/.cache/huggingface}"

[ -f "$RUNNER" ] || { echo "ERROR: missing $RUNNER" >&2; exit 1; }
[ -x "$PYTHON_BIN" ] || { echo "ERROR: run wildfire_one_cell.py --action setup first." >&2; exit 1; }
case "$OFFLINE" in
    1) OFFLINE_FLAG="--offline" ;;
    0) OFFLINE_FLAG="--no-offline" ;;
    *) echo "ERROR: OFFLINE must be 0 or 1." >&2; exit 2 ;;
esac

if [ "${1:-}" = submit ] || [ "${1:-}" = submit_t0 ]; then
    command -v sbatch >/dev/null || { echo "ERROR: sbatch is unavailable." >&2; exit 1; }
    [ -f "$MANIFEST" ] || { echo "ERROR: review the event map and freeze the test sample first." >&2; exit 1; }
    [ -f data/prompts/prompts.json ] || { echo "ERROR: run --action prepare first." >&2; exit 1; }
    if [ "$1" = submit_t0 ]; then
        TEMPERATURE=0
        RUN_DIR="${RUN_DIR}_t0"
        REPORT_DIR="${REPORT_DIR}_t0"
        export TEMPERATURE RUN_DIR REPORT_DIR
    fi
    # Give every child the same declared settings/cache; each model writes its own directory.
    SCRIPT_PATH="$WORKDIR/run_wildfire.sh"
    parse_job_id() {
        local job="${1%%;*}"
        [[ "$job" =~ ^[0-9]+$ ]] || { echo "ERROR: unexpected sbatch result: $1" >&2; return 1; }
        printf '%s\n' "$job"
    }
    reply=$(sbatch --parsable --export=ALL,RUN_ACTION=smoke_test "$SCRIPT_PATH")
    SMOKE_JOB=$(parse_job_id "$reply")
    echo "Two-model smoke check: $SMOKE_JOB"
    reply=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$SMOKE_JOB" \
        --job-name=wildfire_3b --export=ALL,RUN_ACTION=run_3b "$SCRIPT_PATH")
    JOB_3B=$(parse_job_id "$reply")
    echo "3B model job: $JOB_3B (after smoke check)"
    reply=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$SMOKE_JOB" \
        --job-name=wildfire_7b --export=ALL,RUN_ACTION=run_7b "$SCRIPT_PATH")
    JOB_7B=$(parse_job_id "$reply")
    echo "7B model job: $JOB_7B (after smoke check; independent of 3B)"
    # A new stdin script requests CPU resources only; GPU directives above do not apply.
    reply=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$JOB_3B:$JOB_7B" \
        --job-name=wildfire_eval --partition="${EVAL_PARTITION:-work1}" \
        --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8gb --time=00:30:00 \
        --output=wildfire-eval-%j.out --error=wildfire-eval-%j.err --export=ALL <<'EVAL'
#!/bin/bash
set -euo pipefail
cd "${WORKDIR:?Missing project directory}"
export PYTHONUNBUFFERED=1
"$WORKDIR/.venv/bin/python" -u "$WORKDIR/wildfire_one_cell.py" \
    --project-dir "$WORKDIR" --action evaluate --manifest "$MANIFEST" \
    --run-dir "$RUN_DIR" --report-dir "$REPORT_DIR" 2>&1
EVAL
    )
    EVAL_JOB=$(parse_job_id "$reply")
    echo "CPU evaluation: $EVAL_JOB (after BOTH model jobs succeed)"
    echo "Outputs: $WORKDIR/$REPORT_DIR"
    echo "If a job times out, rerun this submission command to resume saved predictions."
    exit 0
fi

finish() {
    status=$?
    echo "End time: $(date) | Exit code: $status"
    if [ "$status" -ne 0 ]; then
        echo "Saved model responses are preserved. Fix the error and resume with identical settings."
    fi
}
trap finish EXIT

echo "Job ID: ${SLURM_JOB_ID:-interactive} | Node: $(hostname) | Start: $(date)"
echo "Directory: $WORKDIR | Action: $RUN_ACTION | Offline: $OFFLINE"
echo "Manifest: $MANIFEST | Responses: $RUN_DIR | Reports: $REPORT_DIR"
echo "Pixels: $MIN_PIXELS to $MAX_PIXELS | Repetition penalty: $REPETITION_PENALTY | Temperature: $TEMPERATURE"
case "$RUN_ACTION" in
    smoke_test|run_3b|run_7b|run_all|run_t0|evaluate|preview|tests|status) ;;
    *) echo "ERROR: Use setup/download preparation outside this inference job." >&2; exit 2 ;;
esac
"$PYTHON_BIN" --version
case "$RUN_ACTION" in
    smoke_test|run_3b|run_7b|run_all|run_t0)
        [ -f "$MANIFEST" ] || { echo "ERROR: review the event map and run --action freeze first." >&2; exit 1; }
        [ -f data/prompts/prompts.json ] || { echo "ERROR: run --action prepare first." >&2; exit 1; }
        nvidia-smi
        "$PYTHON_BIN" - <<'PY'
import torch, transformers
print("PyTorch:", torch.__version__, "| Transformers:", transformers.__version__)
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable in this Slurm allocation.")
print("GPU:", torch.cuda.get_device_name(0))
print("GPU memory (GiB):", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
PY
        ;;
esac
"$PYTHON_BIN" -u "$RUNNER" \
    --project-dir "$WORKDIR" --action "$RUN_ACTION" \
    --manifest "$MANIFEST" --run-dir "$RUN_DIR" --report-dir "$REPORT_DIR" \
    --max-pixels "$MAX_PIXELS" --min-pixels "$MIN_PIXELS" \
    --repetition-penalty "$REPETITION_PENALTY" --temperature "$TEMPERATURE" \
    --seed "$SEED" "$OFFLINE_FLAG" 2>&1

echo "Action $RUN_ACTION finished successfully."
