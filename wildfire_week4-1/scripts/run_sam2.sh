#!/bin/bash
#SBATCH --job-name=wf4_sam2
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gpus=a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --time=08:00:00
#SBATCH --array=0-7%4
#SBATCH --output=logs/sam2-%A_%a.out
#SBATCH --error=logs/sam2-%A_%a.err
set -euo pipefail
# Submit from wildfire_week4-1 after creating logs/.
module load anaconda3/2023.09-0
ROOT="/scratch/$USER/wildfire"
W4="${WEEK4_DIR:-$SLURM_SUBMIT_DIR}"
PYTHON="${SAM2_PYTHON:-$ROOT/envs/sam2/bin/python}"
: "${FIGLIB_IMAGES:?Set FIGLIB_IMAGES to the directory containing sequence folders}"
: "${SAM2_CHECKPOINT:?Set SAM2_CHECKPOINT to the downloaded .pt checkpoint}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HUB_OFFLINE=1
"$PYTHON" -B -I "$W4/scripts/propagate_sam2.py" \
  --images-root "$FIGLIB_IMAGES" --checkpoint "$SAM2_CHECKPOINT" \
  --output "${SAM2_OUTPUT:-$W4/outputs/sam2_backward}" \
  --work-dir "${SLURM_TMPDIR:-$ROOT/sam2_tmp}" \
  --shard-index "${SLURM_ARRAY_TASK_ID:-0}" \
  --num-shards "${SAM2_SHARDS:-8}" "$@"
