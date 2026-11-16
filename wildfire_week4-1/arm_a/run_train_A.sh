#!/bin/bash
#SBATCH --job-name=wf4_arm_a
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gpus=a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --time=08:00:00
#SBATCH --output=logs/arm_a-%j.out
#SBATCH --error=logs/arm_a-%j.err
set -euo pipefail
module load anaconda3/2023.09-0
: "${A_CONFIG:?Set A_CONFIG to the prepared training YAML}"
: "${LLAMAFACTORY_CLI:?Set LLAMAFACTORY_CLI to the LLaMA-Factory executable}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
"$LLAMAFACTORY_CLI" train "$A_CONFIG"
