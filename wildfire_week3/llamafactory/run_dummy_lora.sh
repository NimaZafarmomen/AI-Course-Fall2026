#!/bin/bash
#SBATCH --job-name=lf_dummy
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --gpus=a100:1
#SBATCH --time=00:30:00
ROOT="/scratch/mengelh/Wildfire VLM"
cd "$ROOT/third_party_LLaMA-Factory"
export HF_HUB_OFFLINE=1 DISABLE_VERSION_CHECK=1
"$ROOT/envs/lf/bin/python" -c "import torch;print('cuda',torch.cuda.is_available(),torch.__version__)"
"$ROOT/envs/lf/bin/llamafactory-cli" train "$ROOT/AI-Course-Fall2026/wildfire_week3/llamafactory/qwen25vl3b_dummy_lora.yaml"
echo "EXIT $?"; ls "$ROOT/lf_dummy_run/out"
