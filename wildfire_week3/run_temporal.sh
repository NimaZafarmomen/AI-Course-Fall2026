#!/bin/bash
#SBATCH --job-name=temporal
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --gpus=a100:1
#SBATCH --time=12:00:00
# Usage: sbatch run_temporal.sh MODEL(3b|7b) MODE(two_image|side_by_side|overlay) K(1|3|5|10)
ROOT="/scratch/mengelh/Wildfire VLM"; W3="$ROOT/AI-Course-Fall2026/wildfire_week3"
M=$1; MODE=$2; K=$3
export HF_HUB_OFFLINE=1
"$ROOT/envs/vlm/bin/python" "$W3/infer_temporal.py" --pairs "$W3/outputs/temporal/pairs_k${K}.jsonl" \
  --mode "$MODE" --model "$M" --offline --model-path "$ROOT/models/$(case $M in 3b) echo Qwen2.5-VL-3B-Instruct;; 7b) echo Qwen2.5-VL-7B-Instruct;; esac)" --output "$W3/runs/temporal/${M}_${MODE}_k${K}"
