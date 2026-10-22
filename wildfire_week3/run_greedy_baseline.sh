#!/bin/bash
#SBATCH --job-name=greedy500
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --gpus=a100:1
#SBATCH --time=12:00:00
# Usage: sbatch run_greedy_baseline.sh MODEL(3b|7b)
ROOT="/scratch/mengelh/Wildfire VLM"; W3="$ROOT/AI-Course-Fall2026/wildfire_week3"
export HF_HUB_OFFLINE=1
"$ROOT/envs/vlm/bin/python" -I "$W3/run_greedy_baseline.py" $1 "$W3/runs/greedy/$1"
