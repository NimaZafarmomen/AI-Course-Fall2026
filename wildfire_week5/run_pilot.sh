#!/usr/bin/env bash
set -euo pipefail
cd /home/csusant/WildfireVLM/AI-Course-Fall2026
export PYTHONPATH=/tmp/wildfire_week5_deps
export TORCH_DISABLE_NATIVE_JIT=1 HF_HUB_OFFLINE=1
PY=/scratch/csusant/wildfire/envs/vlm/bin/python
for trial in lr1 lr2; do
  "$PY" -m llamafactory.launcher "wildfire_week5/configs/pilot_B_${trial}.yaml" > "wildfire_week5/logs/pilot_B_${trial}_train.log" 2>&1
  "$PY" wildfire_week5/pilot_eval.py --adapter "wildfire_week5/runs/pilot_B_${trial}" --out "wildfire_week5/runs/pilot_B_${trial}_eval" > "wildfire_week5/logs/pilot_B_${trial}_eval.log" 2>&1
done
