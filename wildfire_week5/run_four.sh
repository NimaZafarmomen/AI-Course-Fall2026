#!/usr/bin/env bash
set -u
cd /home/csusant/WildfireVLM/AI-Course-Fall2026
export PYTHONPATH=/tmp/wildfire_week5_deps
export TORCH_DISABLE_NATIVE_JIT=1 HF_HUB_OFFLINE=1
PY=/scratch/csusant/wildfire/envs/vlm/bin/python
run_queue() {
  local gpu=$1 arm
  shift
  export CUDA_VISIBLE_DEVICES="$gpu"
  for arm in "$@"; do
    if "$PY" -m llamafactory.launcher "wildfire_week5/configs/full_${arm}_lr2.yaml" > "wildfire_week5/logs/full_${arm}_lr2_train.log" 2>&1; then
      echo "$arm training complete"
      if [ -f "wildfire_week5/runs/full_${arm}_lr2/adapter_model.safetensors" ]; then
        "$PY" wildfire_week5/eval_four.py --arm "$arm" --adapter "wildfire_week5/runs/full_${arm}_lr2" --out "wildfire_week5/runs/full_${arm}_lr2_dev" > "wildfire_week5/logs/full_${arm}_lr2_eval.log" 2>&1 && echo "$arm evaluation complete" || echo "$arm evaluation failed"
      fi
    else
      echo "$arm training failed"
    fi
  done
}
run_queue 0 A D & p1=$!
run_queue 1 B E & p2=$!
wait "$p1"
wait "$p2"
