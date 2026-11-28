#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-/scratch/csusant/wildfire/envs/vlm/bin/python}
export PYTHONPATH=${PYTHONPATH:-/tmp/wildfire_week5_deps}
export TORCH_DISABLE_NATIVE_JIT=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
run_id=${1:?Provide a new unique run ID}
[[ "$run_id" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid run ID' >&2; exit 2; }
root="$(pwd)/wildfire_week5/retraining/$run_id"
mkdir -p "$(dirname "$root")"
mkdir "$root" || { echo 'Run ID already exists; refusing to overwrite' >&2; exit 1; }
mkdir "$root/configs" "$root/logs" "$root/runs"
for arm in A B D E; do
  sed "s|^output_dir:.*|output_dir: $root/runs/$arm|" "wildfire_week5/configs/full_${arm}_lr2.yaml" > "$root/configs/$arm.yaml"
done
pids=()
gpu=0
for arm in A B D E; do
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m llamafactory.launcher "$root/configs/$arm.yaml" > "$root/logs/$arm.log" 2>&1 &
  pids+=("$!")
  printf '%s GPU=%s PID=%s started=%s\n' "$arm" "$gpu" "$!" "$(date -u +%FT%TZ)" >> "$root/launch.txt"
  gpu=$((gpu + 1))
done
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then result=0; else result=$?; status=1; fi
  printf 'PID=%s exit=%s ended=%s\n' "${pids[$i]}" "$result" "$(date -u +%FT%TZ)" >> "$root/launch.txt"
done
exit "$status"
