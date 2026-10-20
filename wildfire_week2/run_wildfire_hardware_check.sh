#!/bin/bash
#SBATCH --job-name=wildfire_debug
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48gb
#SBATCH --gpus=a100:1
#SBATCH --time=01:00:00
#SBATCH --output=wildfire-debug-%j.out
#SBATCH --error=wildfire-debug-%j.err

# Hardware / parser check only. Five images per model, 30 requests total.
# This uses the inference module's existing --allow-provisional debug mode.
# It does not edit the event map, create a train/validation/test partition,
# freeze the 500-image benchmark, compute benchmark metrics, or submit full runs.
# Both run.json files retain config.provisional=true.
# Put alongside wildfire_one_cell.py, then: sbatch run_wildfire_hardware_check.sh
set -euo pipefail

WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$WORKDIR"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export HF_HOME="${HF_HOME:-$WORKDIR/.cache/huggingface}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

PYTHON_BIN="$WORKDIR/.venv/bin/python"
[ -x "$PYTHON_BIN" ] || { echo "ERROR: Missing project .venv" >&2; exit 1; }
[ -f wildfire_one_cell.py ] || { echo "ERROR: Missing wildfire_one_cell.py" >&2; exit 1; }

"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import importlib.util
import json
import sys

project = Path.cwd()
spec = importlib.util.spec_from_file_location("wildfire_launcher", project / "wildfire_one_cell.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
code_dir = launcher.materialize(project)
sys.path.insert(0, str(code_dir))
from wildfire.common import read_jsonl, sha256_file, smoke_bin, validate_manifest, write_json, write_jsonl

rows = read_jsonl(project / "manifests/figlib.jsonl")
validate_manifest(rows)
eligible = [r for r in rows if not r.get("quality_flags") and
            (not r["smoke"] or (r.get("bbox_status") == "annotated" and r.get("boxes")))]
ordered = sorted(eligible, key=lambda r: (-r["width"] * r["height"], r["image_id"]))
chosen, selected_hashes = [], set()
for positive, count in ((True, 3), (False, 2)):
    pool = [r for r in ordered if r["smoke"] == positive]
    used_sequences = set()
    selected = []
    # Prefer different sequences at the largest available source resolutions.
    for require_new_sequence in (True, False):
        for row in pool:
            if len(selected) == count:
                break
            if require_new_sequence and row["sequence_id"] in used_sequences:
                continue
            checksum = sha256_file(row["image_path"])
            if checksum in selected_hashes:
                continue
            selected_hashes.add(checksum)
            used_sequences.add(row["sequence_id"])
            selected.append(dict(row, sha256=checksum, smoke_bin=smoke_bin(row),
                                 group_verified=False, provisional_grouping=True,
                                 split="test", purpose="hardware_debug_only_not_a_heldout_benchmark"))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError(f"Need {count} distinct images with smoke={positive}")
    chosen.extend(selected)

debug = project / "debug/hardware_check_v1"
debug.mkdir(parents=True, exist_ok=True)
manifest = debug / "images5.jsonl"
if manifest.exists() and read_jsonl(manifest) != chosen:
    raise RuntimeError("Debug selection changed; retain the old folder and use a new debug folder.")
write_jsonl(manifest, chosen)
write_json(debug / "protocol.json", {
    "purpose": "Hardware and output-format debugging only; no reportable benchmark metrics",
    "provisional": True,
    "selection": "3 annotated positives and 2 negatives, largest source resolutions first; prefer distinct sequences",
    "source_manifest_sha256": sha256_file(project / "manifests/figlib.jsonl"),
    "debug_manifest_sha256": sha256_file(manifest),
    "note": "split=test is required by the inference API. No scientific held-out partition was established.",
    "images": [{k: r[k] for k in ("image_id", "width", "height", "smoke", "smoke_bin")} for r in chosen],
})
(debug / "code_dir.txt").write_text(str(code_dir))
print("Prepared five PROVISIONAL images for hardware debugging only:")
for r in chosen:
    print(r["image_id"], f'{r["width"]}x{r["height"]}', "smoke=" + str(r["smoke"]))
PY

export PYTHONPATH
PYTHONPATH=$(< debug/hardware_check_v1/code_dir.txt)
if [ "${PREPARE_ONLY:-0}" = 1 ]; then
    echo "Debug preparation complete. No models ran."
    exit 0
fi

nvidia-smi
"$PYTHON_BIN" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable. Submit this script with sbatch.")
print("GPU:", torch.cuda.get_device_name(0))
print("GPU memory GiB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
PY

for MODEL_SIZE in 3b 7b; do
    "$PYTHON_BIN" -u -m wildfire.infer \
        --manifest debug/hardware_check_v1/images5.jsonl \
        --model "$MODEL_SIZE" \
        --output "runs/hardware_debug_v1/$MODEL_SIZE" \
        --allow-provisional --offline \
        --max-pixels 12845056 --min-pixels 3136 \
        --repetition-penalty 1.05 --temperature 0.5 --seed 42
    "$PYTHON_BIN" -m wildfire.preview \
        --manifest debug/hardware_check_v1/images5.jsonl \
        --run "runs/hardware_debug_v1/$MODEL_SIZE" \
        --n 5 --out "reports/hardware_debug_v1/$MODEL_SIZE"
done

echo "Both model checks completed. These are DEBUG outputs, not benchmark results."
echo "Responses: runs/hardware_debug_v1/{3b,7b}/predictions.jsonl"
echo "Visual checks: reports/hardware_debug_v1/{3b,7b}/"
echo "Complete the event-map review before freezing and running the 500-image baseline."
