#!/usr/bin/env python3
"""Greedy (temperature 0) single-image baseline on the frozen 500, via the unchanged Week 2 inference code.

Only differences from the Week 2 run: temperature 0, image_path remapped to the local FIgLib folder
(every image's sha256 is verified against the frozen manifest by infer.py), and the model is loaded from
a local folder. Usage: run_greedy_baseline.py MODEL(3b|7b) OUT_DIR
"""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "wildfire_week2"))
from wildfire import infer

model, out = sys.argv[1], sys.argv[2]
seq = ROOT / "data/figlib/seq"
src = HERE.parent / "wildfire_week2/manifests/figlib500.jsonl"
loc = HERE / "outputs/figlib500.local_paths.jsonl"
rows = [json.loads(l) for l in open(src)]
for r in rows:
    r["image_path"] = str(seq / r["sequence_id"] / os.path.basename(r["image_path"]))
loc.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
infer.MODELS = {"3b": str(ROOT / "models/Qwen2.5-VL-3B-Instruct"), "7b": str(ROOT / "models/Qwen2.5-VL-7B-Instruct")}
sys.argv = ["infer", "--manifest", str(loc), "--model", model, "--output", out, "--temperature", "0",
            "--offline", "--prompts", str(HERE.parent / "wildfire_week2/data/prompts/prompts.json")]
infer.main()
