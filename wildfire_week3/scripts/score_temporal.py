#!/usr/bin/env python3
"""Score temporal runs and compare each with the greedy single-image baseline on the SAME images.

Per run (model, mode, k, prompt) the scored images are the pairs that exist for that k (skipped images
are not in the run). The baseline is restricted to exactly those images, so deltas are matched.
Metrics follow Week 2: mIoU = box-union IoU over annotated smoke positives (empty/invalid -> 0);
false-positive rate = share of smoke-free images with any box; presence accuracy = (any box) == smoke.
Every metric is reported for all images and without the 35 non-wildfire images, overall and by size bin.

Usage: python3 -I score_temporal.py RUNS_DIR BASELINE_PER_IMAGE_CSV OUT_DIR
  RUNS_DIR contains <model>_<mode>_k<k>/{run.json,predictions.jsonl}
"""
import csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
W3, W2 = HERE.parent, HERE.parents[1] / "wildfire_week2"
sys.path.insert(0, str(W2))
from wildfire.common import region_iou

runs_dir, base_csv, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
man = {r["image_id"]: r for r in map(json.loads, open(W2 / "manifests/figlib500.jsonl"))}
tags = {r["image_id"]: int(r["nonwildfire"]) for r in csv.DictReader(open(W3 / "outputs/manifest_nonwildfire_tags.csv"))}
BINS = ["Very Small", "Small", "Medium", "Large", "Very Large"]
mean = lambda xs: sum(xs) / len(xs) if xs else None
sub = lambda a, b: None if a is None or b is None else a - b

base = {}
for r in csv.DictReader(open(base_csv)):
    size = "3b" if "3B" in r["model"] else "7b"
    base[(size, r["prompt"], r["image_id"])] = {
        "iou": float(r["iou"]) if r["iou"] != "" else None,
        "fp": None if r["negative_false_positive"] == "" else int(float(r["negative_false_positive"])),
        "presence": r["box_presence_correct"] == "True"}


def temporal_record(p):
    gt = man[p["image_id"]]
    boxes = p["boxes_original_pixels"] if p["parse_status"] == "ok" else []
    positive = gt["smoke"] and gt["bbox_status"] == "annotated"
    return {"iou": region_iou(boxes, gt["boxes"]) if positive else None,
            "fp": int(bool(boxes)) if not gt["smoke"] else None,
            "presence": bool(boxes) == gt["smoke"]}


def agg(recs):
    pos = [r["iou"] for r in recs if r["iou"] is not None]
    neg = [r["fp"] for r in recs if r["fp"] is not None]
    return {"n": len(recs), "n_pos": len(pos), "n_neg": len(neg), "miou": mean(pos), "fp_rate": mean(neg),
            "presence_acc": mean([r["presence"] for r in recs])}


rows = []
for d in sorted(runs_dir.iterdir()):
    if not (d / "completion.json").exists(): continue          # only finished runs
    size, mode, kk = d.name.split("_", 1)[0], d.name.split("_", 1)[1].rsplit("_k", 1)[0], int(d.name.rsplit("_k", 1)[1])
    preds = [json.loads(l) for l in open(d / "predictions.jsonl")]
    for prompt in sorted({p["task"] for p in preds}):
        pp = [p for p in preds if p["task"] == prompt]
        trec = {p["image_id"]: temporal_record(p) for p in pp}
        for subset in ("all", "wildfire_only"):
            ids = [i for i in trec if subset == "all" or not tags[i]]
            for bin_name in ["Overall"] + BINS + ["No smoke"]:
                sel = [i for i in ids if bin_name == "Overall" or man[i]["smoke_bin"] == bin_name]
                if not sel: continue
                t, b = agg([trec[i] for i in sel]), agg([base[(size, prompt, i)] for i in sel])
                rows.append({"model": size, "mode": mode, "k": kk, "prompt": prompt, "subset": subset, "bin": bin_name,
                             **t, "base_miou": b["miou"], "base_fp_rate": b["fp_rate"], "base_presence_acc": b["presence_acc"],
                             "delta_miou": sub(t["miou"], b["miou"]), "delta_fp_rate": sub(t["fp_rate"], b["fp_rate"]),
                             "delta_presence_acc": sub(t["presence_acc"], b["presence_acc"])})
if rows:
    with open(out / "temporal_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
fmt = lambda x: "" if x is None else f"{x:+.3f}" if False else f"{x:.3f}"
lines = ["| Model | Prompt | Mode | k | n_pos / n_neg | mIoU | base mIoU | d mIoU | FP rate | base FP | d FP |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    if r["bin"] == "Overall" and r["subset"] == "all":
        lines.append(f"| {r['model']} | {r['prompt']} | {r['mode']} | {r['k']} | {r['n_pos']} / {r['n_neg']} | {fmt(r['miou'])} | {fmt(r['base_miou'])} | {r['delta_miou']:+.3f} | {fmt(r['fp_rate'])} | {fmt(r['base_fp_rate'])} | {r['delta_fp_rate']:+.3f} |")
(out / "temporal_summary.md").write_text("\n".join(lines) + "\n")
print(f"{len(rows)} rows from {len({(r['model'],r['mode'],r['k']) for r in rows})} finished runs")
