#!/usr/bin/env python3
"""Re-score saved SmokeBench-prompt outputs under two mistakes a naive evaluation could make.

  correct      coordinates in processor pixels, mapped back to the original image (our Week 2 policy)
  (a) norm01   coordinates read as normalized 0-1   -> multiplied by image width/height
  (a) norm1000 coordinates read as normalized 0-1000 -> /1000 * image width/height
  (b) unmapped coordinates on the processor's resized image used directly as original-image pixels

Same metric as Week 2: box-union IoU, mean over annotated smoke positives, invalid/empty -> 0.
Usage: python3 -I smokebench_gap.py OUT_JSON   (stdlib only; run from anywhere)
"""
import json, csv, sys
from pathlib import Path
W2 = Path(__file__).resolve().parents[2] / "wildfire_week2"
sys.path.insert(0, str(W2))
from wildfire.common import region_iou, rescale_boxes

man = {r["image_id"]: r for r in map(json.loads, open(W2 / "manifests/figlib500.jsonl"))}
tags = {r["image_id"]: int(r["nonwildfire"]) for r in csv.DictReader(
    open(Path(__file__).resolve().parents[1] / "outputs/manifest_nonwildfire_tags.csv"))}
pos = [i for i, r in man.items() if r["smoke"] and r["bbox_status"] == "annotated"]


def clip(boxes, w, h):
    out = []
    for x1, y1, x2, y2 in boxes:
        b = [min(max(x1, 0), w), min(max(y1, 0), h), min(max(x2, 0), w), min(max(y2, 0), h)]
        if b[2] > b[0] and b[3] > b[1]: out.append(b)
    return out


def variants(p):
    W, H, iw, ih = p["original_width"], p["original_height"], p["input_width"], p["input_height"]
    raw = p["boxes_input_pixels"] if p["parse_status"] == "ok" else []
    return {
        "correct": p["boxes_original_pixels"] if p["parse_status"] == "ok" else [],
        "a_norm01": clip([[x1 * W, y1 * H, x2 * W, y2 * H] for x1, y1, x2, y2 in raw], W, H),
        "a_norm1000": clip([[x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H] for x1, y1, x2, y2 in raw], W, H),
        "b_unmapped_resized": clip(raw, W, H)}


res = {}
for m in ("3b", "7b"):
    preds = {}
    for l in open(W2 / f"runs/baseline_native/{m}/predictions.jsonl"):
        r = json.loads(l)
        if r["task"] == "smokebench": preds[r["image_id"]] = r
    assert set(pos) <= set(preds)
    scores = {v: {} for v in ("correct", "a_norm01", "a_norm1000", "b_unmapped_resized")}
    for i in pos:
        for v, boxes in variants(preds[i]).items():
            scores[v][i] = region_iou(boxes, man[i]["boxes"])
    mean = lambda xs: sum(xs) / len(xs)
    res[m] = {}
    for v, d in scores.items():
        res[m][v] = {"mIoU_all_250": mean(list(d.values())),
                     "mIoU_wildfire_only": mean([x for i, x in d.items() if not tags.get(i)]),
                     "n_wildfire_only": sum(1 for i in d if not tags.get(i))}
    sc = [(p["input_width"] / p["original_width"], p["input_height"] / p["original_height"]) for p in (preds[i] for i in pos)]
    res[m]["resize_scale_ratio_range"] = {"x": [min(s[0] for s in sc), max(s[0] for s in sc)],
                                          "y": [min(s[1] for s in sc), max(s[1] for s in sc)]}
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
