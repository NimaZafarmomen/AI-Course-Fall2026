#!/usr/bin/env python3
"""Headline numbers with and without the 35 non-wildfire images ('_house_' / VEGMGMT).

Reads per_image_metrics.csv written by `python -m wildfire.evaluate` and the tag file.
Usage: python3 -I with_without_nonwild.py PER_IMAGE_CSV TAGS_CSV OUT_CSV
"""
import csv, sys
from collections import defaultdict
per, tags, out = sys.argv[1:4]
tag = {r["image_id"]: int(r["nonwildfire"]) for r in csv.DictReader(open(tags))}
rows = list(csv.DictReader(open(per)))
def f(x): return None if x in ("", None) else float(x)
def b(x): return x in ("True", "1")
res = []
groups = defaultdict(list)
for r in rows: groups[(r["model"], r["prompt"])].append(r)
for (model, prompt), rs in sorted(groups.items()):
    for label, keep in (("all", lambda r: True), ("wildfire_only", lambda r: not tag[r["image_id"]])):
        s = [r for r in rs if keep(r)]
        pos = [r for r in s if f(r["iou"]) is not None]
        neg = [r for r in s if r["smoke"] in ("False", "0")]
        m = lambda xs: sum(xs) / len(xs) if xs else None
        res.append({"model": model, "prompt": prompt, "subset": label, "n": len(s), "n_pos_scored": len(pos), "n_neg": len(neg),
                    "miou_positive": m([f(r["iou"]) for r in pos]),
                    "classification_accuracy": m([b(r["classification_correct"]) for r in s]),
                    "box_presence_accuracy": m([b(r["box_presence_correct"]) for r in s]),
                    "false_positive_rate_negatives": m([b(r["box_presence_correct"]) is False for r in neg if r["negative_false_positive"] != ""])})
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(res[0])); w.writeheader(); w.writerows(res)
for r in res: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
