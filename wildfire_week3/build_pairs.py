#!/usr/bin/env python3
"""Build NOW/BEFORE pair tables for the frozen 500-image manifest, with substitution/skip logs.

Usage: python3 -I build_pairs.py SEQ_ROOT MANIFEST OUT_DIR [--nonwild-tags CSV]
Writes OUT_DIR/pairs_k{1,3,5,10}.jsonl, temporal_log.csv, temporal_summary.json.
"""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import Counter
from temporal import TemporalLoader, KS
from temporal.loader import read_manifest

ap = argparse.ArgumentParser()
ap.add_argument("seq_root"); ap.add_argument("manifest"); ap.add_argument("out")
ap.add_argument("--nonwild-tags")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rows = read_manifest(a.manifest)
tags = {}
if a.nonwild_tags:
    tags = {r["image_id"]: int(r["nonwildfire"]) for r in csv.DictReader(open(a.nonwild_tags))}
L = TemporalLoader(a.seq_root, rows)
by = {}
for k in KS:
    with open(f"{a.out}/pairs_k{k}.jsonl", "w") as f:
        for r in rows:
            s = L.get(r["image_id"], k)
            if s:
                d = {x: getattr(s, x) for x in ("image_id", "sequence_id", "k", "now_path", "before_path",
                     "boxes", "minutes_since_visible_plume", "before_minutes_since_visible_plume",
                     "actual_gap_s", "status", "smoke")}
                d["nonwildfire"] = tags.get(r["image_id"], 0)
                f.write(json.dumps(d) + "\n")
with open(f"{a.out}/temporal_log.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["image_id", "k", "event", "before_file", "actual_gap_s", "requested_gap_s", "reason"])
    w.writeheader(); w.writerows(L.log)
summ = L.summary()
# skips split by smoke / negative for reporting
sk = Counter()
smoke = {r["image_id"]: r["smoke"] for r in rows}
for e in L.log:
    if e["event"] == "skipped": sk[(e["k"], "pos" if smoke[e["image_id"]] else "neg")] += 1
for k in KS: summ[f"k={k}"].update(skipped_positive=sk[(k, "pos")], skipped_negative=sk[(k, "neg")])
json.dump(summ, open(f"{a.out}/temporal_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
