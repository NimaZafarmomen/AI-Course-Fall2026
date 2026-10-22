#!/usr/bin/env python3
"""Render the three input modes for a few pairs into OUT_DIR for visual QA (CPU only).
Usage: python -I preview_inputs.py PAIRS_JSONL OUT_DIR [N]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from temporal.inputs import build_request
pairs, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
os.makedirs(out, exist_ok=True)
rows = [json.loads(l) for l in open(pairs)]
pos = [r for r in rows if r["smoke"]][::max(1, len([r for r in rows if r["smoke"]]) // (n // 2 or 1))][: n // 2]
neg = [r for r in rows if not r["smoke"]][:: max(1, len([r for r in rows if not r["smoke"]]) // (n // 2 or 1))][: n // 2]
for i, r in enumerate(pos + neg):
    now, before = Image.open(r["now_path"]), Image.open(r["before_path"])
    for mode in ("side_by_side", "overlay"):
        q = build_request(mode, now, before, r["k"], "BOX.")
        im = q.images[0]; im.thumbnail((1600, 1600))
        im.save(f"{out}/{i:02d}_{'pos' if r['smoke'] else 'neg'}_{mode}_k{r['k']}.jpg", quality=85)
        if mode == "overlay": print(r["image_id"], q.extra["n_regions"], round(q.extra["changed_fraction"], 4))
