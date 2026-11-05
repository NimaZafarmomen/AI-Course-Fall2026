#!/usr/bin/env python3
"""Step 1: draw a random reference gap for every eligible train/val NOW frame and score the visual change.

Run (needs numpy, Pillow, OpenCV, e.g. envs/vlm):
    python scripts/score_pair_change.py --out hardneg/pair_scores.jsonl

Eligible NOW frames (train and val only; the test split is never read):
  * split in {train, val}; sequence is one of the included-298 sequences (all_frames.jsonl)
  * not tagged non-wildfire, no quality flag (night / monochrome / mislabeled)
  * smoke NOW  = human-boxed positive (bbox_status == "annotated")
  * clean NOW  = pre-plume negative (minutes_since_visible_plume < 0, smoke False)
Unboxed smoke frames are never used as NOW frames or as negatives.

Reference gap: per NOW frame a seeded permutation of 1..10 minutes is tried in order, and the first
gap that the Week 3 loader rule can serve is used (exact t-k +-10 s, else the nearest earlier frame within
one minute, else the next gap in the permutation). The reference must itself be unflagged, not a
non-wildfire frame, and have a signed plume offset. The draw depends only on (seed, image_id).

Change score: Week 3 `change_mask` (per-channel histogram matching of BEFORE onto NOW, Gaussian blur,
|diff| >= 25, open/close, blobs >= 0.02% of the image) on 512-px-wide copies. `changed_fraction` is the
share of pixels inside the mask. `shift_px` is the phase-correlation translation (in 512-px units) so
that camera motion can be told apart from scene change.
"""
import argparse, hashlib, json, random, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "wildfire_week3"))
from temporal.loader import TemporalLoader            # noqa: E402  (reference rule reused as is)
from temporal.inputs import change_mask               # noqa: E402

META = REPO / "wildfire_week3/week3_a100/metadata"
SEQ_ROOT = Path("/scratch/mengelh/Wildfire VLM/data/figlib/seq")
GAPS = tuple(range(1, 11))
W_SCORE = 512


def load_small(path):
    from PIL import Image
    im = Image.open(path)
    im.draft("RGB", (W_SCORE, W_SCORE * 3 // 4))
    im = im.convert("RGB")
    h = round(im.height * W_SCORE / im.width)
    return im if im.size == (W_SCORE, h) else im.resize((W_SCORE, h), Image.BILINEAR)


def score(now_path, ref_path):
    import cv2, numpy as np
    now, ref = load_small(now_path), load_small(ref_path)
    mask, contours, _ = change_mask(now, ref)
    areas = [cv2.contourArea(c) for c in contours]
    g = lambda im: np.float32(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY))
    (dx, dy), _ = cv2.phaseCorrelate(g(ref), g(now))
    return {"changed_fraction": float((mask > 0).mean()), "n_regions": len(contours),
            "largest_region_fraction": float(max(areas, default=0.0) / mask.size),
            "shift_px": float((dx * dx + dy * dy) ** 0.5)}


def gap_order(seed, image_id):
    h = int.from_bytes(hashlib.sha256(f"{seed}|{image_id}".encode()).digest()[:8], "big")
    order = list(GAPS)
    random.Random(h).shuffle(order)
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: only score this many pairs")
    a = ap.parse_args()

    frames = [json.loads(l) for l in open(META / "all_frames.jsonl")]
    by_id = {f["image_id"]: f for f in frames}
    loader = TemporalLoader(SEQ_ROOT)
    usable = lambda f: not f["quality_flags"] and not f["nonwildfire"]

    out, n_skip = [], 0
    nows = [f for f in frames if f["split"] in ("train", "val") and usable(f) and (
        (f["smoke"] and f["bbox_status"] == "annotated") or
        (not f["smoke"] and f["minutes_since_visible_plume"] < 0))]
    nows.sort(key=lambda f: f["image_id"])
    for f in nows:
        ts = f["timestamp_utc"]
        chosen = None
        for k in gap_order(a.seed, f["image_id"]):
            ref, status = loader.reference(f["sequence_id"], ts, k)
            if ref is None:
                continue
            r = by_id.get(f"figlib:{f['sequence_id']}/{ref[2]}")
            if r is None or not usable(r) or r["split"] != f["split"]:
                continue
            chosen = (k, status, ref, r)
            break
        if chosen is None:
            n_skip += 1
            continue
        k, status, ref, r = chosen
        sd = SEQ_ROOT / f["sequence_id"]
        row = {"image_id": f["image_id"], "sequence_id": f["sequence_id"], "event_id": f["event_id"],
               "split": f["split"], "smoke": f["smoke"], "k": k, "ref_status": status,
               "actual_gap_s": ts - ref[0], "ref_image_id": r["image_id"], "ref_smoke": r["smoke"],
               "now_minutes": f["minutes_since_visible_plume"], "ref_minutes": r["minutes_since_visible_plume"],
               "now_path": str(sd / f["image_id"].rsplit("/", 1)[1]), "ref_path": str(sd / ref[2])}
        out.append(row)
    print(f"eligible NOW frames {len(nows)}, no usable reference {n_skip}, pairs {len(out)}", flush=True)
    if a.limit:
        out = out[:a.limit]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for i, row in enumerate(out):
            row.update(score(row["now_path"], row["ref_path"]))
            fh.write(json.dumps(row) + "\n")
            if i % 500 == 0:
                print(i, len(out), flush=True)


if __name__ == "__main__":
    main()
