#!/usr/bin/env python3
"""Step 2: build the four change x smoke categories and the matching LLaMA-Factory datasets.

Run (after score_pair_change.py):
    python scripts/build_hardneg_datasets.py [--per-cat-train N] [--per-cat-val M]

Categories (smoke = what NOW shows, change = measured visual change between BEFORE and NOW):
    smoke_changed    NOW has a human-boxed plume,  changed_fraction >= T_HI
    smoke_unchanged  NOW has a human-boxed plume,  changed_fraction <= T_LO
    clean_changed    NOW is pre-plume (no smoke),  changed_fraction >= T_HI   <- HARD NEGATIVES
    clean_unchanged  NOW is pre-plume (no smoke),  changed_fraction <= T_LO   <- easy negatives
Pairs between T_LO and T_HI, and pairs with camera motion (shift_px > SHIFT_MAX), belong to no category.
T_HI / T_LO are percentiles of the TRAIN pre-plume scores only (val never sets a threshold). Train and
validation are mined and written separately; the test split is never read.

Outputs under hardneg/: pairs_{train,val}.jsonl (one row per sample, both formats share it),
lf/{two_image,single_frame}_{train,val}.json, lf/dataset_info.json, protocol.json.
"""
import argparse, hashlib, json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from reply_parser import parse_reply  # noqa: E402

META = REPO / "wildfire_week3/week3_a100/metadata"
PROMPTS = json.loads((REPO / "wildfire_week3/prompts/temporal_prompts.json").read_text())
CATS = ("smoke_changed", "smoke_unchanged", "clean_changed", "clean_unchanged")
HARD = "clean_changed"


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def category(r, t_lo, t_hi, shift_max):
    if r["shift_px"] > shift_max:
        return None
    c = r["changed_fraction"]
    state = "changed" if c >= t_hi else "unchanged" if c <= t_lo else None
    return None if state is None else ("smoke_" if r["smoke"] else "clean_") + state


def round_robin(rows, n, rng):
    """Pick n rows cycling over event groups, then over sequences inside each group (seeded)."""
    ev = defaultdict(lambda: defaultdict(list))
    for r in rows:
        ev[r["event_id"]][r["sequence_id"]].append(r)
    for e in ev.values():
        for s in e.values():
            rng.shuffle(s)
    events = sorted(ev)
    rng.shuffle(events)
    seq_order = {e: sorted(ev[e]) for e in events}
    for e in events:
        rng.shuffle(seq_order[e])
    out, turn = [], defaultdict(int)
    while len(out) < n and any(ev[e][s] for e in events for s in ev[e]):
        for e in events:
            seqs = seq_order[e]
            for _ in range(len(seqs)):
                s = seqs[turn[e] % len(seqs)]
                turn[e] += 1
                if ev[e][s]:
                    out.append(ev[e][s].pop())
                    break
            if len(out) >= n:
                break
    return out


# ---------- coordinate space the model sees under LLaMA-Factory + Qwen2.5-VL ----------------------
def model_size(w, h, max_pixels, factor=28):
    """LLaMA-Factory shrinks to image_max_pixels (int truncation), Qwen's processor then rounds to multiples of 28."""
    if w * h > max_pixels:
        f = math.sqrt(max_pixels / (w * h))
        w, h = int(w * f), int(h * f)
    return max(factor, round(w / factor) * factor), max(factor, round(h / factor) * factor)


def to_model_boxes(boxes, w, h, mw, mh):
    out = []
    for x1, y1, x2, y2 in boxes:
        b = [round(x1 * mw / w), round(y1 * mh / h), round(x2 * mw / w), round(y2 * mh / h)]
        b[2], b[3] = max(b[2], b[0] + 1), max(b[3], b[1] + 1)
        out.append(b)
    return out


# ---------- prompts and target replies -------------------------------------------------------------
def where(boxes, mw, mh):
    cx = sum((b[0] + b[2]) / 2 for b in boxes) / len(boxes) / mw
    cy = sum((b[1] + b[3]) / 2 for b in boxes) / len(boxes) / mh
    v = "upper" if cy < 1 / 3 else "lower" if cy > 2 / 3 else "middle"
    hz = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "centre"
    return "centre" if (v, hz) == ("middle", "centre") else f"{v} {hz}" if v != "middle" else hz


def prompt(fmt, k):
    if fmt == "two_image":
        return ("BEFORE:\n<image>\nNOW:\n<image>\n" + PROMPTS["two_image"].format(k=k) + " " + PROMPTS["change_first_steps"])
    return "<image>\n" + PROMPTS["single_frame"] + " " + PROMPTS["single_frame_steps"]


def reply(fmt, cat, row, mboxes, mw, mh):
    answer = json.dumps([{"bbox_2d": b, "label": "smoke"} for b in mboxes])
    if cat.startswith("smoke_"):
        loc = where(mboxes, mw, mh)
        if fmt == "two_image":
            s1 = (f"Step 1: A smoke-like region is visible in the {loc} of NOW, and smoke was already present in BEFORE."
                  if row["ref_smoke"] else
                  f"Step 1: A new region has appeared in the {loc} of NOW that is not in BEFORE.")
        else:
            s1 = f"Step 1: A region in the {loc} looks like a plume."
        s2 = " Step 2: It matches the description of smoke, a plume rising from a fixed point and expanding, so I treat it as smoke."
    elif fmt == "two_image":
        if cat == "clean_changed":
            s1 = "Step 1: Parts of the scene differ between BEFORE and NOW, but no region is a new plume rising from a fixed point."
            s2 = " Step 2: The differences are confusers and not smoke."
        else:
            s1 = "Step 1: Nothing new appeared between BEFORE and NOW."
            s2 = " Step 2: There is nothing to classify as smoke."
    else:
        s1 = "Step 1: No region looks like a new or growing plume."
        s2 = " Step 2: There is nothing to classify as smoke."
    return f"{s1}{s2} Step 3: {answer}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(REPO / "wildfire_week4-1/hardneg/pair_scores.jsonl"))
    ap.add_argument("--out", default=str(REPO / "wildfire_week4-1/hardneg"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lo-pct", type=float, default=0.50, help="T_LO = this percentile of train pre-plume scores")
    ap.add_argument("--hi-pct", type=float, default=0.90, help="T_HI = this percentile")
    ap.add_argument("--shift-max", type=float, default=2.0, help="phase-correlation shift (512-px units) above which a pair is camera motion")
    ap.add_argument("--per-cat-train", type=int, default=0, help="0 = balanced to the smallest category")
    ap.add_argument("--per-cat-val", type=int, default=0)
    ap.add_argument("--max-pixels", type=int, default=1003520, help="image_max_pixels in the LLaMA-Factory config")
    ap.add_argument("--image-root", default="", help="optional prefix replacing /scratch/mengelh/Wildfire VLM/data/figlib/seq")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "lf").mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in open(a.scores)]
    meta = {}
    for l in open(META / "all_frames.jsonl"):
        f = json.loads(l)
        if f["split"] in ("train", "val"):
            meta[f["image_id"]] = f
    for r in rows:
        f = meta[r["image_id"]]
        r.update(boxes=f["boxes"], width=f["width"], height=f["height"])

    base = [r["changed_fraction"] for r in rows if r["split"] == "train" and not r["smoke"] and r["shift_px"] <= a.shift_max]
    t_lo, t_hi = pct(base, a.lo_pct), pct(base, a.hi_pct)
    for r in rows:
        r["category"] = category(r, t_lo, t_hi, a.shift_max)

    avail = {s: Counter(r["category"] for r in rows if r["split"] == s) for s in ("train", "val")}
    protocol = {"seed": a.seed, "t_lo": t_lo, "t_hi": t_hi, "lo_pct": a.lo_pct, "hi_pct": a.hi_pct,
                "shift_max_px512": a.shift_max, "image_max_pixels": a.max_pixels,
                "threshold_basis": f"{len(base)} train pre-plume pairs with shift_px <= {a.shift_max}",
                "scored_pairs": dict(Counter(r["split"] for r in rows)),
                "camera_motion_excluded": {s: sum(1 for r in rows if r["split"] == s and r["shift_px"] > a.shift_max)
                                           for s in ("train", "val")},
                "available_by_category": {s: {c: avail[s][c] for c in CATS} | {"none (middle band)": avail[s][None]}
                                          for s in avail},
                "selected_by_category": {}, "hard_negatives": {}, "sources": {}}
    chosen_all = {}
    for split, req in (("train", a.per_cat_train), ("val", a.per_cat_val)):
        n = req or min(avail[split][c] for c in CATS)
        rng = random.Random(f"{a.seed}|{split}")
        chosen = []
        for c in CATS:
            pool = sorted((r for r in rows if r["split"] == split and r["category"] == c), key=lambda r: r["image_id"])
            chosen += round_robin(pool, n, rng)
        rng.shuffle(chosen)
        chosen_all[split] = chosen
        sel = Counter(r["category"] for r in chosen)
        protocol["selected_by_category"][split] = {c: sel[c] for c in CATS}
        hn = [r for r in chosen if r["category"] == HARD]
        protocol["hard_negatives"][split] = {
            "count": len(hn), "sequences": len({r["sequence_id"] for r in hn}), "event_groups": len({r["event_id"] for r in hn}),
            "gap_minutes": dict(sorted(Counter(r["k"] for r in hn).items())),
            "median_changed_fraction": sorted(r["changed_fraction"] for r in hn)[len(hn) // 2] if hn else None}
        protocol.setdefault("events", {})[split] = sorted({r["event_id"] for r in chosen})
        protocol.setdefault("gap_minutes_all", {})[split] = dict(sorted(Counter(r["k"] for r in chosen).items()))
    ev_overlap = set(protocol["events"]["train"]) & set(protocol["events"]["val"])
    img_overlap = {r["image_id"] for r in chosen_all["train"]} & {r["image_id"] for r in chosen_all["val"]}
    ref_overlap = ({r["ref_image_id"] for r in chosen_all["train"]} | {r["image_id"] for r in chosen_all["train"]}) & \
                  ({r["ref_image_id"] for r in chosen_all["val"]} | {r["image_id"] for r in chosen_all["val"]})
    protocol["checks"] = {"train_val_event_overlap": sorted(ev_overlap), "train_val_image_overlap": len(img_overlap),
                          "train_val_image_or_reference_overlap": len(ref_overlap),
                          "splits_in_output": sorted(chosen_all)}
    assert not ev_overlap and not ref_overlap, protocol["checks"]

    info, bad_targets = {}, 0
    for split, chosen in chosen_all.items():
        with open(out / f"pairs_{split}.jsonl", "w") as fh:
            for r in chosen:
                fh.write(json.dumps({k: v for k, v in r.items()}) + "\n")
        for fmt in ("two_image", "single_frame"):
            data = []
            for r in chosen:
                mw, mh = model_size(r["width"], r["height"], a.max_pixels)
                mb = to_model_boxes(r["boxes"], r["width"], r["height"], mw, mh) if r["smoke"] else []
                msg = [{"role": "user", "content": prompt(fmt, r["k"])},
                       {"role": "assistant", "content": reply(fmt, r["category"], r, mb, mw, mh)}]
                p = parse_reply(msg[1]["content"])
                bad_targets += not (p.status == "ok" and p.compliant and p.final and [list(map(int, b)) for b in p.boxes] == mb)
                now = r["now_path"]; ref = r["ref_path"]
                if a.image_root:
                    now, ref = (a.image_root + x.split("/seq", 1)[1] for x in (now, ref))
                data.append({"messages": msg, "images": [ref, now] if fmt == "two_image" else [now],
                             "meta": {"image_id": r["image_id"], "category": r["category"], "k": r["k"],
                                      "split": split, "model_input_wh": [mw, mh]}})
            name = f"wf_hn_{fmt}_{split}"
            (out / "lf" / f"{fmt}_{split}.json").write_text(json.dumps(data, indent=1))
            info[name] = {"file_name": f"{fmt}_{split}.json", "formatting": "sharegpt",
                          "columns": {"messages": "messages", "images": "images"},
                          "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}
    assert bad_targets == 0, f"{bad_targets} generated targets failed the parser round-trip"
    protocol["target_parser_roundtrip"] = "all generated assistant replies parse as ok/compliant/final with the exact boxes"
    (out / "lf" / "dataset_info.json").write_text(json.dumps(info, indent=1))
    (out / "protocol.json").write_text(json.dumps(protocol, indent=1))
    print(json.dumps({k: protocol[k] for k in ("t_lo", "t_hi", "available_by_category", "selected_by_category", "hard_negatives", "checks")}, indent=1))


if __name__ == "__main__":
    main()
