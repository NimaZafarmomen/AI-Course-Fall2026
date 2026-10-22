#!/usr/bin/env python3
"""Score change-first runs (Step A / Step B) with event-group bootstrap CIs and paired deltas.

Metrics (positives = annotated smoke images; negatives = smoke-free images):
  recall        share of positives with at least one predicted box
  hit_rate      share of positives where some predicted box hits the plume: IoU >= 0.1 with a ground-truth
                box, or the box centre lies inside a ground-truth box
  miou          mean box-union IoU over positives (empty or invalid reply -> 0), as in Week 1
  fp_rate       share of negatives with at least one box (false alarms)
  invalid_rate  share of replies without a valid final box array (never counted as 'no smoke' in recall/FP)
Breakdowns: overall, SmokeBench size bin, minutes since visible plume (0-5, 5-10, 10-20, 20+; positives only),
each with all 500-image-derived images and without the 35 non-wildfire images.
95% CIs: percentile bootstrap resampling event groups (2000 resamples, seed 42). Paired deltas use the same
resamples on the images both runs scored.
Usage: python3 -I score_change_first.py RUNS_DIR OUT_DIR   (needs numpy: use envs/vlm python)
"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
W3, W2 = HERE.parent, HERE.parents[1] / "wildfire_week2"
sys.path.insert(0, str(W2))
from wildfire.common import region_iou

runs_dir, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
man = {r["image_id"]: r for r in map(json.loads, open(W2 / "manifests/figlib500.jsonl"))}
tags = {r["image_id"]: int(r["nonwildfire"]) for r in csv.DictReader(open(W3 / "outputs/manifest_nonwildfire_tags.csv"))}
EV = sorted({r["event_id"] for r in man.values()}); EI = {e: i for i, e in enumerate(EV)}
SIZE = ["Very Small", "Small", "Medium", "Large", "Very Large"]
TIME = [("0-5", 0, 5), ("5-10", 5, 10), ("10-20", 10, 20), ("20+", 20, 1e9)]
METRICS = ["recall", "hit_rate", "miou", "fp_rate", "invalid_rate"]
B = 2000
IDX = np.random.default_rng(42).integers(0, len(EV), (B, len(EV)))


def hits(pred, gts):
    for p in pred:
        cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
        for g in gts:
            if g[0] <= cx <= g[2] and g[1] <= cy <= g[3]: return True
            if region_iou([p], [g]) >= 0.1: return True
    return False


def load(d):
    recs = {}
    for l in open(d / "predictions.jsonl"):
        p = json.loads(l); gt = man[p["image_id"]]
        ok = p["parse_status"] == "ok"
        boxes = p["boxes_original_pixels"] if ok else []
        pos = bool(gt["smoke"] and gt["bbox_status"] == "annotated"); neg = not gt["smoke"]
        recs[p["image_id"]] = {
            "ev": EI[gt["event_id"]], "pos": pos, "neg": neg, "any": int(bool(boxes)), "bad": int(not ok),
            "iou": (region_iou(boxes, gt["boxes"]) or 0.0) if pos else None,
            "hit": int(hits(boxes, gt["boxes"])) if pos else None,
            "trunc": int(p["at_token_limit"]), "tag": tags[p["image_id"]], "size": gt["smoke_bin"],
            "min": gt["minutes_since_visible_plume"]}
    return recs


def nd(recs):
    """numerator/denominator arrays per event for every metric."""
    num = {m: np.zeros(len(EV)) for m in METRICS}; den = {m: np.zeros(len(EV)) for m in METRICS}
    for r in recs:
        e = r["ev"]
        if r["pos"]:
            for m, v in (("recall", r["any"]), ("hit_rate", r["hit"]), ("miou", r["iou"])):
                num[m][e] += v; den[m][e] += 1
        if r["neg"]:
            num["fp_rate"][e] += r["any"]; den["fp_rate"][e] += 1
        num["invalid_rate"][e] += r["bad"]; den["invalid_rate"][e] += 1
    return num, den


def ratio(n, d):
    s = d.sum()
    return n.sum() / s if s else np.nan


def boot(n, d):
    dn, dd = n[IDX].sum(1), d[IDX].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dn / dd


def ci(v):
    v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) > 20 else (np.nan, np.nan)


def groups():
    yield "Overall", "all", lambda r: True
    for s in SIZE + ["No smoke"]: yield "size", s, (lambda s: lambda r: r["size"] == s)(s)
    for name, lo, hi in TIME: yield "minutes_since_visible_plume", name, (lambda lo, hi: lambda r: r["pos"] and lo <= r["min"] < hi)(lo, hi)


runs = {}
for d in sorted(runs_dir.iterdir()):
    if (d / "completion.json").exists():
        size, rest = d.name.split("_", 1); cond, k = rest.rsplit("_k", 1)
        runs[(size, cond, int(k))] = load(d)

res, dl = [], []
for (model, cond, k), recs in runs.items():
    for subset in ("all", "wildfire_only"):
        base_ids = [i for i, r in recs.items() if subset == "all" or not r["tag"]]
        for gtype, gname, f in groups():
            sel = [recs[i] for i in base_ids if f(recs[i])]
            if not sel: continue
            n, dd = nd(sel)
            row = {"model": model, "condition": cond, "k": k, "subset": subset, "breakdown": gtype, "group": gname,
                   "n_images": len(sel), "n_pos": sum(r["pos"] for r in sel), "n_neg": sum(r["neg"] for r in sel),
                   "truncated": sum(r["trunc"] for r in sel)}
            for m in METRICS:
                lo, hi = ci(boot(n[m], dd[m]))
                row[m], row[m + "_lo"], row[m + "_hi"] = ratio(n[m], dd[m]), lo, hi
            res.append(row)
        # paired deltas vs references
        refs = [("single_frame", "prompt-matched single frame")] + ([("same_twice", "same frame twice")] if cond == "two_image" else [])
        for ref, _ in refs:
            if ref == cond: continue
            rrecs = next((v for (m2, c2, _k), v in runs.items() if m2 == model and c2 == ref), None)
            if rrecs is None: continue
            common = [i for i in base_ids if i in rrecs]
            for gtype, gname, f in groups():
                ids = [i for i in common if f(recs[i])]
                if not ids: continue
                (n1, d1), (n2, d2) = nd([recs[i] for i in ids]), nd([rrecs[i] for i in ids])
                for m in METRICS:
                    if d1[m].sum() == 0: continue
                    delta = ratio(n1[m], d1[m]) - ratio(n2[m], d2[m])
                    lo, hi = ci(boot(n1[m], d1[m]) - boot(n2[m], d2[m]))
                    dl.append({"model": model, "condition": cond, "k": k, "reference": ref, "subset": subset, "breakdown": gtype,
                               "group": gname, "metric": m, "n_images": len(ids), "delta": delta, "lo": lo, "hi": hi})


def wcsv(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


wcsv(out / "results_change_first.csv", res); wcsv(out / "deltas_change_first.csv", dl)
pc = lambda v, lo, hi: f"{100*v:.1f} [{100*lo:.1f}, {100*hi:.1f}]"
L = ["## Overall, all images (95% CI by event-group bootstrap; percent)", "",
     "| Model | Condition | k | n pos / neg | Recall | Hit rate | mIoU | FP rate (negatives) | Invalid replies | At token limit |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(res, key=lambda r: (r["model"], r["k"], r["condition"])):
    if r["breakdown"] == "Overall" and r["subset"] == "all":
        L.append(f"| {r['model']} | {r['condition']} | {r['k']} | {r['n_pos']} / {r['n_neg']} | " + " | ".join(pc(r[m], r[m + "_lo"], r[m + "_hi"]) for m in ("recall", "hit_rate", "miou", "fp_rate")) + f" | {100*r['invalid_rate']:.1f} | {r['truncated']} |")
L += ["", "## Paired difference vs reference, overall, all images (percentage points; * = 95% CI excludes 0)", "",
      "| Model | Condition | k | Reference | n | d Recall | d Hit rate | d mIoU | d FP rate |", "|---|---|---|---|---|---|---|---|---|"]
key = {}
for r in dl:
    if r["breakdown"] == "Overall" and r["subset"] == "all": key.setdefault((r["model"], r["condition"], r["k"], r["reference"]), {})[r["metric"]] = r; 
for (m, c, k, ref), d in sorted(key.items()):
    cells = []
    for met in ("recall", "hit_rate", "miou", "fp_rate"):
        x = d.get(met)
        cells.append("" if x is None else f"{100*x['delta']:+.1f} [{100*x['lo']:+.1f}, {100*x['hi']:+.1f}]" + ("*" if x["lo"] > 0 or x["hi"] < 0 else ""))
    L.append(f"| {m} | {c} | {k} | {ref} | {next(iter(d.values()))['n_images']} | " + " | ".join(cells) + " |")
(out / "change_first_summary.md").write_text("\n".join(L) + "\n")
print(f"{len(runs)} finished runs; {len(res)} result rows; {len(dl)} delta rows")
