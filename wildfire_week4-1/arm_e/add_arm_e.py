#!/usr/bin/env python3
"""Add the Arm E datasets (NOW + change-region hint) to a finalized Week 4 dataset folder.

Input : dataset_<ts>_<id>/ produced by wildfire_finish_week4.py finalize (sample_metadata.jsonl, week4_*_single.json).
Output: week4_{train,val}_single_hint.json, registered in dataset_info.json.

Samples, answers (assistant targets), image order and hard-negative flags are copied from the single-image
dataset, so B (single), D (two-image) and E (single + hint) share exactly the same pairs; only the user
prompt differs. The hint comes from change_hint.make_hint (the same function eval_dev.py uses), computed from the
full-resolution BEFORE/NOW and expressed in the exported NOW grid the model trains on.
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import change_hint as H
from PIL import Image

SEQ = Path("/scratch/mengelh/Wildfire VLM/data/figlib_full/seq")


def full_res(image_id, seq):
    return SEQ / seq / Path(image_id).name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    d = Path(a.dataset)
    meta = [json.loads(l) for l in open(d / "sample_metadata.jsonl")]
    info = json.load(open(d / "dataset_info.json"))
    report = {"counts": {}, "hint_regions_hist": {}}
    for split in ("train", "val"):
        single = json.load(open(d / f"week4_{split}_single.json"))
        two = json.load(open(d / f"week4_{split}_two_image.json"))
        rows = [m for m in meta if m["split"] == split]
        assert len(single) == len(two) == len(rows), (split, len(single), len(two), len(rows))
        out, hist = [], Counter()
        for s, t, m in zip(single, two, rows):
            assert s["conversations"][1]["value"] == t["conversations"][1]["value"] == m["target"]
            assert s["images"] == [m["export_images"][1]] and t["images"] == m["export_images"]
            with Image.open(full_res(m["before"], m["sequence_id"])) as b, Image.open(full_res(m["now"], m["sequence_id"])) as n:
                boxes, text = H.make_hint(b.convert("RGB"), n.convert("RGB"), m["now_export_dimensions"])
            hist[len(boxes)] += 1
            out.append({"conversations": [{"from": "human", "value": s["conversations"][0]["value"] + "\n" + text},
                                          s["conversations"][1]], "images": s["images"]})
        name = f"week4_{split}_single_hint"
        (d / f"{name}.json").write_text(json.dumps(out))
        info[name] = {"file_name": f"{name}.json", "formatting": "sharegpt", "columns": {"messages": "conversations", "images": "images"}}
        report["counts"][split] = {"samples": len(out), "by_category": dict(Counter(m["category"] for m in rows)),
                                   "hard_negatives": sum(bool(m["hard_negative"]) for m in rows)}
        report["hint_regions_hist"][split] = dict(sorted(hist.items()))
    (d / "dataset_info.json").write_text(json.dumps(info, indent=1))
    (d / "arm_e_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
