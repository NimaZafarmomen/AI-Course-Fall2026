#!/usr/bin/env python3
"""Arm A dataset: NOW only, human boxes only, ordinary negatives. Built as a strict subset of the finalized B dataset.

Keeps from the single-image dataset (same prompt, same answer text as B):
  * positives whose box label_source is human_original or human_seed (NO sam2 hindsight labels)
  * negatives that were NOT flagged as mined hard negatives (hard_negative == False)
Writes week4_{train,val}_A.json into the dataset folder and registers them in dataset_info.json.
"""
import argparse, json
from collections import Counter
from pathlib import Path

HUMAN = {"human_original", "human_seed"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); a = ap.parse_args()
    d = Path(a.dataset)
    meta = [json.loads(l) for l in open(d / "sample_metadata.jsonl")]
    info = json.load(open(d / "dataset_info.json")); report = {}
    for split in ("train", "val"):
        single = json.load(open(d / f"week4_{split}_single.json"))
        rows = [m for m in meta if m["split"] == split]
        assert len(single) == len(rows)
        keep, kinds = [], Counter()
        for s, m in zip(single, rows):
            assert s["conversations"][1]["value"] == m["target"]
            src = m["label"]["label_source"]
            if m["label"]["smoke"]:
                ok = src in HUMAN
            else:
                ok = not m["hard_negative"]
            kinds[(src if m["label"]["smoke"] else "negative_hard" if m["hard_negative"] else "negative_ordinary", ok)] += 1
            if ok:
                keep.append(s)
        name = f"week4_{split}_A"
        (d / f"{name}.json").write_text(json.dumps(keep))
        info[name] = {"file_name": f"{name}.json", "formatting": "sharegpt", "columns": {"messages": "conversations", "images": "images"}}
        report[split] = {"kept": len(keep), "of": len(single), "breakdown": {f"{k[0]}|kept={k[1]}": v for k, v in kinds.items()}}
    (d / "dataset_info.json").write_text(json.dumps(info, indent=1))
    (d / "arm_a_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
