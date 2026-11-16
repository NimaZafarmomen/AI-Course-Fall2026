#!/usr/bin/env python3
"""Build a provisional Arm D export from the earlier hard-negative export.

This is not the finalized Week 4 dataset: it filters existing pairs rather than
randomly drawing references, and predates the final reviews and re-mining.
"""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
CATEGORIES = ("clean_changed", "clean_unchanged", "smoke_changed", "smoke_unchanged")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image-root", type=Path, default=Path("/scratch/csusant/wildfire/data/figlib_full315/images"))
    p.add_argument("--output", type=Path, default=HERE / "provisional_dataset")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = WEEK / "manifests/figlib_dev400.jsonl"
    dev_ids = {json.loads(line)["image_id"] for line in dev.read_text().splitlines() if line.strip()}
    source = WEEK / "hardneg/lf"
    info, report = {}, {"status": "provisional", "seed": a.seed, "dev_manifest_sha256": sha(dev), "image_root": str(a.image_root), "splits": {}, "limitations": ["Earlier export; final review gate and updated propagation not applied.", "Uses earlier hard-negative selection, not the requested single-image re-mining.", "Filters existing pairs to k=1,3,5,10; references were not newly drawn at random.", "Downsampled to balance the four categories; not the final shared B/D/E sample set.", "The repository dev manifest hash differs from the hash in the task instructions; confirm the agreed manifest."]}
    for split in ("train", "val"):
        path = source / f"two_image_{split}.json"
        rows = json.loads(path.read_text())
        groups = defaultdict(list)
        excluded = Counter()
        for row in rows:
            meta = row["meta"]
            if meta["split"] != split:
                raise ValueError(f"Unexpected split in {path}")
            if meta["k"] not in (1, 3, 5, 10):
                excluded["other_gap"] += 1
                continue
            if meta["category"] not in CATEGORIES or len(row["images"]) != 2:
                raise ValueError("Unexpected category or image count")
            ids = [f"figlib:{Path(x).parent.name}/{Path(x).name}" for x in row["images"]]
            if any(i in dev_ids for i in ids):
                excluded["dev_image_or_reference"] += 1
                continue
            paths = [a.image_root / Path(x).parent.name / Path(x).name for x in row["images"]]
            if not all(x.is_file() for x in paths):
                raise FileNotFoundError(f"Missing image: {paths}")
            groups[meta["category"]].append({**row, "images": [str(x.resolve()) for x in paths]})
        n = min(len(groups[c]) for c in CATEGORIES)
        if not n and split == "train":
            raise ValueError(f"A category is empty in {split}")
        rng = random.Random(a.seed + (split == "val"))
        selected = []
        for category in CATEGORIES:
            selected.extend(rng.sample(groups[category], n) if n else groups[category])
        rng.shuffle(selected)
        name = f"week4_{split}_two_image"
        (a.output / f"{name}.json").write_text(json.dumps(selected, indent=2) + "\n")
        info[name] = {"file_name": f"{name}.json", "formatting": "sharegpt", "columns": {"messages": "messages", "images": "images"}, "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}
        report["splits"][split] = {"source": str(path), "source_sha256": sha(path), "source_rows": len(rows), "eligible_by_category": {c: len(groups[c]) for c in CATEGORIES}, "selected_by_category": dict(Counter(x["meta"]["category"] for x in selected)), "selected_by_gap": dict(Counter(str(x["meta"]["k"]) for x in selected)), "excluded": dict(excluded)}
    (a.output / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
    (a.output / "provisional_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
