"""Freeze a size-balanced dev sample from the original validation images.

Run from this week's directory: python scripts/build_dev_manifest.py
Uses the newer included298 split map and explicit 17-sequence exclusion list.
Writes JSONL, provenance/audit JSON, and a sha256sum-compatible checksum file.
Only metadata is checked: image pixels and physical incident identities are not
independently verified. Existing frozen outputs cannot be silently replaced.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "wildfire_week2"))
from wildfire.common import BIN_NAMES, smoke_bin


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def balanced_take(pool, count, rng):
    """Round-robin over events, then over sequences within each event."""
    require(len(pool) >= count, f"Requested {count} images, only {len(pool)} eligible")
    groups = defaultdict(lambda: defaultdict(list))
    for row in sorted(pool, key=lambda row: row["image_id"]):
        groups[row["event_id"]][row["sequence_id"]].append(row)
    events = sorted(groups)
    rng.shuffle(events)
    sequence_order = {}
    for event in events:
        sequences = sorted(groups[event])
        rng.shuffle(sequences)
        sequence_order[event] = sequences
        for sequence in sequences:
            rng.shuffle(groups[event][sequence])
    selected = []
    while len(selected) < count:
        for event in events:
            sequences = sequence_order[event]
            if not sequences:
                continue
            sequence = sequences.pop(0)
            selected.append(groups[event][sequence].pop())
            if groups[event][sequence]:
                sequences.append(sequence)
            if len(selected) == count:
                break
    return selected


def eligibility(row):
    if row.get("quality_flags"):
        return "quality_flagged"
    if row.get("group_verified") is not True:
        return "unverified_group"
    if row.get("smoke") is False:
        return None if not row["boxes"] and row["bbox_status"] == "negative" else "inconsistent_negative"
    if row.get("smoke") is not True or row.get("bbox_status") != "annotated" or not row.get("boxes"):
        return "not_human_boxed_positive"
    for box in row["boxes"]:
        if (len(box) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
                or not (0 <= box[0] < box[2] <= row["width"]
                        and 0 <= box[1] < box[3] <= row["height"])):
            return "invalid_box_geometry"
    if smoke_bin(row) not in BIN_NAMES:
        return "outside_size_bin_range"
    return None


def main():
    metadata = REPO / "wildfire_week3/week3_a100/metadata"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REPO / "wildfire_week2/manifests/figlib500.all_splits.jsonl")
    parser.add_argument("--split-map", type=Path, default=metadata / "event_map_included298_resolved.csv")
    parser.add_argument("--excluded", type=Path, default=metadata / "excluded_sequences.csv")
    parser.add_argument("--test-manifest", type=Path, default=REPO / "wildfire_week2/manifests/figlib500.jsonl")
    parser.add_argument("--output", type=Path, default=REPO / "wildfire_week4-1/manifests/figlib_dev400.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--positives-per-bin", type=int, default=40)
    parser.add_argument("--negatives", type=int, default=200)
    args = parser.parse_args()
    require(args.positives_per_bin > 0 and args.negatives > 0, "Sample counts must be positive")

    rows, test = read_jsonl(args.manifest), read_jsonl(args.test_manifest)
    require(len({r["image_id"] for r in rows}) == len(rows), "Duplicate source image IDs")
    exclusions = read_csv(args.excluded)
    excluded = {r["sequence_id"] for r in exclusions}
    require(len(excluded) == len(exclusions) == 17, "Expected 17 unique excluded sequences")
    mapping_rows = read_csv(args.split_map)
    mapping = {r["sequence_id"]: r for r in mapping_rows}
    require(len(mapping) == len(mapping_rows), "Duplicate sequence IDs in split map")
    require(not excluded.intersection(mapping), "Excluded sequences appear in the included split map")
    event_splits = defaultdict(set)
    for entry in mapping_rows:
        require(entry["split"] in ("train", "val", "test"), "Unexpected split label")
        event_splits[entry["event_id"]].add(entry["split"])
    require(all(len(splits) == 1 for splits in event_splits.values()), "Event groups cross splits")
    for row in rows:
        if row["sequence_id"] in excluded:
            continue
        assigned = mapping.get(row["sequence_id"])
        require(assigned is not None, f"Missing sequence assignment: {row['sequence_id']}")
        require(all(row[key] == assigned[key] for key in ("event_id", "split")),
                f"Source disagrees with current split map: {row['image_id']}")
    require(all(r["split"] == "test" and r["sequence_id"] not in excluded for r in test),
            "Frozen test manifest includes non-test or excluded rows")
    require(all(mapping[r["sequence_id"]]["split"] == "test"
                and mapping[r["sequence_id"]]["event_id"] == r["event_id"] for r in test),
            "Frozen test assignments disagree with current map")

    validation = [r for r in rows if r["split"] == "val"]
    pool, rejected = [], Counter()
    for row in validation:
        reason = "excluded_sequence" if row["sequence_id"] in excluded else eligibility(row)
        if reason:
            rejected[reason] += 1
        else:
            pool.append(dict(row, smoke_bin=smoke_bin(row)))
    rng = random.Random(args.seed)
    selected = []
    for name in BIN_NAMES:
        selected.extend(balanced_take([r for r in pool if r["smoke_bin"] == name],
                                      args.positives_per_bin, rng))
    selected.extend(balanced_take([r for r in pool if r["smoke"] is False], args.negatives, rng))
    rng.shuffle(selected)
    require(not {r["image_id"] for r in selected}.intersection(r["image_id"] for r in test),
            "Dev images overlap frozen test")
    forbidden_events = {event for event, splits in event_splits.items() if splits != {"val"}}
    require(not {r["event_id"] for r in selected}.intersection(forbidden_events),
            "Dev event groups overlap train/test")

    content = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in selected).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    def source_info(path):
        resolved = path.resolve()
        return {"path": resolved.relative_to(REPO).as_posix() if resolved.is_relative_to(REPO) else str(resolved),
                "sha256": sha256(path)}
    protocol = {
        "seed": args.seed, "n": len(selected), "positives": sum(r["smoke"] for r in selected),
        "negatives": args.negatives, "positives_per_size_bin": args.positives_per_bin,
        "subset_sha256": digest, "sources": {name: source_info(getattr(args, name))
            for name in ("manifest", "split_map", "excluded", "test_manifest")},
        "selection": "Validation only; round-robin over event groups and sequences within each class/size bin; seed-shuffled final order.",
        "eligible_size_bins": dict(sorted(Counter(r["smoke_bin"] for r in pool).items())),
        "selected_size_bins": dict(sorted(Counter(r["smoke_bin"] for r in selected).items())),
        "source_validation_images": len(validation), "eligible_validation_images": len(pool),
        "validation_rejections": dict(sorted(rejected.items())),
        "selected_sequences": len({r["sequence_id"] for r in selected}),
        "selected_event_groups": len({r["event_id"] for r in selected}),
        "selected_images_per_event": dict(sorted(Counter(r["event_id"] for r in selected).items())),
        "selected_images_per_sequence": dict(sorted(Counter(r["sequence_id"] for r in selected).items())),
        "excluded_sequence_count": len(excluded),
        "excluded_images_in_source": sum(r["sequence_id"] in excluded for r in rows),
        "excluded_images_in_dev": sum(r["sequence_id"] in excluded for r in selected),
        "checks": {"source_matches_current_assignments": True, "included_map_event_splits_disjoint": True,
            "frozen_test_assignments_preserved": True, "dev_test_image_overlap": 0,
            "dev_train_test_event_overlap": 0, "unique_dev_image_ids": len({r["image_id"] for r in selected})},
        "limitations": ["Uses the original 145-sequence manifest, not all 298 retained sequences; the latest map contains additional validation groups not sampled here.",
            "The old Week 3 all_sequence_splits.csv is superseded for this selection by the included298 resolved map.",
            "Source image paths are preserved; pixels, per-image hashes, near-duplicates and physical incident identities were not independently verified.",
            "Selected validation samples must remain excluded from training; design decisions use dev, with the frozen test reserved for final evaluation."],
    }
    files = {args.output: content,
             args.output.with_suffix(".protocol.json"): (json.dumps(protocol, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"),
             args.output.with_suffix(".sha256"): f"{digest}  {args.output.name}\n".encode("utf-8")}
    for path, data in files.items():
        require(not path.exists() or path.read_bytes() == data,
                f"Refusing to replace different frozen content: {path}; choose a new --output")
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
    print(f"Frozen {len(selected)} images: {protocol['positives']} positives / {args.negatives} negatives")
    print(f"Size counts: {protocol['selected_size_bins']}")
    print(f"Sequences: {protocol['selected_sequences']}; event groups: {protocol['selected_event_groups']}")
    print(f"Excluded sequence count: {len(excluded)}; excluded images selected: 0")
    print(f"SHA256: {digest}\n{args.output}")


if __name__ == "__main__":
    main()
