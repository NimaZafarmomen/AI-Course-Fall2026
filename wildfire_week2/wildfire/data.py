"""Import FIgLib/PyroNear, audit sequences, and freeze an event-disjoint subset."""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import json
import math
import random
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from .common import (BIN_NAMES, digest, read_jsonl, sha256_file, smoke_bin,
                     union_area, validate_manifest, write_csv, write_json, write_jsonl)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
OFFSET_RE = re.compile(r"(?P<timestamp>\d{10})_(?P<offset>[+-]\d+)$")
DATE_RE = re.compile(r"(20\d{2})[_-]?(\d{2})[_-]?(\d{2})")
TIME_RE = re.compile(r"(20\d{2})[_-](\d{2})[_-](\d{2})T(\d{2})[_:-](\d{2})[_:-](\d{2})")
FIGLIB_BOUNDARY_POLICY = "clip_at_most_1px_overflow_v1"


def figlib_boxes_in_bounds(boxes, width, height, image_id):
    """Clip only <=1px annotation overflow; preserve geometry errors as failures."""
    corrected, changes = [], []
    for index, raw in enumerate(boxes):
        if len(raw) != 4 or any(not math.isfinite(x) for x in raw):
            raise ValueError(f"Non-finite or malformed FIgLib box: {image_id} {raw}")
        box = list(map(float, raw))
        if not (box[0] < box[2] and box[1] < box[3]):
            raise ValueError(f"Reversed or empty FIgLib box: {image_id} {box}")
        overflow = max(0.0, -box[0], -box[1], box[2]-width, box[3]-height)
        if overflow > 1.0:
            raise ValueError(f"FIgLib box exceeds 1px boundary tolerance: {image_id}; "
                             f"image={width}x{height}, box={box}, overflow={overflow}px")
        clipped = [max(0.0, box[0]), max(0.0, box[1]),
                   min(float(width), box[2]), min(float(height), box[3])]
        if not (clipped[0] < clipped[2] and clipped[1] < clipped[3]):
            raise ValueError(f"FIgLib box has no positive area inside image: {image_id} {box}")
        corrected.append(clipped)
        if clipped != box:
            changes.append({"box_index": index, "raw_box": box,
                            "corrected_box": clipped, "max_overflow_px": overflow})
    return corrected, changes


def timestamp(path):
    m = OFFSET_RE.search(path.stem)
    if m:
        return int(m["timestamp"]), int(m["offset"]) / 60
    m = TIME_RE.search(path.stem)
    if m:
        return dt.datetime(*map(int, m.groups()), tzinfo=dt.timezone.utc).timestamp(), None
    return None, None


def proposed_event(sequence, filenames, metadata=None):
    metadata = metadata or {}
    for key in ("event_id", "fire_id", "wildfire_id"):
        if metadata.get(key):
            return "event:" + str(metadata[key]), True, "author event metadata"
    m = DATE_RE.search(sequence)
    if not m:
        m = next((m for f in filenames if (m := DATE_RE.search(f))), None)
    if m:
        # Conservative same-day grouping joins cameras and generic FIRE names.
        # Human review remains required for fires that span dates or timezones.
        return "date:" + "-".join(m.groups()), False, "same-date proposal; review required"
    return "REVIEW:" + sequence, False, "no event identity; review required"


def dimensions(path):
    with Image.open(path) as im:
        return im.size


def base_row(path, root, dataset, sequence, event, verified, source, smoke, boxes,
             status, annotation_source, original_split="", metadata=None):
    width, height = dimensions(path)
    ts, minutes = timestamp(path)
    return {"image_id": dataset + ":" + path.relative_to(root).as_posix(),
            "image_path": str(path.resolve()), "dataset": dataset, "source": source,
            "sequence_id": sequence, "event_id": event, "group_verified": verified,
            "width": width, "height": height, "smoke": bool(smoke), "boxes": boxes,
            "bbox_status": status, "annotation_source": annotation_source,
            "timestamp_utc": ts, "minutes_since_visible_plume": minutes,
            "original_split": original_split, "sequence_metadata": metadata or {}}


def group_map(rows, path):
    groups = {}
    for r in rows:
        groups[r["sequence_id"]] = {"sequence_id": r["sequence_id"], "event_id": r["event_id"],
                                    "reviewed": int(r["group_verified"]), "source": r["source"],
                                    "notes": "Review same fire across cameras and dates; use one event_id."}
    write_csv(path, [groups[k] for k in sorted(groups)])


def load_hp_csv(folder):
    lookup = defaultdict(list)
    for path in Path(folder).rglob("*.csv"):
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            if not {"MinX", "MinY", "MaxX", "MaxY", "Filename"}.issubset(reader.fieldnames or []):
                continue
            for row in reader:
                name = Path(row["Filename"].replace("\\", "/"))
                box = [float(row[k]) for k in ("MinX", "MinY", "MaxX", "MaxY")]
                if box[2] > box[0] and box[3] > box[1]:
                    lookup[(name.parent.name, name.stem)].append(box)
    return lookup


def import_figlib(args):
    root = Path(args.root).resolve()
    original = json.loads(Path(args.metadata).read_text()) if args.metadata else None
    original_boxes = original['bbox_labels'] if original else {}
    original_images = {im for images in original['fire_to_images'].values() for im in images} if original else None
    annotations = load_hp_csv(args.annotations) if args.annotations else {}
    # Optional VOC labels override only exact sequence+filename matches.
    voc = {}
    if args.annotations:
        for path in Path(args.annotations).rglob("*.xml"):
            doc = ET.parse(path).getroot()
            fname = Path(doc.findtext("filename") or path.with_suffix(".jpg").name)
            sequence = next((p.name for p in path.parents if re.match(r"20\d{6}_", p.name)), path.parent.name)
            boxes = []
            for obj in doc.findall("object"):
                box = obj.find("bndbox")
                if box is not None:
                    vals = [float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                    if args.voc_one_based:
                        vals[0] -= 1; vals[1] -= 1
                    boxes.append(vals)
            voc[(sequence, fname.stem)] = boxes
    rows, skipped, corrections, errors = [], [], [], []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        match = OFFSET_RE.search(path.stem)
        if not match:
            skipped.append({"path": str(path), "reason": "unrecognized FIgLib time label"}); continue
        sequence = path.parent.name
        original_key = sequence + '/' + path.stem
        if original_images is not None and original_key not in original_images:
            skipped.append({'path':str(path),'reason':'outside pinned 315-sequence paper release'}); continue
        event, verified, _ = proposed_event(sequence, [path.name])
        key = (sequence, path.stem)
        boxes = original_boxes.get(original_key, voc.get(key, annotations.get(key, [])))
        # Missing localization annotations are never treated as smoke-negative.
        smoke = bool(boxes) or int(match["offset"]) >= 0
        status = "annotated" if boxes else "negative" if not smoke else "unannotated"
        record=base_row(path, root, "figlib", sequence, event, verified, "hpwren",
                    smoke, boxes, status, 'SmokeyNet original metadata (5046 boxes)' if original else args.annotation_source)
        # Source metadata is retained untouched. Only the derived manifest is corrected.
        record['boxes_raw'] = [list(b) for b in boxes]
        record['bbox_boundary_policy'] = FIGLIB_BOUNDARY_POLICY
        try:
            record['boxes'], changes = figlib_boxes_in_bounds(
                boxes, record['width'], record['height'], record['image_id'])
        except ValueError as exc:
            errors.append({'image_id': record['image_id'], 'width': record['width'],
                           'height': record['height'], 'raw_boxes': record['boxes_raw'],
                           'reason': str(exc)})
            continue
        record['bbox_boundary_corrections'] = changes
        corrections.extend({'image_id': record['image_id'], 'width': record['width'],
                            'height': record['height'], **change} for change in changes)
        record['quality_flags'] = []
        if original:
            for flag in ('night_fires','mislabeled_fires','monochrome_fires'):
                if sequence in original.get(flag,[]): record['quality_flags'].append(flag)
            if original_key in original.get('omit_mislabeled',[]): record['quality_flags'].append('mislabeled_image')
        rows.append(record)
    audit = Path(args.out).with_suffix('.bbox_audit.json')
    write_json(audit, {'policy': FIGLIB_BOUNDARY_POLICY, 'max_allowed_overflow_px': 1.0,
                      'images_checked': len(rows)+len(errors),
                      'corrected_images': len({x['image_id'] for x in corrections}),
                      'corrected_boxes': len(corrections), 'rejected_images': len(errors),
                      'corrections': corrections, 'errors': errors,
                      'note': 'Coordinates remain absolute original-image pixels. No global '
                              'one-based conversion or rescaling. Source labels are unchanged; '
                              'corrected in-image geometry determines size bins and IoU.'})
    print(f"FIgLib boundary audit: {len(corrections)} boxes corrected; "
          f"{len(errors)} images rejected. Details: {audit}")
    if errors:
        raise ValueError(f"{len(errors)} annotation errors require review; no new manifest written. "
                         f"Read {audit}. First error: {errors[0]['reason']}")
    finish_import(rows, skipped, args.out)


def read_metadata(folder):
    p = folder / "metadata.json"
    if not p.is_file():
        return {}
    value = json.loads(p.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected per-sequence metadata object: {p}")
    return value


def import_pyro(args):
    root = Path(args.root).resolve()
    rows, skipped, sources, label_classes = [], [], Counter(), Counter()
    metadata_cache = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        # Public archive: split/sequence/frame.jpg and split/sequence/labels/frame.txt.
        folder = path.parent.parent if path.parent.name == "images" else path.parent
        if folder not in metadata_cache:
            metadata_cache[folder] = read_metadata(folder)
        meta = metadata_cache[folder]
        sequence = str(meta.get("video") or folder.relative_to(root).as_posix())
        source = str(meta.get("source") or "unknown").lower()
        marker = " ".join([source, sequence, path.name]).lower()
        is_figlib = "figlib" in marker or ("hpwren" in marker and re.search(r"20\d{6}_", sequence) is not None)
        # Unknown HPWREN data is also excluded from cross-dataset evaluation.
        cross_allowed = not is_figlib and "hpwren" not in marker and source != "unknown"
        if args.subset == "figlib" and not is_figlib:
            continue
        if args.subset == "cross" and not cross_allowed:
            skipped.append({"path": str(path), "reason": "FIgLib/HPWREN overlap or unidentified source"}); continue
        candidates = [folder / "labels" / (path.stem + ".txt"), path.with_suffix(".txt")]
        label_path = next((p for p in candidates if p.is_file()), None)
        if label_path is None and not args.missing_label_is_negative:
            skipped.append({"path": str(path), "reason": "missing label; unknown, not assumed negative"}); continue
        width, height = dimensions(path)
        boxes, unsupported = [], False
        if label_path:
            for line in label_path.read_text().splitlines():
                if not line.strip():
                    continue
                values = line.split()
                if len(values) != 5:
                    raise ValueError(f"Expected YOLO class,cx,cy,w,h: {label_path}")
                cls = int(values[0]); label_classes[cls] += 1
                if cls != args.smoke_class_id:
                    unsupported = True; continue
                cx, cy, bw, bh = map(float, values[1:])
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    raise ValueError(f"Invalid normalized box: {label_path}")
                box = [(cx-bw/2)*width, (cy-bh/2)*height, (cx+bw/2)*width, (cy+bh/2)*height]
                # At most tiny text-rounding overflow is accepted for ground truth.
                if min(box[:2]) < -0.1 or box[2] > width+0.1 or box[3] > height+0.1:
                    raise ValueError(f"Ground-truth box outside image: {label_path}")
                boxes.append([max(0,box[0]), max(0,box[1]), min(width,box[2]), min(height,box[3])])
        if unsupported:
            raise ValueError(f"Other class IDs in {label_path}; inspect class definitions before using --smoke-class-id.")
        event, verified, _ = proposed_event(sequence, [path.name], meta)
        split = next((p for p in path.relative_to(root).parts if p in ("train", "val", "test")), "")
        dataset = "figlib_pyro_annotations" if is_figlib else "pyronear_cross" if args.subset=='cross' else 'pyronear_mixture'
        row = base_row(path, root, dataset, sequence, event, verified, source, bool(boxes), boxes,
                       "annotated" if boxes else "negative", "PyroNear author public Drive reannotations", split, meta)
        row["label_file_exists"] = label_path is not None
        row["missing_label_assumed_negative"] = label_path is None
        rows.append(row); sources[source] += 1
    finish_import(rows, skipped, args.out)
    write_json(Path(args.out).with_suffix(".import_details.json"), {
        "sources": dict(sources), "label_class_counts": dict(label_classes),
        "subset": args.subset, "missing_label_is_negative": args.missing_label_is_negative,
        "note": "The public Drive release may differ from arXiv v3 counts. Report observed counts and download checksum."})


def finish_import(rows, skipped, out):
    validate_manifest(rows)
    write_jsonl(out, rows)
    group_map(rows, Path(out).with_suffix(".event_map.csv"))
    write_csv(Path(out).with_suffix(".skipped.csv"), skipped, ["path", "reason"])
    print(f"Imported {len(rows)} images; skipped {len(skipped)}. Event map: {Path(out).with_suffix('.event_map.csv')}")


def apply_event_map(rows, path):
    with open(path, newline="") as f:
        entries = list(csv.DictReader(f))
    mapping = {x["sequence_id"]: x for x in entries}
    if len(mapping) != len(entries):
        raise ValueError("Duplicate sequence in event map")
    for r in rows:
        x = mapping.get(r["sequence_id"])
        if not x or not x["event_id"] or x["reviewed"].strip() != "1":
            raise ValueError(f"Review event mapping and set reviewed=1: {r['sequence_id']}")
        r["event_id"] = x["event_id"]
        r["group_verified"] = True
    return rows


def balanced_take(pool, count, rng):
    """Round-robin over events to limit domination by adjacent frames."""
    groups = defaultdict(list)
    for r in pool:
        groups[r["event_id"]].append(r)
    keys = sorted(groups); rng.shuffle(keys)
    for v in groups.values():
        rng.shuffle(v)
    chosen = []
    while len(chosen) < count and keys:
        remaining = []
        for key in keys:
            if groups[key] and len(chosen) < count:
                chosen.append(groups[key].pop())
            if groups[key]:
                remaining.append(key)
        keys = remaining
    if len(chosen) != count:
        raise ValueError(f"Need {count} eligible images, only {len(chosen)} available. Add events or revise the predeclared subset size.")
    return chosen


def split_rows(rows, seed=42, test_fraction=0.3, val_fraction=0.1):
    if test_fraction <= 0 or val_fraction < 0 or test_fraction + val_fraction >= 1:
        raise ValueError("Require test>0, val>=0, train>0")
    events = sorted({r["event_id"] for r in rows})
    if len(events) < 3:
        raise ValueError("At least three fire-event groups are needed")
    rng = random.Random(seed); rng.shuffle(events)
    ntest = max(1, round(len(events)*test_fraction))
    nval = max(1, round(len(events)*val_fraction)) if val_fraction else 0
    if ntest+nval >= len(events):
        raise ValueError("Too few events for the requested split")
    mapping = {e: "test" if i < ntest else "val" if i < ntest+nval else "train" for i,e in enumerate(events)}
    return [dict(r, split=mapping[r["event_id"]]) for r in rows]


def freeze(args):
    rows = read_jsonl(args.manifest); validate_manifest(rows)
    if args.event_map:
        apply_event_map(rows, args.event_map)
    provisional = not all(r.get("group_verified", False) for r in rows)
    if provisional and not args.provisional:
        raise ValueError("Review the generated event_map.csv, set reviewed=1, and pass --event-map. --provisional is for debugging only.")
    split = split_rows(rows, args.seed, args.test_fraction, args.val_fraction)
    eligible = [r for r in split if r["split"] == "test" and not r.get('quality_flags') and (not r["smoke"] or r["bbox_status"] == "annotated")]
    rng = random.Random(args.seed)
    positive = [r for r in eligible if r["smoke"]]
    negative = [r for r in eligible if not r["smoke"]]
    if args.positives < 0 or args.positives > args.n:
        raise ValueError("positives must be between 0 and n")
    # Smoke-size stratification uses the paper's fixed original-pixel thresholds.
    bins = {b: [r for r in positive if smoke_bin(r) == b] for b in BIN_NAMES}
    if args.stratify_size:
        quotas = [args.positives // 5 + (i < args.positives % 5) for i in range(5)]
        picked_pos = []
        for name, quota in zip(BIN_NAMES, quotas):
            try:
                picked_pos.extend(balanced_take(bins[name], quota, rng))
            except ValueError as exc:
                raise ValueError(f"Bin {name}: {exc} Increase the held-out fraction before running models, or omit --stratify-size.") from exc
    else:
        picked_pos = balanced_take(positive, args.positives, rng)
    chosen = picked_pos + balanced_take(negative, args.n-args.positives, rng)
    rng.shuffle(chosen)
    for r in chosen:
        r["smoke_bin"] = smoke_bin(r)
        r["sha256"] = sha256_file(r["image_path"])
        r["provisional_grouping"] = provisional
    hashes = [r["sha256"] for r in chosen]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Identical images in selected subset; deduplicate the manifest and rerun before inference")
    out = Path(args.out)
    # Never silently overwrite a frozen sample or split.
    if out.exists() and read_jsonl(out) != chosen:
        raise FileExistsError(f"{out} already freezes a different experiment. Use a new path.")
    write_jsonl(out, chosen)
    write_jsonl(out.with_suffix(".all_splits.jsonl"), split)
    write_json(out.with_suffix(".protocol.json"), {
        "seed": args.seed, "n": args.n, "positives": args.positives, "test_event_fraction": args.test_fraction,
        "val_event_fraction": args.val_fraction, "stratify_size": args.stratify_size,
        "source_manifest_sha256": sha256_file(args.manifest), "subset_sha256": sha256_file(out),
        "event_map_sha256": sha256_file(args.event_map) if args.event_map else None,
        "provisional": provisional, "size_bins": dict(Counter(r["smoke_bin"] for r in chosen)),
        "split_events": {s: len({r['event_id'] for r in split if r['split']==s}) for s in ('train','val','test')},
        "scope": "500-image-style task replication, not the full 6046-image SmokeBench benchmark"})
    print(f"Frozen {len(chosen)} images from {len({r['event_id'] for r in chosen})} held-out event groups: {out}")


def report(args):
    rows = read_jsonl(args.manifest); validate_manifest(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["sequence_id"]].append(r)
    summaries, all_intervals = [], []
    for seq, records in sorted(groups.items()):
        times = sorted({r["timestamp_utc"] for r in records if r.get("timestamp_utc") is not None})
        intervals = [b-a for a,b in zip(times,times[1:]) if b>a]
        all_intervals += intervals
        minutes = [r["minutes_since_visible_plume"] for r in records if r.get("minutes_since_visible_plume") is not None]
        summaries.append({"sequence_id": seq, "event_id": records[0]["event_id"], "frames": len(records),
            "smoke_frames": sum(r["smoke"] for r in records), "bbox_frames": sum(bool(r["boxes"]) for r in records),
            "median_spacing_seconds": statistics.median(intervals) if intervals else None,
            "min_visible_plume_offset_minutes": min(minutes) if minutes else None,
            "max_visible_plume_offset_minutes": max(minutes) if minutes else None,
            "source": records[0]["source"], "group_verified": all(r.get('group_verified') for r in records)})
    result = {"images": len(rows), "camera_sequences": len(groups), "proposed_event_groups": len({r['event_id'] for r in rows}),
        "event_groups_verified": all(r.get("group_verified",False) for r in rows),
        "frames_per_sequence": {"min": min(x['frames'] for x in summaries), "median": statistics.median(x['frames'] for x in summaries), "max": max(x['frames'] for x in summaries)},
        "median_observed_spacing_seconds": statistics.median(all_intervals) if all_intervals else None,
        "smoke_frames": sum(r['smoke'] for r in rows), "smoke_free_frames": sum(not r['smoke'] for r in rows),
        "bbox_annotated_images": sum(bool(r['boxes']) for r in rows),
        "bbox_boundary_corrected_images": sum(bool(r.get('bbox_boundary_corrections')) for r in rows),
        "bbox_boundary_corrected_boxes": sum(len(r.get('bbox_boundary_corrections',[])) for r in rows),
        "bbox_boundary_policies": dict(Counter(r.get('bbox_boundary_policy','not_applied') for r in rows)),
        "unannotated_smoke_images": sum(r['bbox_status']=='unannotated' for r in rows),
        "sources": dict(Counter(r['source'] for r in rows)), "annotation_sources": list({r['annotation_source'] for r in rows}),
        "time_label_note": "FIgLib signed filename offsets are seconds relative to first visible plume; divide by 60. Not verified physical ignition time. Pyro timestamps without such offsets do not establish ignition time.",
        "manifest_sha256": sha256_file(args.manifest)}
    out=Path(args.out); write_json(out / "data_report.json",result); write_csv(out / "sequences.csv",summaries)
    write_csv(out / "bbox_images.csv", [{"image_id": r['image_id'], "image_path": r['image_path'], "sequence_id": r['sequence_id'],
               "boxes_xyxy": json.dumps(r['boxes']), "annotation_source": r['annotation_source']} for r in rows if r['boxes']])
    print(json.dumps(result, indent=2))


def overlap(args):
    left, right = read_jsonl(args.reference), read_jsonl(args.candidate)
    hashes = {sha256_file(r['image_path']) for r in left}
    events = {r['event_id'] for r in left}
    findings=[]
    for r in right:
        reason=[]
        if sha256_file(r['image_path']) in hashes: reason.append('identical image bytes')
        if r['event_id'] in events: reason.append('shared event group')
        if reason: findings.append({'image_id':r['image_id'],'reason':'; '.join(reason)})
    write_csv(args.out,findings,['image_id','reason'])
    print(f"Found {len(findings)} possible overlaps; exact hash + event IDs only, not a near-duplicate guarantee.")
    if findings: raise SystemExit(2)


def main():
    p=argparse.ArgumentParser(description=__doc__); sp=p.add_subparsers(dest='cmd',required=True)
    f=sp.add_parser('figlib'); f.add_argument('--root',required=True); f.add_argument('--annotations')
    f.add_argument('--metadata',help='Pinned original metadata JSON created by download metadata')
    f.add_argument('--annotation-source',default='HPWREN public CSV/VOC labels'); f.add_argument('--voc-one-based',action='store_true')
    f.add_argument('--out',default='manifests/figlib.jsonl'); f.set_defaults(fn=import_figlib)
    f=sp.add_parser('pyronear'); f.add_argument('--root',required=True)
    f.add_argument('--subset',choices=['figlib','cross','all'],required=True); f.add_argument('--smoke-class-id',type=int,default=0)
    f.add_argument('--missing-label-is-negative',action='store_true'); f.add_argument('--out',required=True); f.set_defaults(fn=import_pyro)
    f=sp.add_parser('freeze'); f.add_argument('--manifest',required=True); f.add_argument('--event-map')
    f.add_argument('--n',type=int,default=500); f.add_argument('--positives',type=int,default=250)
    f.add_argument('--seed',type=int,default=42); f.add_argument('--test-fraction',type=float,default=0.3)
    f.add_argument('--val-fraction',type=float,default=0.1); f.add_argument('--stratify-size',action='store_true')
    f.add_argument('--provisional',action='store_true'); f.add_argument('--out',default='manifests/figlib500.jsonl'); f.set_defaults(fn=freeze)
    f=sp.add_parser('report'); f.add_argument('--manifest',required=True); f.add_argument('--out',required=True); f.set_defaults(fn=report)
    f=sp.add_parser('overlap'); f.add_argument('--reference',required=True); f.add_argument('--candidate',required=True)
    f.add_argument('--out',default='reports/overlap.csv'); f.set_defaults(fn=overlap)
    a=p.parse_args(); a.fn(a)


if __name__=='__main__':
    main()
