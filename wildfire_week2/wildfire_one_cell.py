#!/usr/bin/env python3
"""Complete wildfire baseline: paste this entire file into ONE Jupyter cell.

No ZIP, pre-existing package, or other Python files are required. The source
modules are included as readable text below and written automatically under
PROJECT_DIR/_wildfire_code/. This file also runs directly from a terminal.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys

# ===================== EDIT THESE SETTINGS IN JUPYTER =====================
PROJECT_DIR = Path("/home/nzafarm/results2/WildfireBaseline")
ACTION = "help"  # First "setup", then "prepare". See the printed instructions.
BASE_PYTHON = sys.executable  # Must be Python 3.11 for ACTION="setup".
OFFLINE = False  # Set True for GPU nodes after download_models has completed.
FIGLIB_SCOPE = "annotated"  # 145 annotated sequences; "paper315" for full report.
MANIFEST = "manifests/figlib500.jsonl"
RUN_DIR = "runs/baseline_native"
REPORT_DIR = "reports/baseline_native"
SEED = 42
N_IMAGES = 500
N_SMOKE = 250
TEST_EVENT_FRACTION = 0.30
VAL_EVENT_FRACTION = 0.10
STRATIFY_SMOKE_SIZE = True
MAX_PIXELS = 16384 * 28 * 28  # Published cap: 12,845,056; ~6.3 MP frames fit below it.
MIN_PIXELS = 4 * 28 * 28      # Published minimum: 3,136.
REPETITION_PENALTY = 1.05     # Explicit and recorded for every model/condition.
TEMPERATURE = 0.5             # Primary paper setting; run_t0 uses greedy decoding.
# ==========================================================================

HELP = """
Complete wildfire baseline: one cell / one Python file

Run these actions in order (change ACTION above and rerun this same cell):
  1. setup             Create the separate .venv and install pinned packages.
  2. prepare           Extract paper prompts; download/import FIgLib; report.
  3. REVIEW manifests/figlib.event_map.csv manually. Give views of the SAME
     physical fire one event_id, including across cameras/dates; set reviewed=1
     only for checked rows. Do not randomly split individual images.
  4. freeze            Freeze 500 held-out images (250 smoke / 250 smoke-free).
  5. download_models   Cache Qwen2.5-VL 3B and 7B; requires internet.
  6. smoke_test        Check five images with EACH model, including 7B.
  7. run_3b / run_7b   Separate model jobs; evaluate only when BOTH finish.
  8. run_t0            Planned greedy-decoding secondary comparison; separate outputs.
  9. preview           Draw ground-truth / predicted boxes for the primary 7B run.

Terminal equivalent: python wildfire_one_cell.py --action ACTION --project-dir PATH
GPU batch equivalent after preparation: bash run_wildfire.sh submit
This submits a smoke check, separate 3B/7B jobs, then dependent CPU evaluation.
The Slurm job defaults to offline inference; downloads belong before that job.

Other actions: status, tests, prompts, download_figlib, prepare_figlib,
  run_all (sequential convenience), evaluate, setup_llamafactory,
  full_figlib_report, download_pyronear, prepare_pyronear.

prepare_pyronear imports the cross-dataset subset and writes its data report;
cross-dataset inference requires a separately reviewed/frozen event split.
README_RUN.txt describes the scope, limitations, and complete run sequence.
full_figlib_report downloads the original 315 sequences into a separate directory
and reports them without replacing the 145-sequence pilot manifests.

Outputs: reports/baseline_native/results_by_size.csv and results.md after both runs.
Responses are checkpointed; rerun the same action/settings to resume.
The 4-hour Slurm limit may require another submission. No scores are invented.
"""

# Complete source bundle follows. Do not edit it after starting an experiment.

BUNDLED_FILES = {
    'wildfire/__init__.py': r'''"""Single-image Qwen2.5-VL wildfire baseline. No training is performed."""
__version__ = "1.0.0"
''',
    'wildfire/common.py': r'''from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

BIN_NAMES = ["Very Small", "Small", "Medium", "Large", "Very Large"]
BIN_EDGES = [4356, 11232, 28565, 83157]


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = fields or list(rows[0] if rows else [])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def strip_fence(text):
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.I)
    return match.group(1).strip() if match else text


def classification(text, strict=False):
    text = strip_fence(text).strip().lower()
    pattern = r"(true|false)" if strict else r"(true|false)\.?"
    match = re.fullmatch(pattern, text)
    if match:
        return match.group(1) == "true"
    return None  # Never turn a malformed output into a smoke-free prediction.


def parse_boxes(text, expected_schema):
    """Return boxes, parse status, schema compliance; no invented coordinates.

    A list-of-boxes and a list-of-bbox_2d objects both yield boxes. Recoverable
    schema differences are logged, not allowed to erase genuine localization.
    No regex number scraping, coordinate-order swapping, or scale guessing.
    """
    try:
        value = json.loads(strip_fence(text))
    except (ValueError, TypeError):
        return [], "invalid_json", False
    compliant = True
    if isinstance(value, dict) and "bbox_2d" in value:
        value = [value]
        compliant = False
    if not isinstance(value, list):
        return [], "invalid_structure", False
    boxes = []
    for item in value:
        is_native = isinstance(item, dict) and "bbox_2d" in item
        compliant &= (is_native if expected_schema == "native" else isinstance(item, list))
        box = item.get("bbox_2d") if is_native else item
        if not isinstance(box, list) or len(box) != 4:
            return [], "invalid_structure", False
        if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in box):
            return [], "invalid_number", False
        x1, y1, x2, y2 = map(float, box)
        if x2 <= x1 or y2 <= y1:
            return [], "invalid_geometry", False
        boxes.append([x1, y1, x2, y2])
    return boxes, "ok", bool(compliant)


def rescale_boxes(boxes, input_width, input_height, width, height):
    if min(input_width, input_height, width, height) <= 0:
        raise ValueError("Image dimensions must be positive")
    result, clipped = [], False
    for x1, y1, x2, y2 in boxes:
        raw = [x1 * width / input_width, y1 * height / input_height,
               x2 * width / input_width, y2 * height / input_height]
        box = [min(max(raw[0], 0), width), min(max(raw[1], 0), height),
               min(max(raw[2], 0), width), min(max(raw[3], 0), height)]
        clipped |= box != raw
        if box[2] > box[0] and box[3] > box[1]:
            result.append(box)
    return result, clipped


def union_area(boxes):
    """Exact continuous union of axis-aligned rectangles (no raster allocation)."""
    if not boxes:
        return 0.0
    xs = sorted({v for b in boxes for v in (b[0], b[2])})
    total = 0.0
    for left, right in zip(xs, xs[1:]):
        intervals = sorted((b[1], b[3]) for b in boxes if b[0] < right and b[2] > left)
        length, end = 0.0, -math.inf
        for lo, hi in intervals:
            length += max(0.0, hi - max(lo, end))
            end = max(end, hi)
        total += (right - left) * length
    return total


def region_iou(pred, gt):
    """IoU of box unions. Empty-vs-empty is undefined, never a perfect detection."""
    if not gt and not pred:
        return None
    intersections = []
    for p in pred:
        for g in gt:
            b = [max(p[0], g[0]), max(p[1], g[1]), min(p[2], g[2]), min(p[3], g[3])]
            if b[2] > b[0] and b[3] > b[1]:
                intersections.append(b)
    inter = union_area(intersections)
    denom = union_area(pred) + union_area(gt) - inter
    return inter / denom if denom > 0 else 0.0


def smoke_bin(row):
    if not row["smoke"]:
        return "No smoke"
    if not row.get("boxes"):
        return "Unannotated smoke"
    area = union_area(row["boxes"])
    # Keep out-of-paper-range cases explicit instead of silently assigning bins.
    if area <= 42 or area > 2232020:
        return "Outside paper range"
    for name, upper in zip(BIN_NAMES, BIN_EDGES):
        if area <= upper:
            return name
    return BIN_NAMES[-1]


def validate_manifest(rows, check_files=True):
    ids, paths = set(), set()
    for r in rows:
        for k in ("image_id", "image_path", "dataset", "sequence_id", "event_id", "width", "height", "smoke", "boxes", "bbox_status"):
            if k not in r:
                raise ValueError(f"Missing {k}: {r.get('image_id')}")
        if r["image_id"] in ids or r["image_path"] in paths:
            raise ValueError(f"Duplicate image in manifest: {r['image_id']}")
        ids.add(r["image_id"]); paths.add(r["image_path"])
        if check_files and not Path(r["image_path"]).is_file():
            raise FileNotFoundError(r["image_path"])
        if not r["event_id"] or not r["sequence_id"] or not isinstance(r["smoke"], bool):
            raise ValueError(f"Missing event/sequence or invalid smoke label: {r['image_id']}")
        if r["boxes"] and not r["smoke"]:
            raise ValueError(f"Smoke-negative record has boxes: {r['image_id']}")
        for b in r["boxes"]:
            if len(b) != 4 or any(not math.isfinite(x) for x in b):
                raise ValueError(f"Invalid box: {r['image_id']}")
            if not (0 <= b[0] < b[2] <= r["width"] and 0 <= b[1] < b[3] <= r["height"]):
                raise ValueError(f"Box outside original image: {r['image_id']} {b}")
    if not rows:
        raise ValueError("Empty manifest")
''',
    'wildfire/data.py': r'''"""Import FIgLib/PyroNear, audit sequences, and freeze an event-disjoint subset."""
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
''',
    'wildfire/download.py': r'''"""Public-source downloaders. Run as python -m wildfire.download --help."""
from __future__ import annotations
import argparse
import csv
import json
import pickle
import re
import shutil
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from .common import sha256_file, write_json

FIGLIB_BASE = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/"
PYRO_VIDEO_ID = "1ME7H-HTyy9buRxOoNZrPtkw9yXbxVR5r"
PYRO_README_ID = "1r_XY4HtROA0tIRpu3Jo11MCKPXnAq4tJ"
METADATA_COMMIT = '7d0ca054af74767600e5f79ef5b741cc1a32a7b9'
METADATA_SHA256 = 'c3465c121669b0f92426451799140b0d30bc7caf7512aff9326fefa698ecb1a6'
METADATA_URL = ('https://gitlab.nrp-nautilus.io/anshumand/pytorch-lightning-smoke-detection/-/raw/'
                + METADATA_COMMIT + '/data/metadata.pkl')


class MetadataReader(pickle.Unpickler):
    """Only the NumPy numeric constructors present in the pinned author file."""
    def find_class(self, module, name):
        import numpy as np
        if module in ('numpy.core.multiarray','numpy._core.multiarray') and name in ('scalar','_reconstruct'):
            import importlib
            multiarray = importlib.import_module('numpy._core.multiarray' if hasattr(np,'_core') else 'numpy.core.multiarray')
            return getattr(multiarray,name)
        if module=='numpy' and name in ('dtype','ndarray'):
            return getattr(np,name)
        raise pickle.UnpicklingError(f'Unapproved metadata constructor: {module}.{name}')


def metadata(out):
    out=Path(out)
    path=fetch(METADATA_URL,out/'author_metadata.pkl')
    if sha256_file(path)!=METADATA_SHA256:
        raise ValueError('Author metadata checksum mismatch; do not deserialize changed content')
    with path.open('rb') as stream:
        value=MetadataReader(stream).load()
    result={'source':METADATA_URL,'sha256':METADATA_SHA256,
            'bbox_labels':{k:[[float(z) for z in box] for box in v] for k,v in value['bbox_labels'].items()},
            'fire_to_images':value['fire_to_images']}
    for key in ('night_fires','mislabeled_fires','monochrome_fires','omit_mislabeled'):
        result[key]=list(value.get(key,[]))
    if len(result['bbox_labels'])!=5046 or len(result['fire_to_images'])!=315:
        raise ValueError('Unexpected original metadata counts')
    write_json(out/'metadata.json',result)
    print('Original annotations verified: 5046 box-annotated images; 315 camera sequences.',flush=True)
    return result


def fetch(url, dest):
    """Atomic downloads; retry failures. Existing complete files are reused."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "WildfireResearchBaseline/1.0"})
            with urllib.request.urlopen(req, timeout=90) as src, tmp.open("wb") as out:
                total = src.headers.get("Content-Length")
                shutil.copyfileobj(src, out, 1024 * 1024)
            if total and tmp.stat().st_size != int(total):
                raise IOError("Incomplete download")
            tmp.replace(dest)
            return dest
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        if tag == "a" and dict(attrs).get("href"):
            self.links.append(dict(attrs)["href"])


def links(path):
    parser = Links(); parser.feed(Path(path).read_text())
    return parser.links


def safe_extract(archive, dest):
    """Extract regular files/directories only, rejecting traversal and links."""
    archive, dest = Path(archive), Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    def target(name):
        p = (dest / name).resolve()
        if not p.is_relative_to(dest):
            raise ValueError(f"Unsafe archive path: {name}")
        return p
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as src:
            for member in src.infolist():
                p = target(member.filename)
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Archive symlinks are not supported")
                if member.is_dir():
                    p.mkdir(parents=True, exist_ok=True); continue
                p.parent.mkdir(parents=True, exist_ok=True)
                with src.open(member) as inp, p.open("wb") as out:
                    shutil.copyfileobj(inp, out)
    else:
        with tarfile.open(archive) as src:
            for member in src:
                p = target(member.name)
                if member.isdir():
                    p.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with src.extractfile(member) as inp, p.open("wb") as out:
                        shutil.copyfileobj(inp, out)
                else:
                    raise ValueError(f"Unsupported archive member: {member.name}")


def figlib(args):
    out = Path(args.out)
    index = fetch(FIGLIB_BASE + "Tar/index.html", out / "catalog_tar.html")
    label_base = FIGLIB_BASE + "Miscellaneous/Labels/HPWREN-BB/CSV/"
    label_links = []
    if args.auxiliary_csv or args.annotated_only:
        label_index = fetch(label_base + "index.html", out / "catalog_labels.html")
        label_links = [x for x in links(label_index) if x.endswith(".csv")]
        for href in label_links:
            fetch(urllib.parse.urljoin(label_base, href), out / "labels_csv" / Path(href).name)
    archives = [x for x in links(index) if x.endswith(".tgz")]
    original=metadata(out)
    if args.scope=='paper315':
        sequences=set(original['fire_to_images'])
        archives=[x for x in archives if Path(x).stem in sequences]
    elif args.scope=='annotated':
        sequences={x.split('/')[0] for x in original['bbox_labels']}
        archives=[x for x in archives if Path(x).stem in sequences]
    if args.annotated_only:
        available = {Path(x).stem for x in label_links}
        archives = [x for x in archives if Path(x).stem in available]
    if args.max_sequences:
        archives = archives[:args.max_sequences]
    write_json(out / "download_plan.json", {"source": FIGLIB_BASE, "sequences": archives,
               "catalog_sequence_count": len([x for x in links(index) if x.endswith('.tgz')]),
               "csv_annotation_sequences_downloaded": len(label_links), "catalog_fetched_at": time.time()})
    if args.catalog_only:
        print(f"Catalog and original metadata saved to {out}. No images downloaded."); return
    for i, href in enumerate(archives, 1):
        print(f"FIgLib sequence {i}/{len(archives)}: {href}", flush=True)
        archive = fetch(urllib.parse.urljoin(FIGLIB_BASE + "Tar/", href), out / "archives" / Path(href).name)
        marker = out / "archives" / (Path(href).name + ".extracted.json")
        if not marker.exists():
            safe_extract(archive, out / "images")
            write_json(marker, {"sha256": sha256_file(archive)})


def pyronear(args):
    import gdown
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    archive = out / "pyronear2025.zip"
    if not zipfile.is_zipfile(archive):
        result = gdown.download(id=PYRO_VIDEO_ID, output=str(archive), quiet=False, resume=True)
        if not result or not zipfile.is_zipfile(archive):
            raise RuntimeError("Drive download failed. Use the author Drive link in README and place pyronear2025.zip here.")
    marker = out / "extraction.json"
    if not marker.exists():
        safe_extract(archive, out / "extracted")
        write_json(marker, {"author_repository": "https://github.com/joseg20/wildfires2025",
                           "file_id": PYRO_VIDEO_ID, "sha256": sha256_file(archive),
                           "downloaded_at": time.time(), "annotation_release": "author public Drive snapshot"})
    print(f"PyroNear author archive ready: {out / 'extracted'}")


def prompts(args):
    """Extract the two paper prompts from the publisher PDF; do not paraphrase."""
    from pypdf import PdfReader
    out = Path(args.out)
    pdf = Path(args.pdf) if args.pdf else fetch("https://arxiv.org/pdf/2512.11215v1", out / "smokebench_v1.pdf")
    pages = PdfReader(pdf).pages
    page = next(p.extract_text() for p in pages if "4.3. Prompting Design" in p.extract_text())
    cls_start = page.index("Please look at this image.")
    cls_end = page.index("Tile-based Smoke Localization", cls_start)
    det_start = page.index("Detect all smoke")
    det_end = page.index("In practice,", det_start)
    def clean(s):
        s = re.sub(r"(?<=\w)-\s*\n(?=\w)", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        s = re.sub(r"\breturn(?=True|F\s*alse)", "return ", s)
        s = re.sub(r"\bF\s+alse\b", "False", s)
        s = re.sub(r"([xy])\s+([12])", r"\1\2", s)
        return s
    classification_prompt, detection_prompt = clean(page[cls_start:cls_end]), clean(page[det_start:det_end])
    if len(classification_prompt) not in range(140, 230) or len(detection_prompt) not in range(150, 280):
        raise ValueError("PDF extraction changed; inspect page 5 before proceeding")
    import hashlib
    expected = ['b58f216650012fc43b59378e2c27e7b20d0b3a758ed009fa984785d360fba6f4',
                '7407b4183ca2434650ea3e6a326513b0b5642503649cf5179296413023eb0708']
    for value, checksum in zip([classification_prompt,detection_prompt],expected):
        if hashlib.sha256(value.encode()).hexdigest()!=checksum:
            raise ValueError('Extracted prompt differs from the verified v1 text; inspect PDF page 5. No fallback prompt was used.')
    native = ('Locate every visible smoke plume. Return only a JSON array of objects, each with '
              '"bbox_2d": [x1, y1, x2, y2] and "label": "smoke". '
              'Use absolute pixel coordinates in the image supplied to the model. '
              'The coordinates are the top-left and bottom-right corners. '
              'If there is no visible smoke, return [].')
    payload = {"source": "https://arxiv.org/pdf/2512.11215v1", "pdf_sha256": sha256_file(pdf),
               "page": 5, "normalization": "Line wrapping, line-break hyphens, PDF word spacing, plain-text subscripts only",
               "classification": classification_prompt, "smokebench": detection_prompt, "native": native,
               "native_note": "Project prompt using Qwen2.5-VL's documented schema; not an official smoke-specific prompt."}
    write_json(out / "prompts.json", payload)
    print(f"Extracted prompts: {out / 'prompts.json'}; inspect once against PDF page 5.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("figlib"); f.add_argument("--out", default="data/figlib")
    f.add_argument("--catalog-only", action="store_true"); f.add_argument("--annotated-only", action="store_true")
    f.add_argument("--auxiliary-csv", action="store_true", help="Also download optional public HPWREN CSVs; default uses original SmokeyNet metadata")
    f.add_argument('--scope',choices=['annotated','paper315','current'],default='annotated',help='Default: original sequences with box labels. paper315 downloads the full original release; current downloads the current archive.')
    f.add_argument("--max-sequences", type=int, default=0); f.set_defaults(fn=figlib)
    f = sp.add_parser("pyronear"); f.add_argument("--out", default="data/pyronear"); f.set_defaults(fn=pyronear)
    f = sp.add_parser('metadata'); f.add_argument('--out',default='data/figlib'); f.set_defaults(fn=lambda a: metadata(a.out))
    f = sp.add_parser("prompts"); f.add_argument("--out", default="data/prompts"); f.add_argument("--pdf"); f.set_defaults(fn=prompts)
    f = sp.add_parser("extract"); f.add_argument("archive"); f.add_argument("out")
    f.set_defaults(fn=lambda a: safe_extract(a.archive, a.out))
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
''',
    'wildfire/evaluate.py': r'''"""Paired prompt comparison; strict-schema and recoverable-schema metrics."""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
from .common import (BIN_NAMES, read_jsonl, region_iou, sha256_file, smoke_bin,
                     validate_manifest, write_csv, write_json)


def mean(values):
    values=[x for x in values if x is not None]
    return sum(values)/len(values) if values else None


def score_image(gt, classification_record, box_record):
    cls=classification_record.get('class_prediction')
    strict_cls=classification_record.get('class_prediction_strict',cls)
    valid=box_record['parse_status']=='ok'
    pred=box_record.get('boxes_original_pixels',[]) if valid else []
    # Detecting boxes implies smoke presence; this is separate from direct True/False.
    presence=bool(pred) if valid else None
    positive=gt['smoke'] and gt['bbox_status']=='annotated'
    iou=region_iou(pred,gt['boxes']) if positive else None
    strict_iou=iou if valid and box_record.get('schema_compliant') else 0.0 if positive else None
    return {'image_id':gt['image_id'],'event_id':gt['event_id'],'bin':smoke_bin(gt),
        'smoke':gt['smoke'],'classification_correct':cls is not None and cls==gt['smoke'],
        'classification_strict_correct':strict_cls is not None and strict_cls==gt['smoke'],
        'classification_strict_invalid':strict_cls is None,
        'classification_period_recovered':cls is not None and strict_cls is None,
        'classification_invalid':cls is None,'box_presence_correct':presence is not None and presence==gt['smoke'],
        'negative_false_positive':int(bool(pred)) if not gt['smoke'] and valid else None,
        'iou':iou,'strict_schema_iou':strict_iou,'bbox_parse_invalid':not valid,
        'bbox_schema_noncompliant':not box_record.get('schema_compliant',False),
        'clipped':box_record.get('coordinates_clipped',False)}


def summarize(records,model,prompt,bin_name,provisional):
    return {'model':model,'prompt':prompt,'bin':bin_name,'n':len(records),
        'n_smoke':sum(r['smoke'] for r in records),'n_bbox_scored':sum(r['iou'] is not None for r in records),
        'classification_accuracy':mean([int(r['classification_correct']) for r in records]),
        'classification_strict_accuracy':mean([int(r['classification_strict_correct']) for r in records]),
        'classification_strict_invalid_rate':mean([int(r['classification_strict_invalid']) for r in records]),
        'classification_period_recovered_rate':mean([int(r['classification_period_recovered']) for r in records]),
        'bbox_presence_accuracy':mean([int(r['box_presence_correct']) for r in records]),
        'miou_positive':mean([r['iou'] for r in records]),
        'miou_positive_strict_schema':mean([r['strict_schema_iou'] for r in records]),
        'negative_false_positive_rate_valid_outputs':mean([r['negative_false_positive'] for r in records]),
        'classification_invalid_rate':mean([int(r['classification_invalid']) for r in records]),
        'bbox_parse_invalid_rate':mean([int(r['bbox_parse_invalid']) for r in records]),
        'bbox_schema_noncompliant_rate':mean([int(r['bbox_schema_noncompliant']) for r in records]),
        'coordinate_clipped_rate':mean([int(r['clipped']) for r in records]),'provisional':provisional}


def evaluate(manifest,runs,out):
    rows=read_jsonl(manifest); validate_manifest(rows)
    summary,per_image,delta=[],[],[]
    configs=[]
    for run in runs:
        run=Path(run); meta=json.loads((run/'run.json').read_text()); cfg=meta['config']
        if cfg['manifest_sha256']!=sha256_file(manifest):
            raise ValueError(f'Manifest mismatch for {run}')
        if cfg['selected_ids']!=[r['image_id'] for r in rows]:
            raise ValueError('Partial --limit run cannot be reported as a complete 500-image run')
        outputs=read_jsonl(run/'predictions.jsonl')
        pred={(r['image_id'],r['task']):r for r in outputs}
        expected={(r['image_id'],t) for r in rows for t in ('classification','smokebench','native')}
        if set(pred)!=expected or len(pred)!=len(outputs):
            raise ValueError(f'{run}: missing, extra, or duplicate predictions; finish/resume inference first')
        if any(r['config_id']!=meta['config_id'] for r in outputs):
            raise ValueError(f'Mixed configuration in {run}')
        configs.append(cfg)
        model=cfg['model_id']; provisional=cfg['provisional']; scored={}
        for prompt in ('smokebench','native'):
            scored[prompt]=[score_image(gt,pred[(gt['image_id'],'classification')],pred[(gt['image_id'],prompt)]) for gt in rows]
            for record in scored[prompt]:
                per_image.append(dict(record,model=model,prompt=prompt))
            for bin_name in ['Overall']+BIN_NAMES+['No smoke','Outside paper range','Unannotated smoke']:
                records=scored[prompt] if bin_name=='Overall' else [r for r in scored[prompt] if r['bin']==bin_name]
                if records:
                    summary.append(summarize(records,model,prompt,bin_name,provisional))
        for bin_name in ['Overall']+BIN_NAMES:
            pairs=[(a,b) for a,b in zip(scored['smokebench'],scored['native']) if a['iou'] is not None and (bin_name=='Overall' or a['bin']==bin_name)]
            delta.append({'model':model,'bin':bin_name,'n':len(pairs),
                          'native_minus_smokebench_miou':mean([b['iou']-a['iou'] for a,b in pairs])})
    # Same data and inference settings are required across model-size comparisons.
    compare_keys=['manifest_sha256','prompts','seed','temperature','top_p','top_k','repetition_penalty',
                  'effective_decoding_signature','classification_parser','min_pixels','max_pixels','dtype','max_new_tokens','coordinate_frame']
    if configs and any(any(c[k]!=configs[0][k] for k in compare_keys) for c in configs[1:]):
        raise ValueError('Runs differ in controlled settings; evaluate separately or rerun with identical settings')
    out=Path(out); write_csv(out/'results_by_size.csv',summary); write_csv(out/'per_image_metrics.csv',per_image)
    write_csv(out/'paired_prompt_differences.csv',delta)
    write_json(out/'metric_definitions.json',{
        'classification_accuracy':'Same separate SmokeBench True/False task for both localization-prompt rows; a single trailing period is accepted, other invalid outputs count as incorrect.',
        'classification_strict_accuracy':'Original exact-boolean parser, with existing whitespace/fence normalization; True. is invalid. Kept for formatting diagnostics.',
        'classification_strict_invalid_rate':'Invalid rate under the original parser. The relaxed classification_invalid_rate is reported separately.',
        'bbox_presence_accuracy':'Smoke/no-smoke derived from nonempty/empty parsed box output; invalid outputs incorrect.',
        'miou_positive':'Mean box-union IoU over annotated smoke-positive images; missing detections and invalid responses score zero. Smoke-free images excluded.',
        'miou_positive_strict_schema':'As above, also zero if JSON is not in the requested schema.',
        'negative_metrics':'Smoke-free performance reported separately; never score empty-vs-empty as perfect IoU.',
        'size_bins':'Fixed SmokeBench original-pixel area thresholds; union area for multiple boxes; outside paper endpoints separate.',
        'scope':'Subset replication with documented choices. SmokeBench does not fully specify all parsing/multi-box/negative-IoU details.',
        'provisional':any(c['provisional'] for c in configs)})
    lines=['# Baseline results','','Generated from completed model outputs. Values are fractions (0–1).',
           'Classification accuracy is shared across the two box-prompt rows; box-presence accuracy is a separate measure.','',
           '| Model | Prompt | Bin | n | Classification accuracy | Box-presence accuracy | mIoU (smoke positives) | Strict-schema mIoU |',
           '|---|---|---|---:|---:|---:|---:|---:|']
    fmt=lambda v:'—' if v is None else f'{v:.4f}'
    for r in summary:
        lines.append(f"| {r['model'].split('/')[-1]} | {r['prompt']} | {r['bin']} | {r['n']} | {fmt(r['classification_accuracy'])} | {fmt(r['bbox_presence_accuracy'])} | {fmt(r['miou_positive'])} | {fmt(r['miou_positive_strict_schema'])} |")
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    print(f'Results saved in {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--manifest',required=True)
    p.add_argument('--runs',nargs='+',required=True); p.add_argument('--out',default='reports/baseline')
    a=p.parse_args(); evaluate(a.manifest,a.runs,a.out)


if __name__=='__main__': main()
''',
    'wildfire/infer.py': r'''"""One GPU, one image at a time; checkpoint every response and resume safely."""
from __future__ import annotations
import argparse
import contextlib
import copy
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from .common import (classification, digest, parse_boxes, read_jsonl, rescale_boxes,
                     sha256_file, validate_manifest, write_json)

MODELS = {"3b": "Qwen/Qwen2.5-VL-3B-Instruct", "7b": "Qwen/Qwen2.5-VL-7B-Instruct"}


def task_generation_config(base_config, temperature, repetition_penalty, max_new_tokens):
    """Return the complete config actually passed to generate, plus its overrides."""
    overrides = {
        'max_new_tokens':max_new_tokens, 'do_sample':temperature>0,
        'num_beams':1, 'num_return_sequences':1, 'use_cache':True,
        'repetition_penalty':repetition_penalty,
        # Neutral values in greedy mode; temperature=0 is represented by do_sample=False.
        'temperature':temperature if temperature>0 else 1.0,
        'top_p':1.0, 'top_k':0 if temperature>0 else 50,
    }
    effective = copy.deepcopy(base_config)
    unused = effective.update(**overrides)
    if unused:
        raise ValueError(f'Unrecognized generation settings: {unused}')
    effective.validate()
    return effective, overrides


def decoding_signature(config):
    """Ignore serialization metadata, preserving all decoding controls and token IDs."""
    return {k:v for k,v in config.to_dict().items()
            if not k.startswith('_') and k != 'transformers_version'}


def append_response(path, value):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush(); os.fsync(f.fileno())


def recover_jsonl(path):
    """Only an interrupted final line is repairable; earlier corruption is fatal."""
    if not path.exists():
        return []
    data = path.read_bytes(); lines = data.splitlines(keepends=True)
    rows, offset = [], 0
    for i,line in enumerate(lines):
        try:
            row = json.loads(line)
        except ValueError:
            if i != len(lines)-1:
                raise ValueError(f"Corrupt prediction line {i+1}: {path}")
            path.with_suffix('.interrupted_tail.txt').write_bytes(line)
            with path.open('r+b') as f: f.truncate(offset)
            print("Recovered incomplete final response line.")
            break
        rows.append(row); offset += len(line)
    if rows and path.stat().st_size and not path.read_bytes().endswith(b'\n'):
        with path.open('ab') as f: f.write(b'\n')
    return rows


@contextlib.contextmanager
def run_lock(folder):
    # Advisory flock releases automatically on process exit, even after a crash.
    import fcntl
    with (folder / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is already writing {folder}")
        yield


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True); p.add_argument('--prompts',default='data/prompts/prompts.json')
    p.add_argument('--model',choices=list(MODELS),required=True); p.add_argument('--revision',default='main')
    p.add_argument('--output',required=True); p.add_argument('--limit',type=int,default=0)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--temperature',type=float,default=0.5)
    p.add_argument('--repetition-penalty',type=float,default=1.05)
    p.add_argument('--max-pixels',type=int,default=16384*28*28)
    p.add_argument('--min-pixels',type=int,default=4*28*28)
    p.add_argument('--max-new-tokens',type=int,default=384)
    p.add_argument('--dtype',choices=['bfloat16','float16'],default='bfloat16')
    p.add_argument('--offline',action='store_true'); p.add_argument('--allow-provisional',action='store_true')
    a=p.parse_args()
    if not math.isfinite(a.temperature) or a.temperature < 0 or not math.isfinite(a.repetition_penalty) or a.repetition_penalty <= 0 or a.min_pixels <= 0 or a.max_pixels < a.min_pixels:
        p.error('Invalid temperature, repetition penalty, or pixel limits')
    rows=read_jsonl(a.manifest); validate_manifest(rows)
    if a.limit:
        rows=rows[:a.limit]
    if not a.allow_provisional and any(not r.get('group_verified') or r.get('provisional_grouping') for r in rows):
        raise ValueError('Event grouping is not reviewed. Review/freeze it, or use --allow-provisional only for a debug run.')
    if any(r.get('split') != 'test' for r in rows):
        raise ValueError('Inference expects a frozen held-out test manifest')
    for r in rows:
        if r.get('sha256') != sha256_file(r['image_path']):
            raise ValueError(f"Image changed after freezing: {r['image_id']}")
    prompts=json.loads(Path(a.prompts).read_text())
    for name in ('classification','smokebench','native'):
        if not isinstance(prompts.get(name),str) or not prompts[name]:
            raise ValueError(f'Missing prompt {name}; run download prompts first')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    with run_lock(out):
        run(a,rows,prompts,out)


def run(a,rows,prompts,out):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU not available. Run on a GPU node; this script will not silently use CPU.')
    if a.dtype=='bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('This GPU does not support bfloat16; pass --dtype float16 for BOTH models.')
    model_id=MODELS[a.model]
    processor=AutoProcessor.from_pretrained(model_id,revision=a.revision,local_files_only=a.offline,
                                           min_pixels=a.min_pixels,max_pixels=a.max_pixels)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,revision=a.revision,local_files_only=a.offline,
        torch_dtype=getattr(torch,a.dtype),device_map={'':'cuda:0'},attn_implementation='sdpa')
    model.eval()
    original_generation_config = model.generation_config.to_dict()
    generation_configs, generation_overrides = {}, {}
    for task in ('classification','smokebench','native'):
        generation_configs[task], generation_overrides[task] = task_generation_config(
            model.generation_config, a.temperature, a.repetition_penalty,
            8 if task=='classification' else a.max_new_tokens)
    patch_size=getattr(processor.image_processor,'patch_size',14)
    packages={k:importlib.metadata.version(k) for k in ('torch','transformers','accelerate','pillow')}
    config={
        'model_id':model_id,'requested_revision':a.revision,'resolved_revision':getattr(model.config,'_commit_hash',None),
        'processor_revision':getattr(processor.tokenizer,'init_kwargs',{}).get('_commit_hash'),
        'manifest_sha256':sha256_file(a.manifest),'selected_ids':[r['image_id'] for r in rows],
        'prompts':{k:prompts[k] for k in ('classification','smokebench','native')},
        'seed':a.seed,'temperature':a.temperature,'top_p':1.0,'top_k':0 if a.temperature>0 else 50,
        'sampling_active':a.temperature>0,'repetition_penalty':a.repetition_penalty,
        'model_generation_config':original_generation_config,
        'generation_overrides':generation_overrides,
        'effective_generation_config':{k:v.to_dict() for k,v in generation_configs.items()},
        'effective_decoding_signature':{k:decoding_signature(v) for k,v in generation_configs.items()},
        'classification_parser':'boolean_optional_single_period_v1',
        'min_pixels':a.min_pixels,'max_pixels':a.max_pixels,'dtype':a.dtype,
        'max_new_tokens':a.max_new_tokens,'attention':'sdpa','coordinate_frame':'resized_processor_pixels',
        'packages':packages,'code_sha256':digest({p.name:sha256_file(p) for p in Path(__file__).parent.glob('*.py')}),
        'provisional':any(not r.get('group_verified') or r.get('provisional_grouping') for r in rows)}
    config_id=digest(config)
    meta_path=out/'run.json'
    if meta_path.exists():
        old=json.loads(meta_path.read_text())
        if old['config_id']!=config_id:
            raise ValueError('This output directory belongs to a different model/data/prompt/config/code version. Use a new --output directory.')
    else:
        write_json(meta_path,{'config_id':config_id,'config':config,'python':sys.version,
                    'platform':platform.platform(),'gpu':torch.cuda.get_device_name(0),
                    'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,'created_at':time.time()})
    predictions=out/'predictions.jsonl'
    completed=recover_jsonl(predictions)
    done={(r['image_id'],r['task']) for r in completed}
    if len(done)!=len(completed) or any(r['config_id']!=config_id for r in completed):
        raise ValueError('Duplicate or mixed-configuration prediction log')
    total=len(rows)*3
    print(f'{model_id}: {len(done)}/{total} responses already saved; GPU={torch.cuda.get_device_name(0)}',flush=True)
    for row in rows:
        if all((row['image_id'],task) in done for task in config['prompts']):
            continue
        with Image.open(row['image_path']) as src:
            im=src.convert('RGB')
        for task,prompt in config['prompts'].items():
            if (row['image_id'],task) in done:
                continue
            # Same stochastic seed for the two box formats of the same image.
            seed_task='classification' if task=='classification' else 'grounding'
            generation_seed=int(digest([a.seed,row['image_id'],seed_task])[:8],16)
            set_seed(generation_seed)
            messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
            text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[text],images=[im],padding=True,return_tensors='pt')
            grid=inputs['image_grid_thw'][0].tolist()
            ih,iw=int(grid[1]*patch_size),int(grid[2]*patch_size)
            inputs=inputs.to('cuda:0')
            effective_generation = generation_configs[task]
            started=time.perf_counter()
            try:
                with torch.inference_mode():
                    output=model.generate(**inputs,generation_config=effective_generation)
                torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError:
                print('GPU OOM. Saved responses are intact. Do not change resolution mid-run; use a larger GPU or start BOTH models in new output directories at a declared lower max-pixels.',file=sys.stderr)
                raise
            tokens=output[:,inputs.input_ids.shape[1]:]
            raw=processor.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
            record={'config_id':config_id,'image_id':row['image_id'],'task':task,'raw_response':raw,
                    'input_width':iw,'input_height':ih,'original_width':row['width'],'original_height':row['height'],
                    'generation_seed':generation_seed,'generated_tokens':tokens.shape[1],
                    'input_tokens':inputs.input_ids.shape[1],
                    'visual_tokens':int(grid[0]*grid[1]*grid[2])//getattr(processor.image_processor,'merge_size',2)**2,
                    'effective_generation_config_sha256':digest(config['effective_generation_config'][task]),
                    'at_token_limit':tokens.shape[1]>=effective_generation.max_new_tokens,
                    'seconds':time.perf_counter()-started}
            if task=='classification':
                relaxed, strict = classification(raw), classification(raw, strict=True)
                record.update(class_prediction=relaxed,class_prediction_strict=strict,
                              classification_period_recovered=relaxed is not None and strict is None,
                              strict_parse_status='ok' if strict is not None else 'invalid_boolean',
                              parse_status='ok' if relaxed is not None else 'invalid_boolean')
            else:
                boxes,status,compliant=parse_boxes(raw,task)
                scaled,clipped=rescale_boxes(boxes,iw,ih,row['width'],row['height'])
                record.update(boxes_input_pixels=boxes,boxes_original_pixels=scaled,parse_status=status,
                              schema_compliant=compliant,coordinates_clipped=clipped)
            append_response(predictions,record); done.add((row['image_id'],task))
            print(f'{len(done)}/{total} | {a.model} | {task} | {record["parse_status"]} | {record["seconds"]:.1f}s',flush=True)
            del inputs,output,tokens
        im.close()
    write_json(out/'completion.json',{'responses':len(done),'images':len(rows),'finished_at':time.time(),'config_id':config_id})
    print(f'Complete: {predictions}')


if __name__=='__main__':
    main()
''',
    'wildfire/models.py': r'''"""Download Qwen snapshots before entering a network-restricted GPU node."""
import argparse
from .infer import MODELS


def main():
    from huggingface_hub import snapshot_download
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--model',choices=['3b','7b','both'],default='both')
    p.add_argument('--revision',default='main'); a=p.parse_args()
    for name in MODELS if a.model=='both' else [a.model]:
        path=snapshot_download(MODELS[name],revision=a.revision,
                  allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])
        print(f'{name}: {path}')


if __name__=='__main__': main()
''',
    'wildfire/preview.py': r'''"""Visual QA: green ground-truth and red predicted boxes, in original pixels."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from .common import read_jsonl, smoke_bin


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--manifest',required=True)
    p.add_argument('--run'); p.add_argument('--out',default='reports/overlays'); p.add_argument('--n',type=int,default=12)
    a=p.parse_args(); rows=read_jsonl(a.manifest)
    pred={(r['image_id'],r['task']):r for r in read_jsonl(Path(a.run)/'predictions.jsonl')} if a.run else {}
    if a.run:
        rows=[r for r in rows if all((r['image_id'],task) in pred for task in ('smokebench','native'))]
        if not rows:
            raise ValueError('No images with both prompt outputs are available in this run yet')
    # Interleave bins rather than selecting only large/easy smoke images.
    grouped={}
    for r in rows: grouped.setdefault(smoke_bin(r),[]).append(r)
    chosen=[]
    while len(chosen)<a.n and any(grouped.values()):
        for group in grouped.values():
            if group and len(chosen)<a.n: chosen.append(group.pop(0))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for i,r in enumerate(chosen):
        panels=[]
        for task in ('smokebench','native') if a.run else ('ground_truth',):
            with Image.open(r['image_path']) as src: im=src.convert('RGB')
            d=ImageDraw.Draw(im)
            for b in r['boxes']: d.rectangle(b,outline='lime',width=max(2,im.width//500))
            prediction=pred.get((r['image_id'],task))
            if prediction:
                for b in prediction.get('boxes_original_pixels',[]): d.rectangle(b,outline='red',width=max(2,im.width//600))
            im.thumbnail((800,600))
            panel=Image.new('RGB',(800,im.height+65),'#101722');panel.paste(im,(0,65))
            ImageDraw.Draw(panel).text((12,8),f"{task} | {smoke_bin(r)} | green=GT, red=prediction\n{r['sequence_id'][:85]}",fill='white')
            panels.append(panel)
        canvas=Image.new('RGB',(800*len(panels),max(p.height for p in panels)),'#101722')
        for j,panel in enumerate(panels): canvas.paste(panel,(800*j,0))
        canvas.save(out/f'{i+1:03d}.jpg',quality=93)
    print(f'{len(chosen)} visual checks written to {out}')


if __name__=='__main__': main()
''',
    'README_RUN.txt': r'''WILDFIRE BASELINE: COMPLETE ONE-CELL CODE + SLURM
Revision 4, prepared for Nima, 12 October 2026

REVISION 4: FIGLIB ANNOTATION BOUNDARY FIX

The original label for 20180605_FIRE_rm-w-mobo-c/1528232946_+01740 has
xmax=2049, while the source JPEG is 2048x1536. The importer now clips only
out-of-bounds coordinates whose overflow is at most ONE original-image pixel.
Every change retains the original box in boxes_raw and records its before/after
coordinates in bbox_boundary_corrections and manifests/figlib.bbox_audit.json.
The data report counts corrected images and boxes. Larger overflow, malformed,
nonfinite, reversed, and zero-area boxes still block the import, with an audit
of all offending images. Source metadata and source JPEGs are not modified.
Manifest validation remains strict. Corrected in-image areas determine smoke
size bins and IoU; declare this preprocessing in the methods, since SmokeBench
does not establish that it used this same boundary policy.

To recover from the boundary error after downloads completed:
  Replace wildfire_one_cell.py with this revision in your EXISTING project.
  cd /home/nzafarm/results2/AgenticAI
  .venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action tests
  .venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action prepare_figlib
  .venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action download_models
No reinstall, dataset re-download, or change to run_wildfire.sh is required.
The matching notebook is updated too. Do not run an older notebook cell over
this corrected launcher. Review the event map before freezing/submitting jobs.
If the audit reports larger errors, review those entries; do not raise the
one-pixel tolerance merely to bypass validation.

FILES TO PUT IN YOUR DIRECTORY

Required for Slurm:
  wildfire_one_cell.py     Full Python implementation, requirements, and tests.
  run_wildfire.sh          Submission driver and GPU worker in one file.
Optional for Jupyter:
  wildfire_one_cell.ipynb  Exactly one code cell, identical to the Python file.

Download the actual files. Do not concatenate the Python file with the notebook
cell: they contain the SAME implementation. Each should be run on its own.
The code automatically writes its included modules under _wildfire_code/.
The .sh is provided separately; the Python cell does not write a scheduler file.
No old ZIP, wildfire/ folder, separate requirements file, or Ollama is needed.

Verify the downloaded bytes BEFORE editing settings:
  sha256sum -c SHA256SUMS.txt
  python3 -m py_compile wildfire_one_cell.py
  bash -n run_wildfire.sh

The Python file has one top-level launcher and a completion comment on its last
line. Embedded modules have their own entry points inside source strings; those
are written as files and executed only when their stage is selected. The build
checks that the outer launcher is not duplicated. The notebook has one code cell.

1. SET UP

Put the .py and .sh files here (or change PROJECT_DIR in the notebook):
  /home/nzafarm/results2/WildfireBaseline

On a node that allows installation and downloads:
  cd /home/nzafarm/results2/WildfireBaseline
  BOOTSTRAP_PY=/home/nzafarm/.conda/envs/rl_env/bin/python
  "$BOOTSTRAP_PY" --version
  "$BOOTSTRAP_PY" wildfire_one_cell.py --project-dir "$PWD" --action setup

The bootstrap interpreter must be Python 3.11. If rl_env uses another version,
point BOOTSTRAP_PY to your Python 3.11 executable. Setup creates a separate .venv,
installs the pinned packages, runs the CPU tests, and records installed versions.
Your existing environment is only used to create .venv; its packages are not
changed. The full PyTorch/CUDA environment still needs validation on Palmetto.

In Jupyter, edit PROJECT_DIR and BASE_PYTHON, set ACTION="setup", and run the
entire cell. Change ACTION for each later stage and rerun the same cell. Heavy
work executes in a subprocess using .venv, not inside the notebook kernel.

2. PREPARE THE FROZEN SAMPLE AND CACHE MODELS

  .venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action prepare

This extracts SmokeBench's two prompts from PDF page 5, downloads the 145
originally box-annotated FIgLib camera sequences including pre-plume frames,
imports their frames/labels, and generates the pilot data report. Keep
FIGLIB_SCOPE="annotated" for the pilot; full_figlib_report covers the full release.
Downloads and model snapshots require substantial disk space and internet.

Open manifests/figlib.event_map.csv. Check that sequences/cameras/dates showing
the SAME physical fire have the same event_id. Set reviewed=1 only for checked
rows. Same-date grouping is an unverified proposal, not proof of event identity.
Never split images randomly. Then run:

  .venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action freeze
  .venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action download_models

The default held-out pilot contains 250 annotated smoke frames (50 per size bin)
and 250 smoke-free frames. Event groups are split before image selection. If a
bin has fewer than 50 eligible held-out images, the code stops. Before inference,
you may declare a larger --test-fraction or --no-stratify-size and document the
choice. Do not resample based on model results. Preserve the frozen manifest,
all_splits manifest, and protocol JSON. Image paths are absolute; moving images
requires rebuilding/freezing at their final location before any inference.

prepare and freeze are separate because event identity needs human review.
Do not rerun prepare over a reviewed event map unless you intend to recheck it.

Prompt hashes remain fixed. If extraction fails, compare the extracted text
with PDF page 5 manually and investigate the extractor/version. Do not edit
hashes merely to bypass verification. The pinned pypdf version is recorded.
The native bbox_2d prompt is our project wording, not an official smoke prompt.
Original SmokeyNet metadata supplies annotations. Unused auxiliary HPWREN CSVs
are no longer downloaded by default; the module exposes --auxiliary-csv.

3. SUBMIT THE JOBS

After setup/data/model preparation:

  bash run_wildfire.sh submit

This command submits four jobs and prints their IDs:
  1) One GPU job checks FIVE images with 3B and FIVE with 7B (30 requests).
  2) A 3B GPU job starts only after the smoke test succeeds.
  3) A 7B GPU job also starts after the smoke test; it is independent of 3B.
  4) A CPU evaluation job starts only after BOTH model jobs succeed.

The two full model jobs can run concurrently when the scheduler allocates two
GPUs. Each requests one A100, 2 CPUs, 48 GB host RAM, and 4 hours in work1.
Evaluation requests 2 CPUs, 8 GB host RAM, and 30 minutes, with no GPU request.
EVAL_PARTITION defaults to work1; set it to your CPU partition if needed.
Apply your site's account/QOS settings if required. The Slurm logic has been
checked using simulated submissions, not an actual Palmetto queue.

For just the two-model smoke check:
  sbatch run_wildfire.sh

Inspect wildfire-JOBID.out/.err and:
  reports/baseline_native/smoke_test_boxes_3b/
  reports/baseline_native/smoke_test_boxes_7b/

For individual model submissions after the check:
  sbatch --export=ALL,RUN_ACTION=run_3b run_wildfire.sh
  sbatch --export=ALL,RUN_ACTION=run_7b run_wildfire.sh

After both complete, you can evaluate directly on a CPU node:
  .venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action evaluate

The GPU job defaults to offline loading from PROJECT_DIR/.cache/huggingface.
Keep any HF_HOME override consistent between downloads and batch jobs. If your
GPU nodes have internet, OFFLINE=0 bash run_wildfire.sh submit permits online
loading. The default pipeline does not download datasets/weights in GPU jobs.

Four hours is a per-job wall-time request, not a completion estimate. Each
response is immediately checkpointed. After a timeout or other failure, failed
dependents are cancelled. Fix the issue and rerun the same submission command;
completed responses resume from stable model-specific directories. Do not launch
a duplicate pipeline while its earlier model jobs are still running.

4. IMAGE RESOLUTION AND DECLARED FALLBACK

Primary defaults now match the published Qwen2.5-VL processor pixel limits:
  MIN_PIXELS = 3,136
  MAX_PIXELS = 12,845,056

A 3072x2048 (6.29 MP) frame is below this cap. It is processed near its original
resolution, with dimensions rounded to the processor's multiples of 28. It is
roughly 8,000 merged visual tokens. Actual input dimensions and token counts are
logged. Both models undergo the five-image check before full inference. A100
memory capacity and generation length still affect fit; successful GPU inference
has not been demonstrated in the preparation environment.

SmokeBench reports temperature 0.5 but does not specify this image-resolution
cap. Native-size input is a declared primary setting, not a claim that the
paper definitely used identical preprocessing. The former 3.2 MP cap was a
substantial downsampling choice and should not be treated as an exact replication.

If the 7B check runs out of GPU memory, consider a larger-memory GPU first. If
that is unavailable, explicitly declare the lower-resolution fallback for BOTH
models and start fresh output directories:

  MAX_PIXELS=3211264 RUN_DIR=runs/baseline_3mp REPORT_DIR=reports/baseline_3mp bash run_wildfire.sh submit

The code never silently lowers resolution. Do not mix native and fallback
results. At 3.2 MP, a 6.29 MP frame keeps about 51% of its area and 71% of its
linear dimensions, subject to rounding. This can change small-smoke detection.
If using the notebook instead, set MAX_PIXELS and BOTH output directories before
running the fallback smoke test and full runs.

5. DECODING CONFIGURATION AND PARSING

Primary settings: BF16, SDPA, batch size 1, temperature 0.5, top_p=1, top_k=0,
repetition_penalty=1.05, one beam, 8 classification tokens, 384 box-output tokens.
REPETITION_PENALTY is configurable in the cell/CLI/Slurm environment and logged.

The published 3B/7B generation configs contain repetition_penalty=1.05 and a
very small temperature. Our settings explicitly override temperature and other
decoding choices. top_k=0 disables top-k filtering; Transformers 4.51.3 otherwise
defaults to 50 when absent from the model config. SmokeBench does not specify
these controls, so report our choices. Do not claim every inference backend
would apply identical defaults.

Each run.json records model.generation_config.to_dict() before overrides,
explicit per-task overrides, the complete per-task GenerationConfig supplied
to generate(), semantic decoding signatures, and model/package/code versions.
Each response logs its generation-config hash and per-request seed. Effective
settings participate in resume checks and cross-model comparison checks.
Model-native stopping/padding token IDs are preserved. Output length is also
bounded by the declared max_new_tokens for the task.

The two box prompts use the same per-image grounding seed. This controls the
random stream but does not guarantee bitwise reproducibility across hardware,
CUDA, or library versions. One draw at temperature 0.5 still has sampling noise.

Classification accepts only True/False with an optional SINGLE trailing period,
after the existing whitespace/case/fence normalization. It rejects prose, multiple
answers, extra periods, and exclamation marks. True. therefore scores as True.
Separate strict-parser accuracy/invalid rates retain the original formatting
behavior; classification_period_recovered_rate isolates the newly recovered cases.
Invalid replies are never converted into negative predictions.

6. PLANNED GREEDY-DECODING COMPARISON

After the primary experiment, submit the planned secondary condition:
  bash run_wildfire.sh submit_t0

This repeats the two-model check and split model jobs at temperature 0, saving
runs/baseline_native_t0/{3b,7b} and reports/baseline_native_t0/. The actual generation
config uses do_sample=False; temperature=1 and top_k=50 are neutral inactive
values in greedy mode, avoiding misleading sampling warnings. Repetition penalty
remains 1.05. The reported requested temperature is 0. This tests sensitivity to
decoding choice; it does not supply confidence intervals over images or fires.

Jupyter ACTION="run_t0" is a sequential convenience for the same secondary
condition. ACTION="run_all" remains available for sequential primary inference,
but split Slurm jobs are the recommended full-run workflow.

There are 3,000 requests per full condition (500 images x 3 tasks x 2 models),
plus 30 requests for its two-model smoke check. Running both temperatures requires
6,000 full-run requests plus the checks. Model loading adds runtime to each job.

7. OUTPUTS AND METRICS

  runs/baseline_native/3b/run.json
  runs/baseline_native/3b/predictions.jsonl
  runs/baseline_native/7b/run.json
  runs/baseline_native/7b/predictions.jsonl
  reports/baseline_native/results_by_size.csv
  reports/baseline_native/results.md
  reports/baseline_native/per_image_metrics.csv
  reports/baseline_native/paired_prompt_differences.csv
  reports/baseline_native/metric_definitions.json

The new output directories separate this revision from any earlier 3.2 MP runs.
Code/config changes also make resume reject incompatible output directories.

Classification is asked once per image/model using the exact paper prompt, so
its accuracy is shared across both localization-prompt rows. Box-presence
accuracy is reported separately for each box prompt. mIoU uses annotated smoke
positives, with invalid/missing boxes scoring zero; smoke-free images are excluded.
The CSV includes relaxed and strict classification diagnostics, box parsing and
schema metrics, strict-schema mIoU, and coordinate clipping rates.

Bounding boxes use absolute pixels in the actual processed image, mapped back
to the original dimensions. No 0-1000 normalization is applied. Smoke-size bins
use original-image ground-truth area. These are single-image baselines before
future temporal-contrast experiments.

8. FULL DATA REPORTS AND OTHER ACTIONS

  .venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action full_figlib_report
  .venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action download_pyronear
  .venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action prepare_pyronear
  .venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action setup_llamafactory

full_figlib_report uses paper315 and a separate data/figlib_full/ download,
manifests/figlib_full.jsonl, and reports/figlib_full_data/. This needs disk for a
second copy of the 145 overlapping sequences and protects the pilot manifests.
Report measured sequence/frame counts, spacing, and annotation coverage. Camera
sequence count is not the number of independently verified physical fire events.

PyroNear import creates a data report for the cross-dataset subset, excluding
recognized FIgLib/HPWREN sources. Its event identities must also be reviewed
before freezing a separate test set; its data-import action does not run models.
LLaMA-Factory installs separately into .venv-llamafactory for later fine-tuning.
Other actions: status, preview, tests. To use advanced module commands, set
PYTHONPATH to the exact Sources path printed by the runner, then use
.venv/bin/python -m wildfire.data --help (or wildfire.download --help).

9. COUNTS, SAMPLE SCOPE, AND SOURCES

SmokeBench section 3.1 lists 5,046 annotated positives plus 1,000 non-smoke
negatives, totaling 6,046. Its negative selection protocol is not fully specified;
this pilot does not claim the same negative IDs or class balance. The pinned
SmokeyNet metadata contains 24,758 listed frames across 315 sequences versus the
paper's 24,800 images, and boxes for 5,046 frames across 145 sequences. Reports
should use actual imported counts.

Pilot positives are annotated, quality-filtered frames; positive accuracy does
not describe every post-plume frame. Default negatives are pre-plume frames from
the annotated-sequence collection, not arbitrary smoke-free imagery or guaranteed
one-to-one camera matches. The pilot uses 250/250 class balance. Size-bin accuracy
is sensitivity on positives; with 50 images, one decision changes it by 2 points.
Effective sample size is constrained by the number of independent fire groups.
Filename offsets measure minutes since first visible plume, not confirmed ignition.

Sources:
  https://arxiv.org/html/2512.11215v1 (sections 3.1 and 4.2)
  https://arxiv.org/abs/2112.08598
  https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/generation_config.json
  https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/raw/main/generation_config.json
  https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/raw/main/preprocessor_config.json
  https://slurm.schedmd.com/sbatch.html (afterok dependencies)
Original metadata is fetched from the pinned author-repository commit and SHA-256
checked before its restricted numeric deserialization. Prompt text, hashes, image
hashes, model revisions, config, seeds, and raw responses are retained for auditing.

10. VALIDATION STATUS

The original pipeline was updated for explicit decoding configuration, native-size
input limits, optional trailing-period classification, dual-model checks, and split
Slurm jobs. Seventeen CPU tests pass, including actual Transformers 4.51.3
GenerationConfig serialization/overrides, strict-versus-relaxed parsing metrics,
event-disjoint splits, coordinate mapping, and a synthetic data/evaluation workflow.
Boundary regressions verify raw-label preservation, audit/report counts, rejection
of overflow above one pixel, and rejection of invalid or empty boxes. The actual
2048x1536 JPEG that triggered the error also imports with xmax corrected to 2048.
Python compilation, one-cell/source identity, and single-launcher checks pass.
Slurm argument routing and dependencies are checked with a local sbatch stub.
No real cluster jobs were submitted here. The validation environment has no CUDA
GPU; real model inference, memory fit, and accuracy/mIoU are still unmeasured.
''',
    'requirements-data.txt': r'''numpy==1.26.4
Pillow==11.2.1
pypdf==5.4.0
gdown==5.2.0
''',
    'requirements-inference.txt': r'''-r requirements-data.txt
torch==2.6.0
torchvision==0.21.0
transformers==4.51.3
accelerate==1.6.0
ipykernel==6.29.5
jupyterlab==4.4.2
''',
    'tests/test_baseline.py': r'''import argparse
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from wildfire.common import (classification, parse_boxes, rescale_boxes, region_iou, union_area,
                             smoke_bin, validate_manifest, write_jsonl, write_json, sha256_file)
from wildfire.data import (split_rows, balanced_take, import_figlib, import_pyro, freeze,
                           figlib_boxes_in_bounds, report)
from wildfire.evaluate import score_image, evaluate, summarize
from wildfire.infer import recover_jsonl, task_generation_config, decoding_signature
from wildfire.download import safe_extract


def row(i, event=None):
    return {'image_id':str(i),'image_path':f'{i}.jpg','dataset':'fixture','sequence_id':f'camera{i}',
            'event_id':event or f'fire{i}','group_verified':True,'width':200,'height':100,
            'smoke':True,'boxes':[[10.,10.,30.,30.]],'bbox_status':'annotated',
            'source':'synthetic_test','annotation_source':'test only','timestamp_utc':i*60,
            'minutes_since_visible_plume':None,'quality_flags':[]}


class MetricsTests(unittest.TestCase):
    def test_boolean_period_recovery_preserves_strict_diagnostic(self):
        for text, expected in [('True.',True),('false.',False),('  TRUE.  ',True),('```json\nFalse.\n```',False)]:
            self.assertIs(classification(text),expected)
            self.assertIsNone(classification(text,strict=True))
        for text in ['True..','True. False.','True because smoke','False!','not true','"True"']:
            self.assertIsNone(classification(text))
        result=score_image(row(1),{'class_prediction':True,'class_prediction_strict':None},
                           {'parse_status':'ok','schema_compliant':True,'boxes_original_pixels':[[10,10,30,30]]})
        report=summarize([result],'fixture','native','Overall',False)
        self.assertEqual(report['classification_accuracy'],1)
        self.assertEqual(report['classification_invalid_rate'],0)
        self.assertEqual(report['classification_strict_accuracy'],0)
        self.assertEqual(report['classification_strict_invalid_rate'],1)
        self.assertEqual(report['classification_period_recovered_rate'],1)

    def test_coordinate_mapping(self):
        boxes,clipped=rescale_boxes([[20,20,60,60]],400,200,200,100)
        self.assertEqual(boxes,[[10,10,30,30]])
        self.assertFalse(clipped);self.assertEqual(region_iou(boxes,[[10,10,30,30]]),1)

    def test_iou_handles_extra_and_overlapping_boxes(self):
        self.assertAlmostEqual(region_iou([[0,0,10,10],[20,0,30,10]],[[0,0,10,10]]),0.5)
        self.assertEqual(union_area([[0,0,10,10],[5,0,15,10]]),150)
        self.assertIsNone(region_iou([],[]));self.assertEqual(region_iou([],[[0,0,1,1]]),0)

    def test_parsing_does_not_fabricate_detections(self):
        self.assertIsNone(classification('There is no smoke'))
        self.assertIs(classification('False'),False)
        b,status,ok=parse_boxes('[{"bbox_2d":[1,2,3,4]}]','smokebench')
        self.assertEqual(status,'ok');self.assertFalse(ok);self.assertEqual(b,[[1,2,3,4]])
        for text in ['not smoke','[[1,2,NaN,4]]','[[5,5,1,1]]','{"x": []}']:
            self.assertNotEqual(parse_boxes(text,'native')[1],'ok')
        self.assertEqual(parse_boxes('[]','native'),([], 'ok',True))

    def test_failure_denominators(self):
        gt=row(1)
        r=score_image(gt,{'class_prediction':None},{'parse_status':'invalid_json','schema_compliant':False})
        self.assertEqual(r['iou'],0);self.assertFalse(r['classification_correct'])
        gt['smoke']=False;gt['boxes']=[];gt['bbox_status']='negative'
        r=score_image(gt,{'class_prediction':False},{'parse_status':'ok','schema_compliant':True,'boxes_original_pixels':[]})
        self.assertIsNone(r['iou']);self.assertTrue(r['classification_correct'])

    def test_bin_boundaries(self):
        gt=row(1);gt['boxes']=[[0,0,66,66]]
        self.assertEqual(smoke_bin(gt),'Very Small')
        gt['boxes']=[[0,0,67,66]];self.assertEqual(smoke_bin(gt),'Small')
        gt['boxes']=[[0,0,1,1]];self.assertEqual(smoke_bin(gt),'Outside paper range')


class DataTests(unittest.TestCase):
    def test_figlib_one_pixel_overflow_has_audit_and_raw_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); seq=root/'20180605_FIRE_rm-w-mobo-c'; seq.mkdir()
            stem='1528232946_+01740'
            Image.new('RGB',(2048,1536)).save(seq/(stem+'.jpg'))
            key=seq.name+'/'+stem; raw=[[1326.0,583.0,2049.0,928.0]]
            metadata=root/'metadata.json'
            write_json(metadata,{'bbox_labels':{key:raw},'fire_to_images':{seq.name:[key]}})
            original_bytes=metadata.read_bytes(); out=root/'manifest.jsonl'
            args=argparse.Namespace(root=str(root),metadata=str(metadata),annotations=None,
                                    voc_one_based=False,out=str(out),annotation_source='fixture')
            import_figlib(args)
            record=json.loads(out.read_text()); validate_manifest([record])
            self.assertEqual(record['boxes'],[[1326.,583.,2048.,928.]])
            self.assertEqual(record['boxes_raw'],raw)
            self.assertTrue(record['smoke']); self.assertEqual(record['bbox_status'],'annotated')
            self.assertEqual(record['bbox_boundary_corrections'][0]['max_overflow_px'],1.)
            self.assertEqual(metadata.read_bytes(),original_bytes)
            audit=json.loads(out.with_suffix('.bbox_audit.json').read_text())
            self.assertEqual((audit['corrected_images'],audit['corrected_boxes'],audit['rejected_images']),(1,1,0))
            report(argparse.Namespace(manifest=str(out),out=str(root/'report')))
            summary=json.loads((root/'report/data_report.json').read_text())
            self.assertEqual(summary['bbox_boundary_corrected_images'],1)

    def test_figlib_boundary_policy_rejects_invalid_boxes(self):
        for box in [[0,0,2050,900],[20,10,5,15],[5,5,5,6],
                    [float('nan'),0,10,10],[0,0,float('inf'),10],
                    [2048,10,2049,20],[0,0,1]]:
            with self.subTest(box=box):
                with self.assertRaises(ValueError):
                    figlib_boxes_in_bounds([box],2048,1536,'fixture')
        raw=[[-1,-1,2049,1537],[0,0,2048,1536],[10,10,20,20]]
        corrected,changes=figlib_boxes_in_bounds(raw,2048,1536,'fixture')
        self.assertEqual(corrected,[[0,0,2048,1536],[0,0,2048,1536],[10,10,20,20]])
        self.assertEqual(len(changes),1); self.assertEqual(raw[0],[-1,-1,2049,1537])

    def test_figlib_large_overflow_blocks_manifest_and_keeps_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); seq=root/'20260101_FIRE_camera'; seq.mkdir()
            key=seq.name+'/1767225600_+00000'
            Image.new('RGB',(200,100)).save(seq/'1767225600_+00000.jpg')
            meta=root/'metadata.json'
            write_json(meta,{'bbox_labels':{key:[[10,10,202,80]]},'fire_to_images':{seq.name:[key]}})
            out=root/'manifest.jsonl'
            args=argparse.Namespace(root=str(root),metadata=str(meta),annotations=None,
                                    voc_one_based=False,out=str(out),annotation_source='fixture')
            with self.assertRaisesRegex(ValueError,'annotation errors require review'):
                import_figlib(args)
            self.assertFalse(out.exists()); self.assertFalse(out.with_suffix('.event_map.csv').exists())
            audit=json.loads(out.with_suffix('.bbox_audit.json').read_text())
            self.assertEqual(audit['rejected_images'],1)
            self.assertIn('image=200x100',audit['errors'][0]['reason'])

    def test_event_disjoint_split_across_cameras(self):
        rows=[row(i,f'fire{i//3}') for i in range(60)]
        split=split_rows(rows);events={s:{r['event_id'] for r in split if r['split']==s} for s in ['train','val','test']}
        self.assertFalse(events['train']&events['test']);self.assertFalse(events['val']&events['test'])
        self.assertEqual(split,split_rows(rows))

    def test_no_silent_negative_from_missing_annotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); seq=root/'20260101_FIRE_camera'
            seq.mkdir();Image.new('RGB',(200,100)).save(seq/'1767225600_+00000.jpg')
            out=root/'manifest.jsonl'
            args=argparse.Namespace(root=str(root),metadata=None,annotations=None,voc_one_based=False,out=str(out),annotation_source='fixture')
            import_figlib(args)
            r=json.loads(out.read_text());self.assertTrue(r['smoke']);self.assertEqual(r['bbox_status'],'unannotated')

    def test_pyro_excludes_figlib_and_parses_yolo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,source in [('20260101_FIRE_camera','hpwren'),('20260201_france','pyronear')]:
                seq=root/'test'/name;(seq/'labels').mkdir(parents=True)
                Image.new('RGB',(200,100)).save(seq/'2026_02_01T12_00_00.jpg')
                (seq/'metadata.json').write_text(json.dumps({'video':name,'source':source,'event_id':name}))
                (seq/'labels'/'2026_02_01T12_00_00.txt').write_text('0 0.5 0.5 0.5 0.5\n')
            out=root/'out.jsonl'
            import_pyro(argparse.Namespace(root=str(root),subset='cross',missing_label_is_negative=False,smoke_class_id=0,out=str(out)))
            records=[json.loads(x) for x in out.read_text().splitlines()]
            self.assertEqual(len(records),1);self.assertEqual(records[0]['boxes'],[[50,25,150,75]])

    def test_archive_rejects_traversal(self):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.zip'
            with zipfile.ZipFile(p,'w') as z:z.writestr('../escape.txt','bad')
            with self.assertRaises(ValueError):safe_extract(p,Path(tmp)/'out')

    def test_resume_repairs_only_partial_final_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'predictions.jsonl';p.write_text('{"image_id":"one"}\n{"broken":')
            self.assertEqual(recover_jsonl(p),[{'image_id':'one'}])
            self.assertEqual(p.read_text(),'{"image_id":"one"}\n')
            p.write_text('not json\n{"valid":1}\n')
            with self.assertRaises(ValueError):recover_jsonl(p)

    def test_frozen_subset_and_evaluation_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); rows=[]
            for i in range(120):
                r=row(i,f'event{i//6}');p=root/f'{i}.png'
                Image.new('RGB',(200,100),(i,100,100)).save(p);r['image_path']=str(p)
                if i%2:r.update(smoke=False,boxes=[],bbox_status='negative')
                rows.append(r)
            manifest=root/'all.jsonl';write_jsonl(manifest,rows)
            subset=root/'sample.jsonl'
            freeze(argparse.Namespace(manifest=str(manifest),event_map=None,provisional=False,seed=42,
                       test_fraction=0.3,val_fraction=0.1,n=20,positives=10,stratify_size=False,out=str(subset)))
            gt=[json.loads(x) for x in subset.read_text().splitlines()]
            run=root/'run';run.mkdir()
            write_json(run/'run.json',{'config_id':'fixture','config':{
                'manifest_sha256':sha256_file(subset),'selected_ids':[r['image_id'] for r in gt],
                'model_id':'TEST/FIXTURE_ONLY','provisional':False}})
            outputs=[]
            for r in gt:
                outputs.append({'config_id':'fixture','image_id':r['image_id'],'task':'classification','class_prediction':r['smoke'],'parse_status':'ok'})
                for task in ['smokebench','native']:
                    outputs.append({'config_id':'fixture','image_id':r['image_id'],'task':task,
                                    'parse_status':'ok','schema_compliant':True,'boxes_original_pixels':r['boxes']})
            write_jsonl(run/'predictions.jsonl',outputs)
            evaluate(subset,[run],root/'report')
            import csv
            with (root/'report/results_by_size.csv').open() as stream:
                results=list(csv.DictReader(stream))
            overall=[r for r in results if r['bin']=='Overall']
            self.assertEqual(len(overall),2)
            self.assertTrue(all(float(r['miou_positive'])==1 for r in overall))
            self.assertTrue(all(float(r['classification_accuracy'])==1 for r in overall))
            self.assertTrue(all(int(r['n_bbox_scored'])==10 for r in overall))


class GenerationTests(unittest.TestCase):
    def test_explicit_sampling_settings_and_serialization(self):
        from transformers import GenerationConfig
        base=GenerationConfig(do_sample=True,temperature=1e-6,repetition_penalty=1.05,
                              bos_token_id=151643,pad_token_id=151643,eos_token_id=[151645,151643])
        before=base.to_dict()
        effective,overrides=task_generation_config(base,0.5,1.05,384)
        self.assertEqual(base.to_dict(),before)
        self.assertEqual(base.top_k,50)
        for key,value in {'temperature':0.5,'top_k':0,'top_p':1.0,'repetition_penalty':1.05,
                          'max_new_tokens':384,'do_sample':True}.items():
            self.assertEqual(getattr(effective,key),value)
            self.assertEqual(effective.to_dict()[key],value)
            self.assertEqual(overrides[key],value)
        restored=GenerationConfig.from_dict(json.loads(json.dumps(effective.to_dict())))
        self.assertEqual(decoding_signature(restored),decoding_signature(effective))
        other,_=task_generation_config(base,0.5,1.0,384)
        self.assertNotEqual(decoding_signature(other),decoding_signature(effective))

    def test_greedy_mode_keeps_penalty_and_disables_sampling(self):
        from transformers import GenerationConfig
        base=GenerationConfig(do_sample=True,temperature=1e-6,repetition_penalty=1.05)
        effective,overrides=task_generation_config(base,0,1.05,8)
        self.assertFalse(effective.do_sample)
        self.assertEqual(effective.temperature,1.0)
        self.assertEqual(effective.top_k,50)
        self.assertEqual(effective.repetition_penalty,1.05)
        self.assertEqual(effective.max_new_tokens,8)


if __name__=='__main__':unittest.main()
''',
}

def materialize(project):
    """Write included sources into a versioned folder without replacing edits."""
    digest = hashlib.sha256(json.dumps(BUNDLED_FILES, sort_keys=True).encode()).hexdigest()
    code_dir = project / "_wildfire_code" / digest[:16]
    for name, source in BUNDLED_FILES.items():
        path = code_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = source.encode("utf-8")
        if path.exists():
            if path.read_bytes() != expected:
                raise RuntimeError(f"Embedded source was edited: {path}. Restore it or use a fresh project directory.")
        else:
            temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
            temporary.write_bytes(expected)
            temporary.replace(path)
    return code_dir


def execute(command, project, env):
    print("\n$ " + shlex.join([str(v) for v in command]), flush=True)
    proc = subprocess.Popen([str(v) for v in command], cwd=project, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    previous = signal.getsignal(signal.SIGTERM)
    def terminate(_signum, _frame):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, terminate)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
        status = proc.wait()
        if status:
            raise subprocess.CalledProcessError(status, command)
    finally:
        signal.signal(signal.SIGTERM, previous)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        proc.stdout.close()


def main(argv=None):
    names = ["help", "status", "setup", "setup_llamafactory", "tests", "prompts",
             "prepare", "download_figlib", "prepare_figlib", "freeze", "download_models",
             "smoke_test", "run_all", "run_t0", "run_3b", "run_7b", "evaluate", "preview",
             "full_figlib_report", "download_pyronear", "prepare_pyronear"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=names, default=ACTION)
    parser.add_argument("--project-dir", type=Path, default=PROJECT_DIR)
    parser.add_argument("--python-bin", default=BASE_PYTHON,
                        help="Python 3.11 interpreter used to create the separate environments")
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=OFFLINE)
    parser.add_argument("--figlib-scope", choices=["annotated", "paper315", "current"], default=FIGLIB_SCOPE)
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--run-dir", default=RUN_DIR)
    parser.add_argument("--report-dir", default=REPORT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-images", type=int, default=N_IMAGES)
    parser.add_argument("--n-smoke", type=int, default=N_SMOKE)
    parser.add_argument("--test-fraction", type=float, default=TEST_EVENT_FRACTION)
    parser.add_argument("--val-fraction", type=float, default=VAL_EVENT_FRACTION)
    parser.add_argument("--stratify-size", action=argparse.BooleanOptionalAction, default=STRATIFY_SMOKE_SIZE)
    parser.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    parser.add_argument("--min-pixels", type=int, default=MIN_PIXELS)
    parser.add_argument("--repetition-penalty", type=float, default=REPETITION_PENALTY)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    args = parser.parse_args(argv)
    if args.action not in names:
        parser.error(f"Unknown action {args.action}")
    project = args.project_dir.expanduser().resolve()
    project.mkdir(parents=True, exist_ok=True)
    code_dir = materialize(project)
    python = project / ".venv" / "bin" / "python"
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONNOUSERSITE"] = "1"
    # Isolate our package and cache consistently across notebook and Slurm runs.
    env["PYTHONPATH"] = str(code_dir)
    env.setdefault("HF_HOME", str(project / ".cache" / "huggingface"))
    if args.offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    print(f"Project directory: {project}\nAction: {args.action}\nSources: {code_dir}", flush=True)
    if args.action == "help":
        print(HELP)
        return
    if args.action == "status":
        for label, path in [
            ("Environment", python), ("Prompts", project / "data/prompts/prompts.json"),
            ("Review event map", project / "manifests/figlib.event_map.csv"),
            ("Frozen images", project / args.manifest),
            ("3B completion", project / args.run_dir / "3b/completion.json"),
            ("7B completion", project / args.run_dir / "7b/completion.json"),
            ("Results", project / args.report_dir / "results_by_size.csv")]:
            print(f"{'EXISTS ' if path.exists() else 'MISSING'} | {label}: {path}")
        return
    if args.offline and args.action in {"setup", "setup_llamafactory", "prompts", "prepare",
                                         "download_figlib", "download_models", "download_pyronear", "full_figlib_report"}:
        parser.error(f"{args.action} requires internet. Use --no-offline / OFFLINE=False.")

    def run(command):
        execute(command, project, env)

    def py(module, *values):
        return [str(python), "-m", module, *map(str, values)]

    if args.action in {"setup", "setup_llamafactory"}:
        run([args.python_bin, "-c", "import sys; assert sys.version_info[:2] == (3,11), 'Use Python 3.11; set BASE_PYTHON or --python-bin to its absolute path'"])
        env_path = project / (".venv" if args.action == "setup" else ".venv-llamafactory")
        run([args.python_bin, "-m", "venv", str(env_path)])
        env_python = str(env_path / "bin/python")
        run([env_python, "-m", "pip", "install", "--upgrade", "pip"])
        if args.action == "setup":
            run([env_python, "-m", "pip", "install", "-r", str(code_dir / "requirements-inference.txt")])
        else:
            run([env_python, "-m", "pip", "install", "torch==2.6.0", "torchvision==0.21.0"])
            run([env_python, "-m", "pip", "install", "llamafactory==0.9.3"])
        run([env_python, "-m", "pip", "check"])
        target = "environment-installed.txt" if args.action == "setup" else "environment-llamafactory-installed.txt"
        run([env_python, "-c", "import pathlib, subprocess, sys; pathlib.Path(sys.argv[1]).write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))", target])
        if args.action == "setup":
            run(py("unittest", "discover", "-s", code_dir / "tests", "-v"))
        else:
            run([str(env_path / "bin/llamafactory-cli"), "help"])
        print(f"Setup finished: {env_python}")
        return
    if not python.is_file():
        raise FileNotFoundError(f"Run ACTION='setup' first. Missing separate environment: {python}")

    report_dir = Path(args.report_dir)
    run_dir = Path(args.run_dir)
    t0_run_dir = run_dir.with_name(run_dir.name + "_t0")
    t0_report_dir = report_dir.with_name(report_dir.name + "_t0")
    infer = ["--manifest", args.manifest, "--max-pixels", args.max_pixels,
             "--min-pixels", args.min_pixels, "--repetition-penalty", args.repetition_penalty, "--seed", args.seed]
    if args.offline:
        infer += ["--offline"]
    infer_t0 = infer + ["--temperature", 0]
    infer += ["--temperature", args.temperature]
    freeze = ["--manifest", "manifests/figlib.jsonl", "--event-map", "manifests/figlib.event_map.csv",
              "--n", args.n_images, "--positives", args.n_smoke, "--seed", args.seed,
              "--test-fraction", args.test_fraction, "--val-fraction", args.val_fraction,
              "--out", args.manifest]
    if args.stratify_size:
        freeze += ["--stratify-size"]
    actions = {
        "tests": [py("unittest", "discover", "-s", code_dir / "tests", "-v")],
        "prompts": [py("wildfire.download", "prompts")],
        "download_figlib": [py("wildfire.download", "figlib", "--scope", args.figlib_scope)],
        "prepare_figlib": [
            py("wildfire.data", "figlib", "--root", "data/figlib/images", "--metadata", "data/figlib/metadata.json", "--out", "manifests/figlib.jsonl"),
            py("wildfire.data", "report", "--manifest", "manifests/figlib.jsonl", "--out", "reports/figlib_data")],
        "freeze": [py("wildfire.data", "freeze", *freeze)],
        "download_models": [py("wildfire.models", "--model", "both")],
        "smoke_test": [
            py("wildfire.infer", *infer, "--model", "3b", "--limit", "5", "--output", run_dir / "smoke_test_3b"),
            py("wildfire.preview", "--manifest", args.manifest, "--run", run_dir / "smoke_test_3b", "--n", "5", "--out", report_dir / "smoke_test_boxes_3b"),
            py("wildfire.infer", *infer, "--model", "7b", "--limit", "5", "--output", run_dir / "smoke_test_7b"),
            py("wildfire.preview", "--manifest", args.manifest, "--run", run_dir / "smoke_test_7b", "--n", "5", "--out", report_dir / "smoke_test_boxes_7b")],
        "run_3b": [py("wildfire.infer", *infer, "--model", "3b", "--output", run_dir / "3b")],
        "run_7b": [py("wildfire.infer", *infer, "--model", "7b", "--output", run_dir / "7b")],
        "evaluate": [py("wildfire.evaluate", "--manifest", args.manifest, "--runs", run_dir / "3b", run_dir / "7b", "--out", report_dir)],
        "preview": [py("wildfire.preview", "--manifest", args.manifest, "--run", run_dir / "7b", "--out", report_dir / "overlays_7b")],
        "run_t0": [
            py("wildfire.infer", *infer_t0, "--model", "3b", "--output", t0_run_dir / "3b"),
            py("wildfire.infer", *infer_t0, "--model", "7b", "--output", t0_run_dir / "7b"),
            py("wildfire.evaluate", "--manifest", args.manifest, "--runs", t0_run_dir / "3b", t0_run_dir / "7b", "--out", t0_report_dir)],
        "full_figlib_report": [
            py("wildfire.download", "figlib", "--scope", "paper315", "--out", "data/figlib_full"),
            py("wildfire.data", "figlib", "--root", "data/figlib_full/images", "--metadata", "data/figlib_full/metadata.json", "--out", "manifests/figlib_full.jsonl"),
            py("wildfire.data", "report", "--manifest", "manifests/figlib_full.jsonl", "--out", "reports/figlib_full_data")],
        "download_pyronear": [py("wildfire.download", "pyronear")],
        "prepare_pyronear": [
            py("wildfire.data", "pyronear", "--root", "data/pyronear/extracted", "--subset", "cross", "--out", "manifests/pyronear_cross.jsonl"),
            py("wildfire.data", "report", "--manifest", "manifests/pyronear_cross.jsonl", "--out", "reports/pyronear_data")],
    }
    actions["prepare"] = actions["prompts"] + actions["download_figlib"] + actions["prepare_figlib"]
    actions["run_all"] = actions["run_3b"] + actions["run_7b"] + actions["evaluate"]
    for command in actions[args.action]:
        run(command)
    if args.action in {"prepare", "prepare_figlib"}:
        print("NEXT: Review manifests/figlib.event_map.csv, then run 'freeze'.")
    if args.action in {"run_all", "evaluate"}:
        print(f"Results: {project / report_dir / 'results_by_size.csv'}")
    if args.action == "run_t0":
        print(f"Secondary results: {project / t0_report_dir / 'results_by_size.csv'}")
    print(f"Action '{args.action}' completed.", flush=True)


if __name__ == "__main__":
    # A notebook's -f kernel arguments must never be parsed as our CLI flags.
    in_notebook = "get_ipython" in globals() or "ipykernel" in sys.modules
    try:
        main([] if in_notebook else None)
    except KeyboardInterrupt:
        print("Stopped. Saved inference responses remain available for resume.")
        if not in_notebook:
            raise SystemExit(130)
        raise
    except subprocess.CalledProcessError as error:
        print(f"ERROR: command failed (exit {error.returncode}). Read its output above.", file=sys.stderr)
        if not in_notebook:
            raise SystemExit(error.returncode if error.returncode > 0 else 128 - error.returncode)
        raise

# END OF COMPLETE WILDFIRE ONE-CELL CODE
