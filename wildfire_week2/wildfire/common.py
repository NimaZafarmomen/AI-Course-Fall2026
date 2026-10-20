from __future__ import annotations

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
