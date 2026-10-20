#!/bin/bash
#SBATCH --job-name=pyro_data
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=04:00:00
#SBATCH --output=pyro-data-%j.out
#SBATCH --error=pyro-data-%j.err

# Run: bash run_pyronear_report.sh
# Or:  sbatch run_pyronear_report.sh
# CPU-only download and inventory; no Qwen inference, setup or FIgLib re-import.
# Existing project .venv and wildfire_one_cell.py are the only prerequisites.
# Optional: PYRO_REPORT_ONLY=1 bash run_pyronear_report.sh (existing extraction).
set -euo pipefail
WORKDIR="${WILDFIRE_PROJECT_DIR:-/home/nzafarm/results2/AgenticAI}"
cd "$WORKDIR"
PYTHON_BIN="$WORKDIR/.venv/bin/python"
[[ -x "$PYTHON_BIN" ]] || { echo "Missing $PYTHON_BIN" >&2; exit 1; }
export PYTHONUNBUFFERED=1

if [[ "${PYRO_REPORT_ONLY:-0}" != 1 ]]; then
    [[ -f wildfire_one_cell.py ]] || { echo "Missing wildfire_one_cell.py" >&2; exit 1; }
    mkdir -p data/pyronear
    echo "Data destination: $(realpath data/pyronear)"
    df -h data/pyronear
    echo "Downloading the author video archive (about 9.3 GB compressed; extraction needs additional space)."
    "$PYTHON_BIN" wildfire_one_cell.py --project-dir "$WORKDIR" \
        --action download_pyronear --no-offline
fi

"$PYTHON_BIN" - "$WORKDIR" <<'PYRO_AUDIT_PY'
"""Full archive inventory, preserving missing annotations as unknown.

This is a data report, not a train/test split or a model evaluation.
No files outside reports/pyronear_full_data are written by this audit.
"""
import collections
import csv
import datetime as dt
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import zipfile
from PIL import Image

PROJECT = Path(sys.argv[1]).resolve()
ROOT = PROJECT / "data/pyronear/extracted"
ARCHIVE = PROJECT / "data/pyronear/pyronear2025.zip"
OUT = PROJECT / "reports/pyronear_full_data"
REPO = "https://github.com/joseg20/wildfires2025"
PAPER = "https://arxiv.org/html/2402.05349v3"
DRIVE = "https://drive.google.com/file/d/1ME7H-HTyy9buRxOoNZrPtkw9yXbxVR5r/view"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TIME = re.compile(r"(20\d{2})[_-](\d{2})[_-](\d{2})T(\d{2})[_:-](\d{2})[_:-](\d{2})")
OFFSET = re.compile(r"(?P<ts>\d{10})_(?P<offset>[+-]\d+)$")

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)

def write_csv(path, rows, fields):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

def timing(path):
    m = OFFSET.search(path.stem)
    if m:
        return int(m["ts"]), "unix_seconds", int(m["offset"]) / 60
    m = TIME.search(path.stem)
    if m:
        try:
            # A numeric wall-clock scale for within-sequence differences only.
            # Filename timezone is not assumed to be UTC.
            value = dt.datetime(*map(int, m.groups()))
            return (value - dt.datetime(1970, 1, 1)).total_seconds(), "filename_wall_clock", None
        except ValueError:
            return None, "invalid_filename_date", None
    return None, "unavailable", None

def distribution(values):
    return {"n": len(values), "min": min(values) if values else None,
            "median": statistics.median(values) if values else None,
            "max": max(values) if values else None}

def fmt(value):
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return f"{value:,.3f}".rstrip("0").rstrip(".")
    return f"{value:,}" if isinstance(value, int) else str(value)

def main():
    if not ROOT.is_dir():
        raise SystemExit(f"Missing extracted dataset: {ROOT}")
    OUT.mkdir(parents=True, exist_ok=True)
    # Remove a previous success marker before starting a fresh audit.
    (OUT / "COMPLETE.json").unlink(missing_ok=True)
    images = sorted(p for p in ROOT.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not images:
        raise SystemExit("No images found. Download/extraction has not completed.")
    print(f"Auditing {len(images):,} image files in {ROOT}", flush=True)
    rows, issues, groups, meta_cache = [], [], collections.defaultdict(list), {}
    class_counts = collections.Counter()
    used_labels = set()
    for i, path in enumerate(images, 1):
        folder = path.parent.parent if path.parent.name.lower() == "images" else path.parent
        sequence_key = folder.relative_to(ROOT).as_posix()
        if folder not in meta_cache:
            mp = folder / "metadata.json"
            meta = {}
            if mp.exists():
                try:
                    meta = json.loads(mp.read_text(encoding="utf-8-sig"))
                    if not isinstance(meta, dict):
                        raise ValueError("metadata is not a JSON object")
                except (ValueError, OSError) as exc:
                    issues.append({"path": mp.relative_to(ROOT).as_posix(), "issue": str(exc)})
                    meta = {}
            meta_cache[folder] = meta
        meta = meta_cache[folder]
        video = str(meta.get("video") or sequence_key)
        source = str(meta.get("source") or "unknown").strip().lower()
        split = next((p for p in path.relative_to(ROOT).parts if p.lower() in {"train", "val", "test"}), "unknown")
        marker = " ".join((source, video, sequence_key, path.name)).lower()
        if "figlib" in marker or "hpwren" in marker:
            source_status = "exclude_figlib_hpwren"
        elif source in {"unknown", "", "none", "null"}:
            source_status = "unidentified_source"
        elif any(x in source for x in ("synthetic", "google", "internet", "webscrap")):
            source_status = "non_camera_or_synthetic"
        else:
            source_status = "candidate_needs_event_and_overlap_checks"
        candidates = [folder / "labels" / (path.stem + ".txt"), path.with_suffix(".txt")]
        candidates = list(dict.fromkeys(p for p in candidates if p.is_file()))
        label = candidates[0] if candidates else None
        width = height = None
        try:
            with Image.open(path) as im:
                width, height = im.size
            image_status = "header_readable"
        except (OSError, ValueError) as exc:
            image_status = "unreadable_header"
            issues.append({"path": path.relative_to(ROOT).as_posix(), "issue": str(exc)})
        boxes = 0
        classes = []
        label_status = "missing_unknown"
        if label:
            used_labels.update(candidates)
            try:
                content = label.read_text(encoding="utf-8-sig")
                if len(candidates) > 1 and candidates[1].read_text(encoding="utf-8-sig") != content:
                    raise ValueError("conflicting label files")
                lines = [line.strip() for line in content.splitlines() if line.strip()]
                label_status = "empty_negative" if not lines else "bbox_present"
                for line in lines:
                    values = line.split()
                    if len(values) != 5:
                        raise ValueError("expected YOLO class,cx,cy,width,height")
                    cls = int(values[0])
                    cx, cy, bw, bh = map(float, values[1:])
                    if cls < 0 or not all(math.isfinite(x) for x in (cx,cy,bw,bh)):
                        raise ValueError("invalid class or nonfinite coordinates")
                    if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                        raise ValueError("invalid normalized coordinates")
                    # Tiny decimal serialization overshoot is flagged separately.
                    overflow = max(0.0, bw/2-cx, bh/2-cy, cx+bw/2-1, cy+bh/2-1)
                    if overflow > 1e-5:
                        raise ValueError("bounding box outside image extent")
                    if overflow:
                        issues.append({"path": label.relative_to(ROOT).as_posix(),
                                       "issue": f"normalized edge rounding overflow {overflow:.8g}; not edited"})
                    classes.append(cls)
                boxes = len(lines)
                class_counts.update(classes)
            except (ValueError, OSError) as exc:
                label_status = "invalid_unknown"
                boxes, classes = 0, []
                issues.append({"path": label.relative_to(ROOT).as_posix(), "issue": str(exc)})
        ts, time_kind, offset = timing(path)
        explicit_event = next((str(meta[k]) for k in ("event_id", "fire_id", "wildfire_id") if meta.get(k) is not None and str(meta[k]).strip()), "")
        row = {"image_path": path.relative_to(ROOT).as_posix(), "sequence_folder": sequence_key,
               "author_video_id": video, "source": source, "original_split": split,
               "author_event_id": explicit_event, "cross_dataset_status": source_status,
               "width": width, "height": height, "image_status": image_status,
               "label_path": label.relative_to(ROOT).as_posix() if label else "",
               "label_status": label_status, "box_count": boxes,
               "class_ids": ";".join(map(str, sorted(set(classes)))),
               "filename_time_seconds": ts, "filename_time_kind": time_kind,
               "signed_filename_offset_minutes": offset}
        rows.append(row)
        groups[sequence_key].append(row)
        if i % 5000 == 0 or i == len(images):
            print(f"Audited {i:,}/{len(images):,} images", flush=True)

    seq_rows, all_gaps = [], []
    multi_split = collections.defaultdict(set)
    for key, records in sorted(groups.items()):
        kinds = collections.defaultdict(list)
        for r in records:
            if r["filename_time_seconds"] is not None:
                kinds[r["filename_time_kind"]].append(r["filename_time_seconds"])
        gaps = []
        for times in kinds.values():
            times = sorted(set(times))
            gaps.extend(b-a for a,b in zip(times,times[1:]) if b > a)
        all_gaps.extend(gaps)
        first = records[0]
        multi_split[(first["source"], first["author_video_id"])].add(first["original_split"])
        counts = collections.Counter(r["label_status"] for r in records)
        seq_rows.append({"sequence_folder": key, "author_video_id": first["author_video_id"],
            "source": first["source"], "original_split": first["original_split"],
            "author_event_id": first["author_event_id"], "frames": len(records),
            "bbox_frames": counts["bbox_present"], "empty_negative_frames": counts["empty_negative"],
            "missing_label_frames": counts["missing_unknown"], "invalid_label_frames": counts["invalid_unknown"],
            "timestamped_frames": sum(r["filename_time_seconds"] is not None for r in records),
            "min_spacing_seconds": min(gaps) if gaps else None,
            "median_spacing_seconds": statistics.median(gaps) if gaps else None,
            "max_spacing_seconds": max(gaps) if gaps else None,
            "cross_dataset_status": first["cross_dataset_status"]})
    repeated = [{"source": src, "author_video_id": video, "splits": sorted(splits)}
                for (src,video),splits in sorted(multi_split.items()) if len(splits) > 1]
    labels_all = {p for p in ROOT.rglob("*.txt") if p.parent.name.lower() == "labels"}
    orphan_labels = sorted(p.relative_to(ROOT).as_posix() for p in labels_all-used_labels)
    sources = []
    for source in sorted({r["source"] for r in rows}):
        rr = [r for r in rows if r["source"] == source]
        cc = collections.Counter(r["label_status"] for r in rr)
        sources.append({"source": source, "images": len(rr),
            "sequence_folders": len({r["sequence_folder"] for r in rr}),
            "bbox_frames": cc["bbox_present"], "empty_negative_frames": cc["empty_negative"],
            "missing_label_frames": cc["missing_unknown"], "invalid_label_frames": cc["invalid_unknown"]})
    label_counts = dict(collections.Counter(r["label_status"] for r in rows))
    archive_info = {"path": str(ARCHIVE), "exists": ARCHIVE.is_file()}
    if ARCHIVE.is_file():
        print("Checking archive inventory and SHA-256...", flush=True)
        archive_info.update(bytes=ARCHIVE.stat().st_size, sha256=digest(ARCHIVE))
        with zipfile.ZipFile(ARCHIVE) as z:
            members = [m for m in z.infolist() if not m.is_dir()]
            missing_or_different = []
            for m in members:
                target = (ROOT / m.filename).resolve()
                if not target.is_relative_to(ROOT.resolve()):
                    raise ValueError("Unsafe member path in archive")
                if not target.is_file() or target.stat().st_size != m.file_size:
                    missing_or_different.append(m.filename)
            archive_info.update(member_files=len(members),
                uncompressed_bytes=sum(m.file_size for m in members),
                image_files=sum(Path(m.filename).suffix.lower() in EXTENSIONS for m in members),
                missing_or_size_mismatched_count=len(missing_or_different),
                missing_or_size_mismatched_examples=missing_or_different[:30])
    counts = [r["frames"] for r in seq_rows]
    offsets = [r["signed_filename_offset_minutes"] for r in rows if r["signed_filename_offset_minutes"] is not None]
    result = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "All image files in the downloaded author video archive; no source filtering",
        "paper_version": "arXiv:2402.05349v3", "paper_url": PAPER, "author_repository": REPO,
        "download_url": DRIVE, "archive": archive_info,
        "images": len(rows), "sequence_folders": len(groups),
        "unique_source_video_ids": len(multi_split),
        "physical_fire_count": None,
        "physical_fire_count_note": "Not inferred from folders or dates; published paper reports 640.",
        "explicit_author_event_ids_by_source": len({(r['source'],r['author_event_id']) for r in rows if r['author_event_id']}),
        "sequence_folders_with_author_event_id": sum(bool(r['author_event_id']) for r in seq_rows),
        "frames_per_sequence": distribution(counts),
        "observed_positive_frame_intervals_seconds": distribution(all_gaps),
        "timestamped_images": sum(r["filename_time_seconds"] is not None for r in rows),
        "sequences_with_spacing": sum(r["median_spacing_seconds"] is not None for r in seq_rows),
        "signed_filename_offsets_minutes": distribution(offsets),
        "time_label_note": "Camera timestamps do not establish physical ignition time. Signed offsets, if present, are reported separately; do not infer minutes since ignition from the first frame or first bounding box.",
        "label_status_counts": label_counts, "valid_boxes": sum(r["box_count"] for r in rows),
        "valid_label_class_counts": dict(class_counts),
        "unreadable_image_headers": sum(r['image_status'] != 'header_readable' for r in rows),
        "sources": sources, "original_split_images": dict(collections.Counter(r['original_split'] for r in rows)),
        "cross_dataset_status_images": dict(collections.Counter(r['cross_dataset_status'] for r in rows)),
        "video_ids_repeated_across_original_splits": repeated,
        "orphan_label_files": orphan_labels, "issues_count": len(issues),
        "integrity_scope": "Archive member existence and size when archive is present; image headers and YOLO label syntax/geometry. Image pixels are not fully decoded and archive SHA-256 is a recorded fingerprint, not an author-supplied checksum.",
        "paper_reported_counts": {"video_sequences":1049, "physical_fires":640,
            "video_images":80727, "video_smoke_images":55088,
            "image_subset_images":4228, "image_subset_smoke_images":4041},
        "observed_minus_paper_video_images": len(rows)-80727,
        "observed_minus_paper_video_sequences": len(groups)-1049,
        "split_policy": "Existing author split recorded, not independently certified. No new split created; future evaluation must group all camera sequences from a physical fire and check overlap with FIgLib."
    }
    write_csv(OUT / "images.csv", rows, list(rows[0]))
    write_csv(OUT / "sequences.csv", seq_rows, list(seq_rows[0]))
    write_csv(OUT / "sources.csv", sources, list(sources[0]))
    write_csv(OUT / "issues.csv", issues, ["path", "issue"])
    write_json(OUT / "data_report.json", result)
    source_lines = ["| Source | Sequences | Images | Box labels | Empty labels | Missing labels | Invalid labels |",
                    "|---|---:|---:|---:|---:|---:|---:|"]
    for s in sources:
        source_lines.append("| " + " | ".join(str(s[k]).replace('|','/') for k in
            ("source","sequence_folders","images","bbox_frames","empty_negative_frames","missing_label_frames","invalid_label_frames")) + " |")
    gaps = result["observed_positive_frame_intervals_seconds"]
    problems = (result['unreadable_image_headers'] + label_counts.get('invalid_unknown',0)
                + archive_info.get('missing_or_size_mismatched_count',0))
    quality = "NEEDS ATTENTION: see issues.csv and data_report.json." if problems else "Inventory completed; see coverage limitations below."
    report = f'''# PyroNear-2025 data report

Generated from the local download on {result['created_utc']}.

**Audit status:** {quality}

## Published reference

The v3 paper reports 1,049 video sequences covering 640 wildfires. Table 1 lists
80,727 video frames, including 55,088 smoke frames. Its separate image subset
has 4,228 images, including 4,041 smoke images. ALERTWildfire acquisition used
one frame per minute; selected image-subset frames are not uniformly spaced.
The authors added smoke boxes to FIgLib as part of their data collection.
These are published counts, not measurements of this downloaded archive. [1]

## Our downloaded release

| Item | Observed value |
|---|---:|
| Sequence folders | {len(groups):,} |
| Distinct (source, author video ID) pairs | {len(multi_split):,} |
| Total image files | {len(rows):,} |
| Frames per sequence, minimum / median / maximum | {fmt(min(counts))} / {fmt(statistics.median(counts))} / {fmt(max(counts))} |
| Images with usable nonempty box labels | {label_counts.get('bbox_present',0):,} |
| Images with explicit empty labels | {label_counts.get('empty_negative',0):,} |
| Images with missing labels (unknown) | {label_counts.get('missing_unknown',0):,} |
| Images with invalid labels (unknown) | {label_counts.get('invalid_unknown',0):,} |
| Valid boxes | {result['valid_boxes']:,} |
| Images with readable headers | {len(rows)-result['unreadable_image_headers']:,} |

Folder count is not a verified count of physical fires. Multiple camera sequences
can show the same fire. Author event IDs occur in
{result['sequence_folders_with_author_event_id']:,} sequence folders; this audit does
not infer missing incident identities.

Observed image count minus the paper's video count: {len(rows)-80727:+,}.
Observed folder count minus the paper's sequence count: {len(groups)-1049:+,}.
Any difference must be reported as a release/scope discrepancy, not silently corrected.
The downloaded video archive does not by itself verify the published image-subset selection.

## Frame spacing and time labels

Timestamps could be parsed for {result['timestamped_images']:,}/{len(rows):,} images;
{result['sequences_with_spacing']:,}/{len(groups):,} sequence folders had at least
two distinct comparable timestamps. Across all positive within-sequence gaps,
the minimum / median / maximum is {fmt(gaps['min'])} / {fmt(gaps['median'])} /
{fmt(gaps['max'])} seconds. This is observed spacing of retained frames, which may
include gaps. Per-sequence values are in `sequences.csv`. Filename timestamps
without a timezone are used only for differences within the same sequence.

There is no universal minutes-since-ignition label established by this audit.
A camera timestamp is a capture time, not an ignition time. Do not subtract the
first image or the first annotated box and call the result ignition time.
Signed filename offsets were found in {len(offsets):,} images and are retained
separately in `images.csv`; their meaning must follow the originating dataset.

## Which images have boxes?

`images.csv` identifies every image, its label file, dimensions, label status,
class IDs and box count. `bbox_present` means a nonempty YOLO label with valid
normalized center-x, center-y, width and height coordinates. Empty label files
are explicit no-object annotations. Missing and malformed labels remain unknown.
Class IDs are preserved rather than silently remapped; observed box class counts:
`{json.dumps(dict(class_counts), sort_keys=True)}`. The author archive is intended
for smoke localization; verify class semantics before model evaluation. [2]

## Sources and future cross-dataset testing

{chr(10).join(source_lines)}

FIgLib/HPWREN content is flagged for exclusion from an independent cross-dataset
test. Unknown sources, synthetic/web images, and other candidates are distinguished
in `images.csv`. Candidate status is not a guarantee of independence: other camera
networks may still show the same incident. Preserve event groups across cameras
and dates, check overlap, then freeze a separate test sample. This report creates
no train/test split and runs no model inference.

Author video IDs appearing in more than one original split: {len(repeated):,}.
Details are in `data_report.json`. This check does not prove incident-level
separation when IDs differ between camera views.

## Reproducibility and limitations

Archive: `{ARCHIVE.name}`. SHA-256: `{archive_info.get('sha256','archive unavailable')}`.
The SHA-256 records this download; it is not compared against an author checksum.
{result['integrity_scope']}
Orphan label files: {len(orphan_labels):,}. Audit issue entries: {len(issues):,}.

Existing FIgLib manifests, reviewed event map, model predictions and result tables
are not modified by this reporting script.

## Sources

1. PyroNear paper, arXiv:2402.05349v3, Sections 2.2 and Table 1: {PAPER}
2. Author repository and linked dataset: {REPO}
3. Downloaded author video archive: {DRIVE}
'''
    (OUT / "PyroNear_data_report.md").write_text(report, encoding="utf-8")
    (OUT / "PyroNear_data_report.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>PyroNear data report</title><style>body{max-width:1100px;margin:40px auto;padding:0 20px;'
        'font:16px/1.55 system-ui;color:#172c39}pre{white-space:pre-wrap;overflow-wrap:anywhere;'
        'font:14px/1.6 ui-monospace,monospace}</style><body><h1>PyroNear-2025 data report</h1><pre>'
        + html.escape(report) + '</pre></body></html>', encoding="utf-8")
    if problems:
        raise SystemExit(f"Report written, but {problems} image/label/extraction errors need review. See {OUT}")
    write_json(OUT / "COMPLETE.json", {"status":"inventory_complete", "images":len(rows),
        "created_utc":result['created_utc'], "report_sha256":digest(OUT/'data_report.json'),
        "note":"Data inventory only; missing labels remain unknown and incident identities are not certified."})
    print(f"\nCOMPLETE: {OUT / 'PyroNear_data_report.html'}", flush=True)
    print(f"Please send back: {OUT / 'data_report.json'}", flush=True)

if __name__ == "__main__":
    main()
PYRO_AUDIT_PY

echo "Finished. Report: $WORKDIR/reports/pyronear_full_data/PyroNear_data_report.html"
