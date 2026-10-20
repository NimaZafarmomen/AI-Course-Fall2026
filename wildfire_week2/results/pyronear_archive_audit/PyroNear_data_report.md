# PyroNear-2025 data report

Generated from the local download on 2026-10-13T17:52:27.074635+00:00.

**Audit status:** NEEDS ATTENTION: see issues.csv and data_report.json.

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
| Sequence folders | 1,055 |
| Distinct (source, author video ID) pairs | 1,055 |
| Total image files | 80,828 |
| Frames per sequence, minimum / median / maximum | 1 / 20 / 4,971 |
| Images with usable nonempty box labels | 55,068 |
| Images with explicit empty labels | 9,682 |
| Images with missing labels (unknown) | 16,033 |
| Images with invalid labels (unknown) | 45 |
| Valid boxes | 60,842 |
| Images with readable headers | 80,828 |

Folder count is not a verified count of physical fires. Multiple camera sequences
can show the same fire. Author event IDs occur in
0 sequence folders; this audit does
not infer missing incident identities.

Observed image count minus the paper's video count: +101.
Observed folder count minus the paper's sequence count: +6.
Any difference must be reported as a release/scope discrepancy, not silently corrected.
The downloaded video archive does not by itself verify the published image-subset selection.

## Frame spacing and time labels

Timestamps could be parsed for 79,801/80,828 images;
1,010/1,055 sequence folders had at least
two distinct comparable timestamps. Across all positive within-sequence gaps,
the minimum / median / maximum is 1 / 30 /
52,773,158 seconds. This is observed spacing of retained frames, which may
include gaps. Per-sequence values are in `sequences.csv`. Filename timestamps
without a timezone are used only for differences within the same sequence.

There is no universal minutes-since-ignition label established by this audit.
A camera timestamp is a capture time, not an ignition time. Do not subtract the
first image or the first annotated box and call the result ignition time.
Signed filename offsets were found in 0 images and are retained
separately in `images.csv`; their meaning must follow the originating dataset.

## Which images have boxes?

`images.csv` identifies every image, its label file, dimensions, label status,
class IDs and box count. `bbox_present` means a nonempty YOLO label with valid
normalized center-x, center-y, width and height coordinates. Empty label files
are explicit no-object annotations. Missing and malformed labels remain unknown.
Class IDs are preserved rather than silently remapped; observed box class counts:
`{"0": 28733, "1": 32109}`. The author archive is intended
for smoke localization; verify class semantics before model evaluation. [2]

## Sources and future cross-dataset testing

| Source | Sequences | Images | Box labels | Empty labels | Missing labels | Invalid labels |
|---|---:|---:|---:|---:|---:|---:|
| unknown | 1055 | 80828 | 55068 | 9682 | 16033 | 45 |

FIgLib/HPWREN content is flagged for exclusion from an independent cross-dataset
test. Unknown sources, synthetic/web images, and other candidates are distinguished
in `images.csv`. Candidate status is not a guarantee of independence: other camera
networks may still show the same incident. Preserve event groups across cameras
and dates, check overlap, then freeze a separate test sample. This report creates
no train/test split and runs no model inference.

Author video IDs appearing in more than one original split: 0.
Details are in `data_report.json`. This check does not prove incident-level
separation when IDs differ between camera views.

## Reproducibility and limitations

Archive: `pyronear2025.zip`. SHA-256: `7991d471d359edae9834d3df6aa5c1c53bef81815815534bf30454a1d0999ba7`.
The SHA-256 records this download; it is not compared against an author checksum.
Archive member existence and size when archive is present; image headers and YOLO label syntax/geometry. Image pixels are not fully decoded and archive SHA-256 is a recorded fingerprint, not an author-supplied checksum.
Orphan label files: 27. Audit issue entries: 838.

Existing FIgLib manifests, reviewed event map, model predictions and result tables
are not modified by this reporting script.

## Sources

1. PyroNear paper, arXiv:2402.05349v3, Sections 2.2 and Table 1: https://arxiv.org/html/2402.05349v3
2. Author repository and linked dataset: https://github.com/joseg20/wildfires2025
3. Downloaded author video archive: https://drive.google.com/file/d/1ME7H-HTyy9buRxOoNZrPtkw9yXbxVR5r/view
