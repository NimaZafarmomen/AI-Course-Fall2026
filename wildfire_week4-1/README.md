# Week 4: hard-negative mining, datasets and reply parser

Status as of 2026-11-04. Train and validation only; the test split is never read.

## What is done

1. **Pair scoring** (`scripts/score_pair_change.py`)
   - 10,803 eligible NOW frames; 189 had no usable reference, leaving 10,614 pairs (9,432 train, 1,182 val).
   - Each NOW frame gets a seeded random reference gap of 1-10 minutes.
   - Each pair gets a `changed_fraction` (Week 3 `change_mask`) and a camera-shift estimate (`shift_px`).
   - Output: `hardneg/pair_scores.jsonl`.
2. **Category building and datasets** (`scripts/build_hardneg_datasets.py`)
   - Four change x smoke categories: `smoke_changed`, `smoke_unchanged`, `clean_changed` (hard negatives), `clean_unchanged`.
   - Thresholds come from train pre-plume pairs only: changed means `changed_fraction` >= 0.0675 (90th percentile of 6,386 pairs), unchanged means 0.0.
   - Output in `hardneg/`: `pairs_{train,val}.jsonl`, `protocol.json`, and `lf/` with two-image and single-frame LLaMA-Factory datasets (`two_image_*.json`, `single_frame_*.json`, `dataset_info.json`). Both formats are built from the same pairs.
3. **Reply parser** (`scripts/reply_parser.py`, tests in `tests/`)
   - 50 test cases, 50 passed, 0 failed (`tests/reply_parser_results.json`).
   - Statuses covered: ok, no_final_json, truncated_answer, invalid_structure, invalid_number, invalid_geometry.
   - Every generated training reply parses back as ok with the exact boxes.

## Counts

| Category | Available train | Selected train | Available val | Selected val |
|---|---|---|---|---|
| smoke_changed | 365 | 365 | 19 | 19 |
| smoke_unchanged | 1,322 | 365 | 249 | 19 |
| clean_changed (hard negatives) | 639 | 365 | 124 | 19 |
| clean_unchanged | 3,545 | 365 | 414 | 19 |
| middle band (no category) | 3,561 | - | 376 | - |

Final datasets: 1,460 train samples and 76 val samples, per format. Train and val are separate files.
Checks in `protocol.json`: no shared events and no shared images or references between train and val; no pairs were excluded for camera motion.

## Run order

```
python scripts/score_pair_change.py --out hardneg/pair_scores.jsonl   # needs numpy, Pillow, OpenCV
python scripts/build_hardneg_datasets.py
python tests/test_reply_parser.py
```

## Caveats

- **Absolute image paths.** `pairs_*.jsonl` and `lf/*.json` point to `/scratch/mengelh/Wildfire VLM/data/figlib/...`. They will not load on another machine until the build is re-run against a local data root.
- **Small validation set.** Only 19 samples per category (76 total), so val metrics will be noisy, especially for `smoke_changed`.
- **Balanced down to the smallest category.** Each category is capped at the smallest one, so most `smoke_unchanged` and `clean_unchanged` pairs, and 274 available train `clean_changed` pairs, are not used.
- **Threshold is a choice.** The 90th percentile for "changed" has not been tested for sensitivity.
- **`hardneg/pair_scores.jsonl` (7.7 MB) is the scoring output and is included in the repo.** `build_hardneg_datasets.py` reads it, so thresholds and categories can be rebuilt without re-scoring. It also contains absolute `/scratch/...` image paths (see above).
- **Not yet done:** no model has been trained or evaluated on these datasets.
