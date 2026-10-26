# Week 3 status and handoff (2026-10-22)

Everything for Week 3 is under `wildfire_week3/`. Paths below are relative to it. Frozen inputs live in `../wildfire_week2/`.

## Part 1: items to close before Week 3

| Item | Status | Where |
| --- | --- | --- |
| Raw predictions, run configs, frozen 500 manifest | Done. Manifest sha256 `f6195b95…` equals `subset_sha256` in `figlib500.protocol.json`; 500 rows (250 smoke / 250 none), 43 sequences, all test. 1,500 responses per model. | `../wildfire_week2/manifests/figlib500.jsonl`, `../wildfire_week2/runs/baseline_native/{3b,7b}/` |
| Full FIgLib (315 sequences) | Done. Author metadata (sha256-verified: 315 sequences, 5,046 boxes) was fetched with the Week 2 code. All 315 release sequences are on disk with identical frame sets (24,758 frames). The local folder holds 524 sequences; the 209 not in the release (2 hyphen-named pre-2022 sequences and 207 from 2022 on) are excluded and unassigned. | `/scratch/mengelh/Wildfire VLM/data/figlib/seq`, `/scratch/mengelh/Wildfire VLM/data/figlib_release_meta/metadata.json` |
| Event groups for new sequences | Done for the 170 new release sequences: 30 joined an existing group by date; 4 within one day of a test group went to test. Date-based grouping is a proposal, not a human review. | `outputs/new_sequence_assignments.csv`, `outputs/all_sequence_splits.csv`, `scripts/assign_splits.py` |
| Leakage check | Done: no group spans two splits, no original test group moved. 186 train / 30 val / 99 test sequences (82 / 14 / 41 groups). | `outputs/split_summary.json` |
| LLaMA-Factory 10-step LoRA | Done (job 17920093, Qwen2.5-VL-3B, train loss 1.85, adapter saved). First attempt failed on a torchaudio/CUDA mismatch; fixed in `envs/lf`. | `llamafactory/` |
| Greedy on the frozen 500 | Done (jobs 17927312, 17927313): temperature 0, 3B and 7B, both box prompts, 1,500 responses each, unchanged Week 2 code and resolution policy. Images verified byte-identical to the frozen sha256; only `image_path` was remapped. | `runs/greedy/{3b,7b}/`, `outputs/eval_greedy/`, `outputs/figlib500.local_paths.jsonl`, `run_greedy_baseline.{py,sh}` |
| SmokeBench 0.140 vs 0.000 | Done. 0.140 (7B) and 0.067 (3B) reproduced exactly. Reading coordinates as normalized 0-1 or 0-1000 gives 0.000 for both models. Using resized-image coordinates unmapped changes almost nothing (0.139), because our resolution policy barely resizes (scale 0.995-1.006). | `outputs/smokebench_gap.json`, `scripts/smokebench_gap.py` |
| Non-wildfire tags | Done: 35 of the 500 images (`_house_` and VEGMGMT folders). Main numbers are reported with and without them. | `outputs/manifest_nonwildfire_tags.csv`, `outputs/eval_*/with_without_nonwild.csv` |
| Private GitHub repo | Done: this repo (AI-Course-Fall2026). | |

### Greedy baseline (all 500 / without the 35 non-wildfire images)

| Model | Prompt | mIoU (positives) | FP rate on negatives | Presence accuracy |
| --- | --- | --- | --- | --- |
| 3B | smokebench | 0.078 / 0.082 | 0.008 / 0.009 | 0.618 / 0.615 |
| 3B | native | 0.141 / 0.148 | 0.064 / 0.060 | 0.784 / 0.789 |
| 7B | smokebench | 0.146 / 0.154 | 0.012 / 0.013 | 0.802 / 0.804 |
| 7B | native | 0.140 / 0.148 | 0.008 / 0.009 | 0.796 / 0.798 |

Temperature 0.5 (Week 2) is kept only as the "SmokeBench replication" row: 3B 0.067, 7B 0.140 on the SmokeBench prompt (`outputs/eval_temp05/`).

## Part 2: temporal pipeline and zero-shot test

Time anchor: t = 0 is the first visible plume (filename offset); always "minutes since visible plume", never "since ignition".

| Piece | Where |
| --- | --- |
| Temporal data loader: NOW, BEFORE at k = 1, 3, 5, 10, ground-truth boxes, minutes since visible plume. "Exact" = gap of 60k s +-10 s; otherwise the nearest earlier frame within one minute of the target is substituted; otherwise the image is skipped. Every substitution and skip is logged. | `temporal/loader.py`, `build_pairs.py`, `tests/test_temporal_loader.py` |
| Pair tables, substitution/skip log and counts | `outputs/temporal/pairs_k{1,3,5,10}.jsonl`, `temporal_log.csv`, `temporal_summary.json` |
| Three input modes: (a) two images, (b) side-by-side with BEFORE/NOW banners, (c) change-highlight overlay (per-channel histogram matching of BEFORE to NOW, blurred difference, threshold, semi-transparent outlines) | `temporal/inputs.py`, `prompts/temporal_prompts.json`, `tests/test_inputs.py`, `preview_inputs.py` |
| Greedy runner (boxes mapped back to NOW original pixels) and Slurm script | `infer_temporal.py`, `run_temporal.sh MODEL MODE K` |
| Full grid: 2 models x 3 modes x 4 k (24 runs, both box prompts each) | `runs/temporal/<model>_<mode>_k<k>/` |
| Scoring against the matched-subset greedy baseline | `scripts/score_temporal.py` -> `outputs/eval_temporal/temporal_results.csv` (all bins, with/without non-wildfire), `temporal_summary.md` |

Loader counts on the frozen 500:

| k (min) | exact | substituted | skipped |
| --- | ---: | ---: | ---: |
| 1 | 479 | 14 | 7 |
| 3 | 466 | 13 | 21 |
| 5 | 453 | 13 | 34 |
| 10 | 429 | 2 | 69 |

All skips are pre-plume negatives at the start of a sequence (earliest frames are about t = -40 min); no positive is skipped. Scoring therefore compares each run with the baseline restricted to the same images.

### Result: zero-shot temporal context does not help

Overall mIoU on the 250 positives, best temporal variant per model versus the matched greedy baseline (k and mode in brackets). Full numbers, all size bins and the without-non-wildfire view are in `outputs/eval_temporal/`.

| Model | Prompt | Baseline | Best temporal | Worst temporal |
| --- | --- | --- | --- | --- |
| 3B | native | 0.141 | 0.125 (overlay, k=1) | 0.007 (side-by-side, k=1) |
| 3B | smokebench | 0.078 | 0.016 (overlay, k=1) | 0.000 |
| 7B | native | 0.139 | 0.093 (overlay, k=1) | 0.019 (two-image, k=1) |
| 7B | smokebench | 0.145 | 0.095 (overlay, k=1) | 0.003 (two-image, k=1) |

- Every one of the 24 runs scores below the single-image baseline on mIoU for both prompts. Overlay is the least bad; two-image and side-by-side are far worse.
- 3B false alarms: overlay with the native prompt raises false positives on negatives from about 0.06 to 0.21-0.29. Two-image lowers them (0.02-0.04) but loses most of its mIoU.
- 7B: overlay barely changes false positives; side-by-side raises them (up to 0.12 on the SmokeBench prompt).
- Diagnostic (k=5, native prompt): in side-by-side, about half of the boxes (111 of 230 for 7B) fall on the BEFORE panel, so the model boxes the wrong half. In two-image and overlay the model returns boxes on far fewer images (75 and 100 of 466 for 7B). The coordinate mapping was checked and is not the cause.
- Within a mode, k = 1, 3, 5, 10 differ little, so frame spacing is not the main factor in the zero-shot setting.

### Caveats

- The overlay lights up moving clouds, and there is no camera-motion registration. Threshold 25 and the other overlay settings are untuned defaults.
- At 3072x2048 the side-by-side canvas exceeds `max_pixels`, so the processor downsizes it slightly (mapping back uses the actual resized size). Two-image and side-by-side use about 16k visual tokens on those frames.
- Temporal prompts are our own wording (`prompts/temporal_prompts.json`); the box instruction is the unchanged Week 2 prompt. Different wording could change the outcome, so this tests these prompts and not temporal context in general.
- Single run per cell at temperature 0; differences of a few mIoU points are within what prompt wording can change.

## Part 3: change-first prompt, controls, Step A / Step B

The Part 2 results above use the Week 2 box prompts. This part is the change-first experiment (describe what changed, smoke vs confuser, end with `bbox_2d` JSON or `[]`).

Done:
- Change-first prompt in `prompts/temporal_prompts.json`, parser `parse_change_first` in `temporal/parse.py`, 512-token limit, invalid replies and token-limit hits tracked. Run with `infer_temporal.py --style change_first`.
- Controls: `single_frame` (same change-first prompt, NOW only) and `same_twice` (NOW given as both BEFORE and NOW in the two-image format).
- Step A (k = 3, both models, all five conditions: two_image, side_by_side, overlay, same_twice, single_frame): run and scored. Results: `outputs/eval_change_first_stepA/` (`change_first_summary.md`, `results_change_first.csv`, `deltas_change_first.csv`).
- Scoring (`scripts/score_change_first.py`): recall, localization hit rate (IoU >= 0.1 or box centre in a ground-truth box), mIoU, false alarms on negatives, invalid rate, breakdowns by SmokeBench size bin and by minutes since visible plume (0-5, 5-10, 10-20, 20+), 95% CIs by event-group bootstrap, paired deltas against the controls.
- Step B runs finished (prediction counts match the loader counts for each k): 7B `two_image` and 3B `side_by_side` at k = 1, 3, 5, 10, in `runs/change_first/`.
- Score the Step B runs. They are in `runs/change_first/` but no scored output exists yet (only `eval_change_first_stepA/`). Run `envs/vlm/bin/python -I scripts/score_change_first.py runs/change_first outputs/eval_change_first_stepB` (check the usage line at the top of the script; the Step A output dir was made from the same runs folder).

Step A, overall (all images; see the summary file for CIs and breakdowns):
- 7B: `single_frame` has the best mIoU (10.1) with 0 false alarms. `two_image` has the best recall (75.6) and hit rate (43.2) but 44.5% false alarms. `same_twice` is close to `two_image` on hit rate and mIoU, so the gain may come from the two-image format and not from real change.
- 3B: returns no boxes at all in `overlay`, `same_twice` and `two_image` (0.0 on every metric). `side_by_side` has 28% recall but 38.9% false alarms.

To do:
- Decide and document which format counts as "best" per model for the k sweep. Step B was run for 7B `two_image` and 3B `side_by_side`.
- Check why 3B returns no boxes in three conditions (look at the raw replies in `runs/change_first/3b_*`).
- Write up Step A and Step B, including the single-frame and same-frame-twice comparisons.

## How to run things

- Use `/scratch/mengelh/Wildfire VLM/envs/vlm/bin/python`. Run GPU work through `sbatch` (the interactive node has no C compiler for Triton, and compute-node `/tmp` is not shared, so write outputs under scratch).
- Rebuild pair tables: `python3 -I build_pairs.py SEQ_ROOT ../wildfire_week2/manifests/figlib500.jsonl outputs/temporal --nonwild-tags outputs/manifest_nonwildfire_tags.csv`
- One temporal run: `sbatch run_temporal.sh 7b overlay 5`
- Greedy baseline: `sbatch run_greedy_baseline.sh 3b`
- Score: `python3 -I scripts/score_temporal.py runs/temporal outputs/eval_greedy/per_image_metrics.csv outputs/eval_temporal`
- Tests: `envs/vlm/bin/python -I tests/test_inputs.py` and `tests/test_temporal_loader.py`
- Images, model weights and `envs/` stay outside GitHub. Teammates need access to `/scratch/mengelh/Wildfire VLM/` or their own copy of the FIgLib folder and the two Qwen snapshots.

## Open

- Date-based event groups for the 170 new sequences have not been human-reviewed.
- See "To do" in Part 3 for the change-first work.
- Next experiments: tune the overlay and prompt wording, test a lower-resolution setting, and compare against fine-tuning (Week 5).
