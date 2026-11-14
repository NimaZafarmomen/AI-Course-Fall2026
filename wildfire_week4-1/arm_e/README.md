# Max: training datasets and Arm E (NOW + change-region hint)

Status file for Max's Week 4 part. Update the tables as items arrive.

## Arms (from the team task sheet)
A = NOW only, human boxes + ordinary negatives (no hindsight labels, no mined hard negatives) - Archer
B = NOW only, full data - Nima | D = BEFORE + NOW, full data - Clement | E = NOW + change-region hint - Max
B, D, E share identical samples, answers and hard negatives. Release rule (Clement reports): >= 80% correct and <= 10% wrong over the 100 reviewed frames.

## Deliverable status
| Deliverable | Status |
|---|---|
| Hint code | DONE: `change_hint.py` (+ `tests/test_change_hint.py`). 256x192 histogram-matched grayscale diff, threshold 0.08, <= 5 largest 8-connected regions, boxes in NOW coordinates. Same function for training export and eval. |
| E zero-shot on dev | DONE: `results/`. E zero-shot acc 0.678, recall 0.68, FA 65/200, mIoU 0.072, hit 0.455. No-hint control acc 0.72, recall 0.53, FA 18/200, mIoU 0.136, hit 0.475. 3 of 400 targets had no reference and got the plain prompt. |
| Single-image re-mining | DONE: `mine_single_image.py` -> `week4_finish_results/mining_single/` (3B, NOW only, native prompt). 6,424 pairs (5,730 train / 694 val), 0 invalid replies. Hard negatives (parsed box on a pre-plume NOW): **657 train, 68 val = 725** (46 events, 78 sequences; gaps k=1:212, 3:222, 5:163, 10:128). Nima's earlier two-image pass found only 57 train / 1 val; 50 of those also appear here. Category counts per dataset follow after the export. |
| Review frames 1-33 | Max done; JSON sent to Clement |
| Four datasets A/B/D/E + counts | BLOCKED on merged 100 reviews + gate verdict (Clement). Tooling ready: finalize -> `add_arm_e.py` -> `export_arm_a.py`. |
| E adapter/config | BLOCKED on datasets + Nima's locked settings. Draft: `train_E_lora.yaml`. |

## Waiting for
- Clement: merged 100-review JSON (`wf4_hindsight_review_v1`, same fingerprint) and whether the 80/10 gate passed.
- Archer: date of SAM2 rerun / updated labels (a change after export means re-export).
- Nima: locked training settings (and any README/pipeline changes).

## How to finish once inputs arrive
Env: `/scratch/mengelh/Wildfire VLM/envs/vlm`; set `TORCH_DISABLE_NATIVE_JIT=1` (no C compiler for Triton).
1. Replace `labels/hard_negatives.jsonl` in a working copy of the Nima zip root with the single-image mining hard negatives; set `image_root` in its config.json to `/scratch/mengelh/Wildfire VLM/data/figlib/seq`.
2. `wildfire_finish_week4.py finalize --review <merged.json>` -> `dataset_<ts>/` (two_image, single, counts, hard negatives).
3. `python add_arm_e.py --dataset dataset_<ts>` (E = single + hint, identical samples/answers).
4. `python export_arm_a.py --dataset dataset_<ts>` (A = human boxes + non-hard negatives subset).
5. Set DATASET_DIR in `train_E_lora.yaml` (apply Nima's settings), train with LLaMA-Factory, then `eval_dev.py --hint change --adapter <dir>`.

## Files
`mine_single_image.py`, `eval_dev.py`, `change_hint.py`, `add_arm_e.py`, `export_arm_a.py`, `train_E_lora.yaml`, `results/`.
Note: the zip's `finalize` was not run yet; no dry run with real reviews exists. Do not fabricate reviews.
