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
| Four datasets A/B/D/E + counts | DONE (2026-11-17, SAM2 labels dropped, gate failed). Folder `week4_finish_results/final_nosam2/dataset_20261117T180900Z_aa3dfa`. B/D (single/two_image): 3,068 train / 383 val. E (single + hint): 3,068 / 383, same samples and answers. A: 2,411 train / 366 val (657 train + 17 val hard negatives excluded). Train categories: change_without_smoke 814, new_smoke 322, no_change_no_smoke 966, persistent_smoke 966. Val: 60 / 19 / 123 / 181. Exported hard negatives: 657 train, 17 val (68 val mined, 51 not exported). 383 of 400 frozen dev targets exported (rest in `validation.json`). `finalize` reports manual quality passed = False (expected). |
| E adapter + dev eval | DONE (2026-11-17). Trained LoRA with Arm D settings (2 epochs, 384 steps, final eval loss 0.1956); adapter at `/scratch/mengelh/Wildfire VLM/week4_finish_results/adapter_E` (not in git). Dev eval with change hint (`results/dev_E_trained/`, 400 targets): acc 0.745, recall 0.545, false alarms 11/200, positive mIoU 0.187, hit rate 0.48, 0 invalid replies. Compare zero-shot E: acc 0.678 / recall 0.68 / FA 65 / mIoU 0.072 / hit 0.455; no-hint control: 0.72 / 0.53 / FA 18 / 0.136 / 0.475. Needed `peft` 0.18.1 installed in `envs/vlm` and torch/bin restored. Not compared to trained A/B/D here. |

## DECISION (2026-11-17): SAM2 hindsight labels are dropped from all arms
The 80%/10% release gate failed, and the team (Clement) confirmed that no SAM2 hindsight labels go into training.
- Evidence: `../outputs/sam2_reviews_nima.json` (schema `wf4_hindsight_review_v1`, reviewer Clement, 100 frames): 48 correct / 26 wrong / 15 too small / 11 too large = 48% correct, 26% wrong. `../outputs/sam2-reviews-clement-set.jsonl` (100 frames, no schema/fingerprint, assumed to be the review of Archer's rerun): 77 correct / 19 too large / 4 too small / 0 wrong = 77% correct, just under 80%. Neither passes.
- Why not just rely on the zip's default: `finalize` still admits individually reviewed "correct" SAM2 labels when the gate fails (`not accepted and v!='correct'`). That is not "dropped", so the working copy `week4_finish_results/final_nosam2/` patches that line to skip every SAM2 label. The zip's frozen-code hash in `config.json` was updated for this working copy only; the original extracted zip is untouched.
- Training data for B/D/E = human boxes (`human_original`, `human_seed`) + pre-plume negatives + the single-image-mined hard negatives (725). Reviews are used only to document the gate.
- Training settings = Arm D's (`../arm_d/train_D_lora.yaml`), which Arm A also follows.
- Arm A already excludes SAM2 labels, apart from 1 kept in its export (`sam2_hindsight_reviewed_correct`); see the Arm A audit if that matters for comparison.

## Image blocker RESOLVED (2026-11-17)
The local `data/figlib/seq` lacks post-onset frames, and the other copies were permission denied. The 210 needed sequences were re-downloaded from the public HPWREN tarballs (`scripts/download_figlib.sh` source) into `data/figlib_full/seq` (all `+` frames present). `final_nosam2/config.json` `image_root` and `add_arm_e.py` `SEQ` now point there (original config saved as `config.json.bak_imageroot`). `mine_single_image.py` and `eval_dev.py` still use the old path (pre-plume only; fine for their targets). Pipeline run: finalize -> add_arm_e.py -> export_arm_a.py, all successful.

## Torch blocker RESOLVED (2026-11-17)
`torch/bin/*` was empty in envs `lf` and `vlm` (cause unknown); restored from the torch 2.13.0+cu126 wheel.

## Status of inputs (2026-11-17)
- Clement's merged reviews: no longer needed for training (SAM2 dropped); used only to document the failed gate.
- Nima's settings: Arm D's config was used. Archer's SAM2 rerun: also failed the gate and is not used.
- Remaining for the team: train/eval Arms A, B, D on the new datasets and compare with E (not done here). Dataset images and `adapter_E` are NOT in git; they live under `/scratch/mengelh/Wildfire VLM/week4_finish_results/` (needs read access for teammates).

## How it was run (reproduce)
Env: `/scratch/mengelh/Wildfire VLM/envs/vlm` (needs `peft` 0.18.1 for eval) and `envs/lf` for training; set `TORCH_DISABLE_NATIVE_JIT=1`.
1. Working copy `week4_finish_results/final_nosam2/` of the Nima zip: single-image-mining hard negatives, SAM2 skipped, `image_root` = `/scratch/mengelh/Wildfire VLM/data/figlib_full/seq`.
2. `python code/wildfire_finish_week4.py finalize --project . --results . --review manual_review/reviews_merged.json` -> `dataset_20261117T180900Z_aa3dfa/`.
3. `python add_arm_e.py --dataset <dataset>` (E = single + hint); `python export_arm_a.py --dataset <dataset>` (A).
4. `llamafactory-cli train datasets_20261117T180900Z_aa3dfa/train_E_resolved.yaml` (dataset paths are local to this machine).
5. `python eval_dev.py --root <week4_finish_a100_..._d9b3b9 extracted zip> --out results/dev_E_trained --hint change --adapter <adapter_E>`.

## Files
`mine_single_image.py`, `eval_dev.py`, `change_hint.py`, `add_arm_e.py`, `export_arm_a.py`, `train_E_lora.yaml`, `results/` (zero-shot, control, `dev_E_trained/`), `datasets_20261117T180900Z_aa3dfa/` (dataset JSONs, reports, resolved config; no images).
Note: the merged-review `finalize` ran with SAM2 labels skipped, so "manual quality passed = False" is expected. Do not fabricate reviews.
