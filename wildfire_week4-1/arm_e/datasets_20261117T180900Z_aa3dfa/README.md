# Exported datasets (metadata only, 2026-11-17)
SAM2 hindsight labels dropped (release gate failed). Images are NOT in git (1.8 GB); they live in
`/scratch/mengelh/Wildfire VLM/week4_finish_results/final_nosam2/dataset_20261117T180900Z_aa3dfa/images`.
JSON image paths are relative to that folder.

| Arm | Files | Train / Val |
|---|---|---|
| A | week4_*_A.json | 2,411 / 366 |
| B | week4_*_single.json | 3,068 / 383 |
| D | week4_*_two_image.json | 3,068 / 383 |
| E | week4_*_single_hint.json | 3,068 / 383 |

`train_E_resolved.yaml` = Arm D settings with the dataset path filled in. E has NOT been trained yet.
See `../README.md` for status.
