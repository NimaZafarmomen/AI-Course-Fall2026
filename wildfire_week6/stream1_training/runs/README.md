# Runs
Each run folder needs: `adapter/` (LFS safetensors), `config.json`, `logs/` (train log, trainer_state), `predictions_dev/` (per-image, with image IDs).
Same step count for all arms (see ../steps_calc). Train on the release manifest.
Order: B_seed42, D_seed42, B_seed2, D_seed2, then A_seed42, E_seed42.
