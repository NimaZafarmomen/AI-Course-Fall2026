# Week 5 — arm D

Status: Python preparation tooling added; no D training run or adapter exists yet.
Requires Python 3.11 or later; preparation and tests use only the standard library.

## Current dependencies

- This checkout's `../wildfire_week4-1/manifests/figlib_dev400.jsonl` has SHA256
  `48475afa8c972695d19e8b2962519e1770a591350742930ef22e75697c7b9f44`.
  The assignment requires the current manifest beginning `bb7a909b`. Obtain that
  manifest and its full SHA256 from the shared pipeline owner before preparing D.
- Existing Week 4 exports are historical inputs: reference gaps include values
  outside {1,3,5,10}, assistant answers differ by arm, and answers are not three
  separate lines. Do not reuse them as the final Week 5 export.
- Await seed cleanup/propagation, the manual-review release decision, re-mined
  single-image hard negatives, the resolution check, and the locked B pilot config.
- Local inspection found an RTX 4060 with 8 GB memory and no Python command on
  PATH. Run full training in the prepared LLaMA-Factory GPU environment (previous
  project runs used Palmetto); no remote job has been submitted.

## Prepare from the shared pipeline

The shared exporter owns random seeded k selection from {1,3,5,10}. This tool
validates its final B/D outputs without selecting samples, changing labels, or
creating another dataset pipeline. It checks balanced categories, matching NOW
images and answers, reference timestamps, train/dev event separation, and actual
image-file availability. It records input hashes and preserves the B settings.
The exporter must ensure membership in the canonical train-group mapping; the
metadata checks here cannot independently certify those assignments or that k
was sampled randomly. Record that provenance in the lock notes.

Each B/D record uses the existing ShareGPT shape (`messages`, `images`, `meta`).
D images must be ordered BEFORE, NOW. Metadata required on D:
`image_id`, `event_id`, `split`, `ref_image_id`, `ref_event_id`, `ref_split`,
`now_timestamp_utc`, `ref_timestamp_utc`, `category`, `k`, `model_input_wh`,
`image_max_pixels`. B needs matching sample/event/category/size metadata and
`split: train`. Assistant targets must be identical across arms and use three
lines beginning `Step 1:`, `Step 2:`, `Step 3:` with final smoke-box JSON.

Create a real `shared_lock.json` from the completed team decisions containing:

```json
{
  "b_pilot_locked": true,
  "final_export_approved": true,
  "hard_negatives_remined": true,
  "seed_cleanup_complete": true,
  "release_review_note": "Path/hash of actual review verdict and release policy",
  "resolution_check_note": "Path/hash of actual resolution decision",
  "k_sampling_note": "Exporter version, seed, and reference-selection policy",
  "dev_sha256": "FULL_AGREED_SHA256",
  "train_config": {}
}
```

Replace `train_config` with the actual locked B LLaMA-Factory JSON configuration,
including model revision, LoRA settings, steps, seed, resolution, cutoff length,
batch size, accumulation, optimizer, scheduler, and vision-freezing settings.
These values are deliberately not guessed from the Week 3 synthetic smoke test.
Confirm cutoff length accommodates both images and the complete target at the
chosen resolution; inspect tokenized examples for truncation before full training.

From this folder on the training host, with paths appropriate to that host:

```bash
python -m unittest discover -s . -p 'test_*.py' -v
python prepare_d.py shared_lock.json /path/to/b_train.json /path/to/d_train.json /path/to/current_dev.jsonl runs/d_run01
python -m llamafactory.cli train runs/d_run01/train_d.json
```

Preparation requires a fresh run directory and writes `d_train.json`,
`dataset_info.json`, `train_d.json`, and `provenance.json`. The provenance status
is prepared, not trained. Run preparation on the training host: generated paths
are absolute. The full dev manifest is only checked for identity and leakage;
it is not used for training. Checkpoint selection/evaluation remains a separate
dev task at k=3.

## Training handoff

Save the final adapter and config, trainer state/results, environment versions,
training log, wall time, peak GPU memory, adapter byte size, and selected
checkpoint with its dev-only selection rationale. Verify finite losses, intended
optimizer step count, saved adapter weights, and frozen vision parameters in the
actual run. Training completion and these runtime checks remain outstanding.
