# Arm D: BEFORE + NOW

Arm D's completed 56-step LoRA run and its saved dev evaluation are the final Arm D product. The adapter is recorded at `/scratch/csusant/wildfire/week4_finish_results/adapter_D_provisional`; that historical path is retained because it identifies the actual artifact on the training host. The local final evaluation is in `results/dev_D_final/`.

## Results

The run evaluated `../manifests/figlib_dev400.jsonl` at k=3. It scored 386 frames (200 smoke, 186 negative) and skipped 14 with no eligible reference. Smoke recall was 52.5%, false-alarm rate 8.6%, positive mIoU 0.208, and localization hit rate 44.0%. See `results/dev_D_final/summary.json` and the per-frame results for details. Decisions are inferred from final boxes, so independent decision/box agreement is unavailable.

## Provenance and comparison

The final designation does not change what was trained: the dataset was built from the earlier hard-negative export, before the final reviews, updated propagation, and single-image re-mining. Existing reference pairs were filtered to gaps of 1, 3, 5, and 10 minutes, rather than newly sampled. The validation set contains 13 rows and no smoke-changed examples after dev exclusion. The repository dev manifest hash differs from the task sheet's hash. See `provisional_dataset/provisional_report.json` for counts and limitations; the historical dataset and builder names are retained to keep the recorded configuration reproducible.

For comparison with other arms, use the same agreed manifest, target frames, scoring rules and missing-reference policy. B, D and E were intended to share samples and answers, but this run predates the finalized shared export. The saved E zero-shot evaluation used a different dev image set, so its aggregate results cannot be directly compared with D's.

See `REPRODUCE.md` for the actual environment and commands. The recorded configuration is `train_D_lora.yaml`; the adapter and absolute image paths reside on the original host.
