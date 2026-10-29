# Artifact map

All paths below are relative to the uploaded `Week3/` folder.

The completed run is `week3_temporal_exclude17_a100_20261028T130934Z_7194fb`. Its exported contents are expanded under `results/week3_a100/`. Every one of the 188 files listed in that directory's original `SHA256SUMS.txt` is preserved byte-for-byte.

| Item | Repository location |
|---|---|
| Week 3 report | `reports/Wildfire_Week3_Report.docx` |
| Exact original 500-image manifest | `results/week3_a100/evidence/figlib500.jsonl` |
| Original full split manifest | `results/week3_a100/evidence/figlib500.all_splits.jsonl` |
| Original reviewed event map | `results/week3_a100/evidence/original_reviewed_event_map.csv` |
| Original prompts | `results/week3_a100/evidence/prompts.json` |
| Week 2 raw outputs, configs and completion markers | `results/week3_a100/evidence/week2_runs/{3b,7b}/` |
| Greedy baseline raw outputs, configs and completion markers | `results/week3_a100/evidence/greedy_runs/{3b,7b}/` |
| All temporal raw outputs, configs and completion markers | `results/week3_a100/runs/{3b,7b}/CONDITION/kK/` |
| LoRA status, configuration and trainer evidence | `results/week3_a100/evidence/lora/` |
| Included 298-sequence event map | `results/week3_a100/metadata/event_map_included298_resolved.csv` |
| All 315 sequences with unresolved rows preserved | `results/week3_a100/metadata/event_map_full315.csv` |
| Excluded sequences and scope | `results/week3_a100/metadata/excluded_sequences.csv`, `exclusion_audit.json`, `cohort_status_all315.csv` |
| Included-sequence leakage check | `results/week3_a100/metadata/leakage_report.json` |
| All 2,000 target/gap pairing records | `results/week3_a100/metadata/pairs.jsonl` |
| Pairing counts | `results/week3_a100/metadata/pairing_counts.json` |
| Non-wildfire tags | `results/week3_a100/metadata/nonwildfire_tags.csv` |
| Step A/B headline tables | `results/week3_a100/reports/step_a_accuracy_and_localization.csv`, `step_b_lag_sweep.csv` |
| Full stratified temporal metrics and confidence intervals | `results/week3_a100/reports/temporal_comparison.csv` |
| Per-image scores | `results/week3_a100/reports/temporal_per_image.csv` |
| Paired control differences | `results/week3_a100/reports/paired_differences.csv` |
| Original and greedy baseline summaries | `results/week3_a100/reports/baseline_original/`, `baseline_t0/` |
| Coordinate interpretation sensitivity | `results/week3_a100/reports/smokebench_gap/` |
| Ten examples, PNGs and full response text | `results/week3_a100/reports/qualitative/` |
| Original Slurm logs and job records | `results/week3_a100/logs/`, `jobs/` |
| Exact historical launch scripts | `results/week3_a100/launch/20261028T131410Z_3df04d/` |
| Original scientific Python modules, pinned requirements and tests | `code/` and the identical original copy at `results/week3_a100/code/` |
| Portable repository entry point and A100 job | `scripts/run_week3.py`, `scripts/run_a100.sh` |
| Independent saved-output audit | `results/week3_a100/audit_results.py` and `audit/` |

The legacy filename `event_map_full315_resolved.csv` contains the **included 298 rows**, not a resolved 315-sequence review. The explicitly named `event_map_included298_resolved.csv` represents that same included population. Read the exclusion audit when reporting completion.

The frozen manifest SHA256 is:

```text
f6195b9519721cfc4aca5b11adb5797bd78ada63bb29ab277eab7ebd21c19ef6
```

The archive contains 16 temporal run directories and 7,654 responses. Week 2 and greedy baseline sets each contain 1,500 task responses per model. No outputs from the separate alternative-GPU jobs or the earlier provisional teammate document are merged into this experiment.

Historical JSON/log files contain the original machine paths. Rewriting them would invalidate recorded hashes and run fingerprints. The new entry point resolves repository inputs locally and generates a new configuration for reruns. The official frozen manifest is never rewritten to change image paths.

The original dataset images and model/adapter weights are not included. Ten derived qualitative example images are included. The LoRA records establish the completed engineering check but do not allow re-hashing its absent adapter weights locally.

`PACKAGE_SHA256SUMS.txt` at the `Week3` folder root covers the delivered repository files. The nested original `SHA256SUMS.txt` covers the unchanged experimental export. `.gitattributes` prevents line-ending conversion of that evidence. New verification outputs live only in the added `audit/` directory.
