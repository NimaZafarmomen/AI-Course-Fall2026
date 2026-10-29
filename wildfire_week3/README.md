# AI Course Fall 2026 — Week 3

## Temporal context for early wildfire smoke localization

This is the **Week 3 upload folder** for the existing `AI-Course-Fall2026` repository. Add this whole folder as `Week3/`. The included earlier baseline files provide reference evidence for the Week 3 comparisons.

Clemson University · Project advisor: Sayed Pedram Haeri

This repository contains the completed Week 3 experiments with Qwen2.5-VL-3B and 7B, the original Week 2 predictions, the greedy baseline predictions, and the original frozen 500-image test manifest. The evaluated vision-language models were not fine-tuned. A separate ten-step dummy LoRA run checked the training environment.

**Main finding:** presenting BEFORE and NOW as separate images ranked highest among the tested temporal formats for both models. It improved the prompt-matched controls, but did not outperform the original greedy single-image baseline. Output-format failures, especially for 3B, affect interpretation of those gains.

The full release was inventoried, but **17 unresolved sequences were excluded**, leaving 298 included sequences. All 500 official test images remain. The included-sequence leakage audit passed; event review of all 315 sequences is still incomplete.

## Start here

- [Week 3 Word report](reports/Wildfire_Week3_Report.docx)
- [Step A comparison table](results/week3_a100/reports/step_a_accuracy_and_localization.csv)
- [Step B reference-gap sweep](results/week3_a100/reports/step_b_lag_sweep.csv)
- [Full metrics, breakdowns and confidence intervals](results/week3_a100/reports/temporal_comparison.csv)
- [Paired comparisons against controls](results/week3_a100/reports/paired_differences.csv)
- [Ten qualitative examples and full responses](results/week3_a100/reports/qualitative/examples.md)
- [Setup and reproduction instructions](docs/REPRODUCIBILITY.md)
- [Where every artifact is stored](docs/ARTIFACTS.md)

## Methodology

The original frozen sample contains 250 annotated smoke images and 250 pre-plume negatives from 43 sequences and 21 event groups. Positive examples are balanced across five SmokeBench size bins. The manifest is retained byte-for-byte; no test sample was reconstructed from a result-derived ID list.

For each target NOW frame at time t, the loader seeks BEFORE at t − k for k = 1, 3, 5 or 10 minutes. If that frame is missing, it uses the nearest earlier frame within one minute of the requested reference. Otherwise it records a skip. Time means **minutes since visible plume**, not time since ignition. Every substitution and skip is included in the pairing metadata.

Step A compares three temporal presentations at k = 3: separate BEFORE/NOW images, a labeled side-by-side composite, and brightness-matched change outlines on NOW. Two controls use the same reasoning task: NOW alone and NOW supplied twice. Step B sweeps the four reference gaps for the selected format on each model, reusing the completed k = 3 run. Selection uses the frozen test sample and is exploratory.

All 16 temporal runs use greedy decoding, a 512-token output limit, bfloat16, SDPA attention, repetition penalty 1.05 and seed 42. The per-input resolution policy is unchanged: 3,136 minimum and 12,845,056 maximum pixels. Predicted coordinates are mapped from processor-resized input pixels into the original NOW frame. Input geometry and coordinate corrections are logged.

Accuracy counts invalid classification replies as incorrect. Recall uses all smoke positives. Localization mIoU averages over all annotated positives, with empty or invalid localization scored as zero. A localization hit means IoU ≥ 0.1 or a predicted box center inside ground truth. Confidence intervals use 2,000 bootstrap resamples of whole event groups. Main tables are also reported without the 35 house/VEGMGMT images.

## Results

Step A uses the same 479 eligible images for every condition: 250 positives and 229 negatives.

| Model | Input | Accuracy | Smoke recall | False alarms / 229 | mIoU | Localization hit rate |
|---|---|---:|---:|---:|---:|---:|
| 3B | NOW alone | 31.5% | 7.2% | 4 | 0.0000 | 0.0% |
| 3B | NOW twice | 50.7% | 28.4% | 2 | 0.0465 | 17.2% |
| 3B | BEFORE + NOW | **73.3%** | **63.2%** | 21 | **0.0740** | **29.2%** |
| 3B | Composite | 16.3% | 1.6% | 6 | 0.0000 | 0.0% |
| 3B | Change overlay | 46.3% | 3.2% | 9 | 0.0059 | 1.2% |
| 7B | NOW alone | 55.3% | 14.4% | 0 | 0.0398 | 13.6% |
| 7B | NOW twice | 58.9% | 21.2% | 0 | 0.0386 | 16.8% |
| 7B | BEFORE + NOW | **68.1%** | **39.6%** | 2 | **0.0585** | **28.8%** |
| 7B | Composite | 65.1% | 34.0% | 2 | 0.0491 | 19.2% |
| 7B | Change overlay | 48.4% | 1.2% | 0 | 0.0036 | 1.2% |

On those same 479 images, the original greedy classifier reaches **74.9% for 3B and 73.9% for 7B**. Its native grounding mIoU is **0.1422 and 0.1418**, respectively, on the same 250 positives. Classification and box localization in that original baseline are separate requests, unlike the temporal joint response.

On the full frozen 500 images, greedy baseline accuracy is 75.6% for 3B and 75.0% for 7B. Earlier temperature-0.5 accuracy is 74.8% and 75.4%; those saved runs remain the separate replication reference.

For Step B, the fair comparison uses the 431-image intersection available at every gap. Both models' highest observed mIoU occurs at three minutes. Ten minutes gives the highest accuracy and recall on that intersection. Per-gap cohorts have different negative counts and should not be used to infer the effect of changing the gap.

## Interpretation and limitations

The 3B model finds more smoke but raises more false alarms. The 7B model is more conservative. Neither localizes any of the 50 very-small positives successfully at k = 3 under the stated hit rule; both also record no hits among the 38 positives in the first five minutes.

Strict output parsing is an important limitation. In the matched Step A cohort, 245 of 479 3B NOW-only classification replies are invalid. A separately labeled post hoc diagnostic accepting explicit labels wrapped in Markdown raises that control's accuracy from 31.5% to 64.3%; the 3B two-image score remains 73.3%. This diagnostic does not replace primary scores. The observed control gain therefore combines temporal information with better output compliance.

The 17 exclusions leave full-release event review unfinished. Format/lag selection on the test set, unequal visual-token budgets between presentations, missing explanations in some replies, and residual event-identity uncertainty limit stronger claims. The balanced sample's accuracy is not an operational wildfire-alert accuracy under natural prevalence.

## Check the saved results on CPU

From inside the `Week3` directory, with Python 3.10–3.12:

```bash
python3 -m venv .venv-audit
.venv-audit/bin/python -m pip install -r requirements-audit.txt
.venv-audit/bin/python scripts/run_week3.py verify
```

This checks all 188 original exported-file checksums, the unchanged frozen manifest, all 7,654 temporal responses, per-image scoring and coordinate projection, and 52 headline rows with confidence intervals. It writes only the separate `results/week3_a100/audit/` outputs. No GPU, source photographs, model weights or original Palmetto home directory are needed for this audit.

All code is expanded under [code/](code/), including baseline inference/evaluation, temporal loading/rendering/inference, metrics, LoRA checks and tests. New portable launch files are under [scripts/](scripts/); the exact scripts used on Palmetto remain in the original evidence archive. [Reproduction instructions](docs/REPRODUCIBILITY.md) explain both routes.

Source dataset photographs, model weights and the dummy LoRA adapter weights are external. Saved raw responses, configurations, logs, manifest, metrics and qualitative examples are included. Original paths inside historical JSON files identify the producing environment; they are retained for provenance and are not required by the CPU audit.

## Uploading this package

Extract the ZIP and upload the **whole `Week3` folder** into the existing `AI-Course-Fall2026` repository. The resulting paths should include `Week3/README.md`, `Week3/code/`, `Week3/scripts/`, `Week3/reports/` and `Week3/results/`. This adds Week 3 alongside earlier work. The ZIP is a delivery container; the expanded files are the reviewable repository. The Word report has a neutral filename and no personal author name. Original experimental evidence retains its original bytes and recorded provenance.

Repository visibility and collaborator access are managed separately in GitHub. This package does not publish files or send invitations.
