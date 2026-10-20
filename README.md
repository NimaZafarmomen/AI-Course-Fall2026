# AI Course Fall 2026

## What Changed? Temporal-Contrast Vision-Language Reasoning for Early Wildfire Smoke Localization

**Clemson University · Fall 2026**

| Project team | Role |
| --- | --- |
| Nima Zafarmomen | Team leader |
| Archer Lee Pergande | Team member |
| Max Engelhorn | Team member |
| Sayedpedram (Pedram) Haeri Boroujeni | Project advisor |

This project investigates whether comparing a current camera image with an earlier reference image can help vision-language models detect and locate newly emerging wildfire smoke. Small, faint plumes can resemble clouds, haze, or background features. Temporal comparison is the proposed next step for distinguishing new visual changes from persistent scene content.

**The completed Week 2 experiment establishes the single-image baseline.** We evaluated pretrained Qwen2.5-VL 3B and 7B on the same frozen set of 500 FIgLib images and compared two bounding-box prompts. No temporal inputs, fine-tuning, or PyroNear model evaluation were used to produce the results below.

## Code and reports

The extracted code is in [`wildfire_week2/`](wildfire_week2/). The original ZIP remains available as the supplied package snapshot.

| Resource | Contents |
| --- | --- |
| [Current Week 2 report](Wildfire_Week2_Report_Nima_Zafarmomen.docx) | October 17 report: literature summaries, methodology, dataset audits, results, and limitations |
| [Python modules](wildfire_week2/wildfire/) | Download, preparation, inference, parsing, and evaluation |
| [One-cell Python launcher](wildfire_week2/wildfire_one_cell.py) · [Notebook](wildfire_week2/wildfire_one_cell.ipynb) | Complete project launcher and notebook equivalent |
| [Palmetto submission script](wildfire_week2/run_wildfire.sh) | Preliminary checks, independent 3B/7B jobs, and dependent CPU evaluation |
| [Summary results](wildfire_week2/results/baseline_native/results_by_size.csv) · [Per-image results](wildfire_week2/results/baseline_native/per_image_metrics.csv) | Overall and smoke-size metrics |
| [Reviewed event map](wildfire_week2/reviewed_inputs/figlib.event_map.reviewed.csv) | Reviewed sequence grouping used to separate events across splits |
| [Run logs and checks](wildfire_week2/evidence/) | Completed model logs and result verification |
| [PyroNear audit](wildfire_week2/results/pyronear_archive_audit/) | Inventories, timing information, and annotation issues |
| [Original setup guide](wildfire_week2/README.md) | Detailed environment and execution instructions |
| [Original code ZIP](Wildfire_Week2_Code_Nima_Zafarmomen.zip) | Unmodified supplied package |

The top-level Word document is the current supplied report. The older October 13 report in `wildfire_week2/docs/` is retained for provenance. Source code and recorded results are preserved from the supplied package, including its original README, checksums, and provenance. The 30.8 MB PyroNear image inventory is stored as `wildfire_week2/results/pyronear_archive_audit/images.csv.gz` to meet GitHub’s browser upload limit; decompression restores the original CSV byte-for-byte. Their repository-creation statements are historical; this top-level README describes the current organization.

## Methodology

### 1. Audit the data and define labels

The completed FIgLib import contains **11,428 images from 145 camera sequences**: 5,762 smoke frames and 5,666 pre-plume frames. Of the positive images, 5,046 have bounding boxes and 716 do not. Unboxed smoke frames are not treated as negatives; they are excluded from the scored positive sample.

This is a subset of the original 315-sequence release. Filename offsets refer to the **first visible plume**, not independently measured physical ignition. Multiple camera sequences can show the same fire, so sequence identity alone is insufficient for separating events.

### 2. Separate event groups and freeze the sample

The reviewed mapping assigns 145 sequences to **71 split groups**. Seed 42 partitions groups using nominal train/validation/test fractions of 60%/10%/30%. All frames assigned to one group remain in one split. Train and validation partitions are reserved for future development; no model weights were fitted in Week 2.

The frozen evaluation sample contains **500 images from 21 held-out groups and 43 camera sequences**:

- **250 annotated smoke positives:** 50 in each of five size bins.
- **250 pre-plume negatives:** drawn from the selected sequence collection.

Selection cycles across event groups to reduce dominance by adjacent frames. Both models and both localization prompts use the same images. The reviewed map supports separation under the assigned groups, but is not an independently certified incident catalogue.

| Smoke-size bin | Ground-truth area in original-image pixels squared | Positive images |
| --- | ---: | ---: |
| Very Small | (42, 4,356] | 50 |
| Small | (4,356, 11,232] | 50 |
| Medium | (11,232, 28,565] | 50 |
| Large | (28,565, 83,157] | 50 |
| Very Large | (83,157, 2,232,020] | 50 |

These are fixed SmokeBench thresholds, not sample-derived quantiles. For multiple ground-truth boxes, the implementation uses their union area.

### 3. Ask three independent questions per image and model

We run **Qwen2.5-VL-3B-Instruct** and **Qwen2.5-VL-7B-Instruct**, using pretrained weights without fine-tuning.

| Request | Purpose | Expected output |
| --- | --- | --- |
| Smoke classification | Decide whether smoke is present | True/False using the SmokeBench classification prompt |
| SmokeBench localization | Locate smoke with the published box prompt | Coordinate lists |
| Native-format localization | Test project-written wording aligned with Qwen's grounding interface | JSON objects containing `bbox_2d` and `label`, or `[]` when smoke is absent |

This gives **1,500 responses per model and 3,000 across the full runs**. Classification is requested once per image/model and shared between the two localization conditions. No separate native classification experiment was run.

The published prompts are extracted from SmokeBench and checked against normalized text hashes. The native prompt changes wording and coordinate instructions as well as output structure; therefore, this is **not a schema-only ablation**.

### 4. Control inference and coordinate handling

Both models ran on Palmetto with **Python 3.11.5, PyTorch 2.6.0+cu124, Transformers 4.51.3, and an NVIDIA A100 80 GB GPU**.

| Setting | Value |
| --- | --- |
| Precision and attention | BF16; SDPA |
| Batch size | One image per request |
| Sampling | Temperature 0.5; top_p 1; top_k 0; one beam |
| Repetition penalty | 1.05 |
| Maximum output tokens | 8 for classification; 384 for localization |
| Processor pixel limits | 3,136 minimum; 12,845,056 maximum |
| Randomness | Seed 42 with deterministic per-image/task seeds |
| Prompt comparison | Both box prompts share the per-image grounding seed |

Five-image checks preceded the full runs. Processed input dimensions are recorded, and predicted boxes are mapped from processed-image pixels to original-image coordinates. No 0–1000 normalization is applied. Coordinate clipping is recorded; malformed geometry is not repaired by guessing coordinates.

### 5. Evaluate detection and localization separately

**Classification accuracy** measures correct decisions across all 500 images. **Smoke recall** measures detected positives among the 250 smoke images. **Specificity** measures correctly rejected negatives among the 250 pre-plume images.

**Localization mIoU** averages intersection-over-union over the **250 annotated positives**. For each image, predicted boxes form one union region and ground-truth boxes form another. IoU is the area of their intersection divided by the area of their union. Missed detections and invalid outputs score zero. Negative images are excluded from mIoU.

The primary score retains recoverable schema differences and flags them; strict-schema scores are supplied separately. Box-presence metrics in the CSVs are distinct from the dedicated classification task. The 2,000 per-image rows represent 500 images × two models × two localization conditions, not 2,000 independent images.

## Results

### Overall performance

| Metric | Qwen2.5-VL 3B | Qwen2.5-VL 7B |
| --- | ---: | ---: |
| Classification accuracy | 74.8% | 75.4% |
| Smoke recall | 68.4% | 50.8% |
| Specificity | 81.2% | 100.0% |
| Smoke images detected / 250 | 171 | 127 |
| Smoke images missed / 250 | 79 | 123 |
| False alarms / 250 negatives | 47 | 0 |
| SmokeBench prompt mIoU | 0.0672 | 0.1404 |
| Native grounding prompt mIoU | 0.1413 | 0.1378 |
| Native minus SmokeBench mIoU | +0.0741 | −0.0026 |

**Overall accuracy hides missed smoke.** The 7B model correctly classifies three more images overall but misses 44 more smoke images than 3B. Its higher specificity offsets its lower recall. Zero false alarms in these 250 negatives does not establish a zero false-alarm rate in deployment.

**Prompt benefits depend on model size.** Native prompting increases 3B mIoU from 0.0672 to 0.1413, with gains in every size bin. For 7B, improvements for smaller regions are offset by lower scores for large and very large regions. These observations support further controlled prompt experiments, without establishing a universal improvement.

### Performance by smoke size

Each row contains 50 positive images. Recall is therefore the fraction of smoke frames detected within that size group. The mIoU columns below use the native grounding prompt; both prompt conditions are in the [summary CSV](wildfire_week2/results/baseline_native/results_by_size.csv).

| Smoke size | 3B recall | 7B recall | 3B native mIoU | 7B native mIoU |
| --- | ---: | ---: | ---: | ---: |
| Very Small | 48.0% | 24.0% | 0.0239 | 0.0752 |
| Small | 56.0% | 46.0% | 0.0878 | 0.1388 |
| Medium | 74.0% | 58.0% | 0.1811 | 0.1686 |
| Large | 76.0% | 58.0% | 0.2178 | 0.1769 |
| Very Large | 88.0% | 68.0% | 0.1958 | 0.1296 |

**Very small plumes remain difficult.** The models miss 52% and 76% of Very Small positives, respectively, and localization scores remain low. Small image area is a visual-size proxy; it does not prove proximity to physical ignition.

### Output validity

| Model | Localization prompt | Invalid replies / 500 | Strict-schema mIoU |
| --- | --- | ---: | ---: |
| 3B | SmokeBench | 10 | 0.0646 |
| 3B | Native | 1 | 0.1413 |
| 7B | SmokeBench | 3 | 0.1404 |
| 7B | Native | 17 | 0.1378 |

All classification replies were valid. Localization validity describes whether an output can be parsed, not whether its box is correct. Native prompting reduced invalid replies for 3B but increased them for 7B in this run.

## PyroNear preparation

The downloaded PyroNear archive was audited for a future independent test. Its core splits contain **80,727 images in 1,049 folders**; another 101 images are auxiliary. The audit identifies 45 coordinate-invalid label files, 9,610 empty labels, and 16,029 images without matching labels. Missing labels remain unknown.

Filename markers identify **24,690 FIgLib/HPWREN images in 315 folders inside PyroNear**. These overlapping images must be excluded before claiming independent cross-dataset performance. Class semantics, source identity, incident grouping, and temporal continuity also need verification. **No PyroNear inference result is reported here.**

## Run and verify

From the repository root, check the supplied metrics without a GPU or model downloads:

```bash
python wildfire_week2/scripts/check_report_results.py
```

The checker reconciles **28 summary rows with 2,000 per-image rows**, confirms 500 distinct images and 21 held-out groups, and verifies the shared classification results. This validates aggregation, not the original pixels or generated text.

Restore the compressed inventory, then verify the original package checksums (decompression keeps the `.gz` copy):

```bash
cd wildfire_week2
gzip -dk results/pyronear_archive_audit/images.csv.gz
sha256sum -c SHA256SUMS.txt
```

For setup and fresh runs, follow the [detailed setup guide](wildfire_week2/README.md#environment-and-a-fresh-reproduction). After setup, event review, freezing, and model download, submit the full Palmetto dependency chain from the prepared project directory:

```bash
WORKDIR="$PWD" bash run_wildfire.sh submit
```

Plain `sbatch run_wildfire.sh` runs only the preliminary smoke test. Use a fresh directory for a new experiment. **Do not rerun preparation in the completed baseline directory**, because it can regenerate the initial event map. Preserve the reviewed mapping, original frozen sample, and held-out group assignments.

## Limitations and next steps

The results use one frozen sample and one sampled response per request at temperature 0.5. There are no confidence intervals or repeated generation seeds. Future uncertainty estimates should resample event groups because frames from one event are correlated.

This is a 500-image task replication, not a numerical reproduction of the full SmokeBench benchmark. It uses box-annotated, quality-filtered positives and pre-plume negatives. The sample also contains 35 frames from folders named `house` or `VEGMGMT`; a later wildfire-only analysis needs an explicit inclusion rule. Results do not establish reliability on arbitrary smoke-free scenes or all smoke frames.

Planned next steps:

1. Export the original prediction JSONL files, run configurations, environment snapshots, and **frozen 500-image manifest** from Palmetto using the [export helper](wildfire_week2/scripts/export_cluster_artifacts.py). The result-derived image-ID CSV is not an equivalent replacement.
2. Confirm the full 315-sequence FIgLib inventory and review new sequences without moving existing test groups between splits.
3. Compare current-frame input with an earlier reference frame while keeping the evaluation sample fixed. Assess detection, localization, false alarms, and visible-plume-relative timing.
4. Quantify uncertainty and generation variability, then evaluate independent PyroNear data after resolving overlap and annotation issues.
5. Verify the separate LLaMA-Factory environment before fine-tuning. No fine-tuning result is included in this baseline.

Raw images, model weights, and environments are not included. The missing original run artifacts remain on Palmetto, as documented in the report. Adding team names here records project roles; it does not grant repository access.

## Background references

- Qi et al., *SmokeBench: Evaluating Multimodal Large Language Models for Wildfire Smoke Detection* — [paper](https://arxiv.org/abs/2512.11215v1).
- Dewangan et al., *FIgLib & SmokeyNet: Dataset and Deep Learning Model for Real-Time Wildland Fire Smoke Detection* — [paper](https://doi.org/10.3390/rs14041007).
- Seidel et al., *Advancing Early Wildfire Detection: Integration of Vision Language Models with Unmanned Aerial Vehicle Remote Sensing for Enhanced Situational Awareness* — [paper](https://doi.org/10.3390/drones9050347).
- Lostanlen et al., *Constructing a Real-World Benchmark for Early Wildfire Detection with the New PyroNear2025 Dataset* — [paper](https://arxiv.org/abs/2402.05349v3).
- Bai et al., *Qwen2.5-VL Technical Report* — [paper](https://arxiv.org/abs/2502.13923).
