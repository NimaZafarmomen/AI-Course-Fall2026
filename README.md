# AI Course Fall 2026

**Nima Zafarmomen · Clemson University**

## Wildfire smoke localization project

**What Changed? Temporal-Contrast Vision-Language Reasoning for Early Wildfire Smoke Localization**

This repository contains the submitted Week 2 report and complete code package. The completed stage establishes single-image Qwen2.5-VL 3B and 7B baselines on 500 FIgLib images. Temporal contrast, fine-tuning, and PyroNear model evaluation remain future work in this version.

## Files

- [Week 2 report](Wildfire_Week2_Report_Nima_Zafarmomen.docx) — experiment design, dataset inventories, results, limitations, and next steps.
- [Complete Week 2 code package](Wildfire_Week2_Code_Nima_Zafarmomen.zip) — Python modules, a one-cell script and notebook, Palmetto Slurm scripts, tests, reviewed event mapping, metric tables, audit inventories, and run logs.

Extract the ZIP and open `wildfire_week2/README.md` for setup and execution instructions. The two supplied files are preserved byte-for-byte; only their upload suffixes were removed from the filenames.

## Baseline results

| Metric | Qwen2.5-VL 3B | Qwen2.5-VL 7B |
| --- | ---: | ---: |
| Classification accuracy | 74.8% | 75.4% |
| Smoke recall | 68.4% | 50.8% |
| SmokeBench prompt mIoU | 0.0672 | 0.1404 |
| Native grounding prompt mIoU | 0.1413 | 0.1378 |

Both models use the same 250 annotated smoke images and 250 pre-plume negatives. Localization mIoU is evaluated on the positive images. These are single-image baseline results, not temporal-contrast results.

Raw datasets and model weights are not included. Original raw predictions, baseline run configurations, and the frozen sample manifest remain on Palmetto, as documented in the report. The archive contains an export script to collect those run artifacts.
