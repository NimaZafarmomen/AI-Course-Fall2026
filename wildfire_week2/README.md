# Week 2 wildfire smoke baseline

This repository contains the code used for the 500-image FIgLib experiment,
the completed Qwen2.5-VL 3B and 7B result tables, and dataset inventories.
It supports the project **What Changed? Temporal-Contrast Vision-Language
Reasoning for Early Wildfire Smoke Localization**. This experiment is a
single-image baseline; no temporal model or fine-tuning was run.

Original package prepared by Nima Zafarmomen, October 13, 2026; repository documentation updated October 22. The original Word report is in `docs/`; the newer supplied report is at the repository root.

**Recovered run artifacts are now included.** Start with [RUN_ARTIFACTS.md](docs/RUN_ARTIFACTS.md) for the frozen manifest, raw predictions, configuration files, and portable CPU-only evaluation. Collaborator permissions are managed separately in GitHub.

## Completed results

| Model | Classification accuracy | Smoke recall | Specificity | SmokeBench mIoU | Native mIoU |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-VL 3B | 74.8% | 68.4% | 81.2% | 0.0672 | 0.1413 |
| Qwen2.5-VL 7B | 75.4% | 50.8% | 100.0% | 0.1404 | 0.1378 |

There are 500 distinct images, 250 annotated smoke positives and 250 pre-plume
negatives, from 21 held-out split groups and 43 camera sequences. Each model
answers three requests per image: classification, SmokeBench localization,
and native localization. Thus each model produces 1,500 responses.

Classification is a separate, shared True/False task. It is not rerun with a
native classification prompt. mIoU averages box-union IoU over the 250 annotated
positive images only; invalid replies and missed boxes score zero. Empty
negative images do not contribute perfect-IoU scores. The CSVs also report
box-presence accuracy, strict-schema metrics and invalid-output rates.

The native prompt improves 3B localization in this run but does not improve
7B overall. Single-sample temperature-0.5 inference does not establish statistical
significance. A temperature-zero secondary run is implemented but not completed.

The frozen sample includes 35 frames from folders named `house` or `VEGMGMT`.
These are disclosed in the report; a future wildfire-only analysis should use a
declared inclusion rule and should not silently replace these completed results.

## What is included

| Path | Purpose |
|---|---|
| `wildfire_one_cell.py` | Complete Python launcher with embedded modules; same code supplied for the completed run |
| `wildfire_one_cell.ipynb` | One-cell notebook equivalent; set project directory before execution |
| `wildfire/` and `tests/` | Readable modules; evaluator adds metadata-only mode, with four additional portability tests |
| `run_wildfire.sh` | Two-model smoke test, independent 3B/7B jobs, dependent CPU evaluation |
| `review_wildfire_events.py` | Review page creation and reviewed event-map installation |
| `run_pyronear_report.sh` | CPU-only archive download/inventory used for PyroNear |
| `run_wildfire_hardware_check.sh` | Optional hardware diagnostic script, separate from primary results |
| `manifests/`, `runs/baseline_native/`, `data/prompts/prompts.json` | Recovered original manifests, raw responses, run settings, and prompts |
| `reports/baseline_native/` | Original recovered report outputs, including metric definitions |
| `results/baseline_native/` | Original uploaded summary and per-image metric CSVs |
| `results/pyronear_archive_audit/` | Original full-archive inventories and audit reports |
| `results/pyronear_core_inventory.json` | Reconciled train/validation/test counts excluding 101 auxiliary images |
| `reviewed_inputs/` | Reviewed 145-row event map and 500 image IDs derived from result CSVs |
| `reference/prompts_verified_locally.json` | Verified prompt extraction reference, including the project native prompt |
| `evidence/` | Completed 3B/7B Slurm logs and checks on reported values |
| `scripts/check_report_results.py` | CPU-only reconciliation of aggregate and per-image results |
| `scripts/export_cluster_artifacts.py` | Export missing raw artifacts from the existing Palmetto project |
| `PROVENANCE.json` | Package provenance and explicit missing artifacts |
| `docs/ARCHIVED_SETUP_NOTES.txt` | Historical setup notes embedded in the original launcher; current README supersedes stale status statements |

Model weights, dataset images and virtual environments are excluded. The PyroNear
CSV files are inventories, not image data.

## Preserve the completed experiment

The completed jobs used source bundle **693683369ce387af**. The embedded source
and embedded launcher are unchanged. On October 22, the readable `wildfire/evaluate.py` gained an opt-in `--metadata-only` flag for saved-result evaluation; its scoring formulas are unchanged. The original evaluator remains in the original ZIP and embedded launcher. The helper scripts
under `scripts/` were added during packaging and did not generate the model
predictions. The launcher defaults to an older example project path; always
pass `--project-dir` or edit `PROJECT_DIR` in the notebook.

Do not rerun `prepare` or `prepare_figlib` in the completed project: these actions
regenerate its initial event map. Do not mark unchecked events as reviewed.
Use the preserved reviewed mapping and frozen manifest for this experiment.

The original frozen manifest, raw `predictions.jsonl`, run configurations, completion records, and prompt JSON were recovered from Palmetto on October 22. Their bytes are preserved in this repository. The 500-ID CSV remains a convenient index; the authoritative frozen sample is now `manifests/figlib500.jsonl`.

See [RUN_ARTIFACTS.md](docs/RUN_ARTIFACTS.md) for exact paths, validation results, and the metadata-only scoring command. The original absolute image paths are intentionally preserved because `run.json` records the original manifest hash. Source dataset images and complete installed-environment snapshots remain outside this package. The export helper remains available for future archival work.

## Validate the supplied results without a GPU

From the extracted repository folder:

```bash
python scripts/check_report_results.py
```

This checks all 28 summary rows against the 2,000 per-image rows and confirms
500 image IDs, 21 event groups, and matching classification scores between the
two localization rows. To score the recovered predictions directly without cluster images, use the `python3 -m wildfire.evaluate --metadata-only` command in [RUN_ARTIFACTS.md](docs/RUN_ARTIFACTS.md). Image pixel verification and new inference still require the original dataset files.

## Environment and a fresh reproduction

The cluster logs record Python **3.11.5**, PyTorch **2.6.0+cu124**, Transformers
**4.51.3**, and an **NVIDIA A100 80 GB**. Requirements files pin the remaining
packages. The code installs LLaMA-Factory **0.9.3** in a separate environment,
but no completed installation log was supplied; its installation remains unverified.

Use a new project directory for a new experiment. Run shell commands in a terminal;
in Jupyter, add `%%bash` before a shell block. The complete Python launcher can
instead be pasted directly into one Python cell. Setup requires a Python 3.11
interpreter; the existing `rl_env` Python 3.10 is unsuitable for the setup guard.

```bash
cd /path/to/new/wildfire_week2
python3.11 wildfire_one_cell.py --project-dir "$PWD" --action setup --python-bin "$(command -v python3.11)" --no-offline
.venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action prepare --no-offline
.venv/bin/python review_wildfire_events.py --project-dir "$PWD"
```

Open the generated `reports/event_review.html`, review incident grouping across
camera sequences, and export the reviewed CSV. For reproducing this study, the
supplied reviewed mapping can be inspected and installed as follows:

```bash
.venv/bin/python review_wildfire_events.py --project-dir "$PWD" --install reviewed_inputs/figlib.event_map.reviewed.csv
.venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action freeze
.venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action download_models --no-offline
WORKDIR="$PWD" bash run_wildfire.sh submit
```

`WORKDIR="$PWD"` is necessary when Open OnDemand has inherited a different
`SLURM_SUBMIT_DIR`. Plain `sbatch run_wildfire.sh` runs only the two-model smoke
test. The `submit` branch submits the complete dependency chain. Each full model
job requests one A100, two CPUs, 48 GB host memory and four hours on `work1`.
Use the cluster's approved partition/account settings when adapting elsewhere.

Fresh model downloads default to revision `main`. The originally downloaded
snapshots were `66285546d2b821cf421d4f5eb2576359d3770cd3` (3B) and
`cc594898137f460bfe9f0759e9844b3ce807cfb5` (7B). Export the actual baseline
`run.json` files and use their resolved revisions for an exact model-version
reproduction. The module CLIs expose `--revision` for downloads and inference;
the one-cell wrapper does not expose that option. Keep cache/revision settings
consistent. A newly frozen manifest at different absolute image paths will
have a different hash and must use a fresh run directory.

For CPU tests in the installed project environment:

```bash
.venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action tests
```

## Prompts, coordinates and decoding

`wildfire.download prompts` extracts the paper's classification and box prompts
from PDF page 5 and checks their normalized hashes. It does not paraphrase them.
Only PDF wrapping/spacing is normalized. If verification fails, inspect the PDF
and extraction; do not change hashes merely to bypass the check.

The project native prompt requests JSON objects with `bbox_2d` and `label`,
specifies absolute input-image pixels, and asks for `[]` when smoke is absent.
It is project wording using Qwen2.5-VL's documented grounding format, not an
official smoke-specific Qwen prompt. The comparison changes wording and coordinate
instructions as well as schema; it is not a schema-only causal ablation.

Both box outputs are interpreted in processed-image pixels and mapped to original
dimensions. There is no 0–1000 normalization. Out-of-image predictions are clipped
and logged. Malformed JSON/geometry is not repaired by guessing coordinates.
Recoverable schema differences are scored and recorded; strict-schema mIoU is
provided separately. Classification accepts a Boolean with an optional single
trailing period; invalid prose is scored as incorrect, not converted to negative.

Primary decoding: BF16, SDPA, batch size 1, temperature 0.5, top_p 1, top_k 0,
repetition penalty 1.05, one beam, maximum 8 classification tokens and 384 box
tokens. Minimum/maximum image pixels: 3,136 / 12,845,056. Large FIgLib frames
remain near their native resolution, subject to processor rounding to multiples
of 28. Both models passed the five-image smoke test at this setting.

Seed 42 determines a per-image/task seed; the two box prompts share the same
grounding seed. Raw and effective generation configurations are recorded by the
runner. Different hardware/library versions may still change sampled outputs.
The paper does not fully specify the decoding, preprocessing and parsing controls,
so these are declared implementation choices, not proven identical defaults.

## Dataset scope and remaining work

FIgLib: the completed import covers **11,428 images in 145 sequences** containing
box-annotated frames, with 5,762 smoke frames, 5,666 pre-plume frames, 5,046 boxed
images and 716 smoke frames without boxes. Median spacing is 60 seconds. Signed
filename offsets refer to first visible plume, not verified physical ignition.
The original paper's 315-sequence release is larger; a full original-release
download/report was not confirmed. Do not relabel this subset as the full release.

The separate full-report action preserves the pilot manifests but downloads
another copy of the overlapping sequences; allow enough scratch space:

```bash
.venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action full_figlib_report --no-offline
```

PyroNear: the downloaded author video archive contains 80,828 images in 1,055
folders. The three data splits contain **80,727 images in 1,049 folders**; the
other 101 images are in six `wtfa/` auxiliary folders. The core inventory has
55,088 nonempty labels, including 45 coordinate-invalid files, 9,610 empty labels,
and 16,029 missing labels. Missing labels remain unknown. The full audit's 838
issue entries include 793 minor rounding warnings, not 838 failed images.
The audit intentionally exits nonzero after writing reports when coordinate
errors remain; that does not imply the download failed.

The observed median within-folder gap is 30 seconds, but 125 core folders have
gaps over one day. No universal minutes-since-ignition label was established.
Class IDs 0 and 1 need a verified semantic mapping. The expected metadata reader
did not recover source/event IDs. Filename markers identify 24,690 FIgLib/HPWREN
images across 315 folders; exclude these before independent cross-dataset tests.
Do not run the legacy `prepare_pyronear` action as if this archive were already
evaluation-ready: it assumes per-folder source metadata and a configured smoke
class. Resolve those issues first. No PyroNear inference is claimed.

To rerun the archive inventory on an existing download:

```bash
WILDFIRE_PROJECT_DIR="$PWD" PYRO_REPORT_ONLY=1 bash run_pyronear_report.sh
```

The original audit includes auxiliary folders. The reconciled core JSON and Word
report explicitly separate them. These reports do not establish incident identities
or certify that every box is correct.

To complete or verify the separate fine-tuning environment:

```bash
.venv/bin/python wildfire_one_cell.py --project-dir "$PWD" --action setup_llamafactory --python-bin "$PWD/.venv/bin/python" --no-offline
.venv-llamafactory/bin/llamafactory-cli help
```

This setup consumes additional storage and is unnecessary for the completed
inference results. Preserve its installation snapshot before marking it complete.

## GitHub preparation

Create a **private** repository when ready and invite Pedram and the team yourself.
This package has not created a repository or sent invitations. Upload the extracted
files, including the README, code, tests, report, small result tables and provenance.
Keep raw datasets and weights on the cluster. The `.gitignore` excludes bulk files.
No open-source license has been selected for the group's project code; decide
that with the team before any public release. Dataset/model licenses remain separate.

## References

- Qi et al. (2025), SmokeBench: https://arxiv.org/abs/2512.11215
- Dewangan et al. (2022), FIgLib and SmokeyNet: https://doi.org/10.3390/rs14041007
- Seidel et al. (2025), ForestFireVLM paper: https://doi.org/10.3390/drones9050347
- Lostanlen et al. (2025), PyroNear-2025 v3: https://arxiv.org/abs/2402.05349v3
- Qwen2.5-VL model card: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct
- ForestFireVLM author code: https://github.com/leon-seidel/ForestFireVLM
- PyroNear author code and download links: https://github.com/joseg20/wildfires2025
