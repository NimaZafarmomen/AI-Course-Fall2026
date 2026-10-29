AI Course Fall 2026 — Week 3 temporal wildfire experiment

The accompanying one-cell script installs these source files and dispatches one
ACTION at a time. Change ACTION at the top of that same cell, then run it again.
Use the existing Palmetto project /home/nzafarm/results2/AgenticAI. Keep the
original manifests and runs in place. New metadata, predictions, reports and
logs go under WEEK3_DIR. GPU actions require an allocated CUDA GPU; setup,
download and prefetch require network access. No results are invented here.

RUN ORDER

1. ACTION="setup" with BASE_PYTHON pointing to Python 3.11 and OFFLINE=False.
   This creates a separate .venv-week3; the Week 2 environment is preserved.
   ACTION="test" runs the included CPU tests, not a GPU validation.
2. ACTION="audit" checks original raw predictions/configs and the exact frozen
   manifest, creates non-wildfire sidecar tags, recomputes baseline summaries
   with/without the 35 images, and scores the requested coordinate mistakes.
   This can run before the complete FIgLib release has been downloaded.
3. ACTION="download" downloads the original full 315-sequence release into
   FULL_FIGLIB_DIR. It can take substantial disk space and time; interrupted
   downloads reuse completed files. ACTION="prefetch" caches both exact model
   revisions. Use a network-enabled node. Download is serial in the supplied
   Week 2 downloader; no unsupported worker option is passed.
4. ACTION="prepare" inventories the release and creates
   WEEK3_DIR/metadata/event_map_full315.csv. Review the fire identity for every
   new sequence, supply the correct event_id, and mark reviewed=1. A new view of
   an existing test fire must use that existing event_id and inherit test.
   Date/name suggestions are not evidence that events match. Existing split
   assignments cannot be moved. Rerun prepare after review. It must say ready.
   The preparation report records split counts, substitutions, skips, pair
   coverage, source hashes and leakage checks. Do not edit the frozen JSONL.
5. ACTION="llama_setup" installs LLaMA-Factory 0.9.3 in .venv-llamafactory.
   ACTION="llama" on a BF16-capable GPU performs exactly ten optimizer steps
   on eight synthetic geometric images. This disposable rank-8 LoRA adapter is
   never used for the scientific experiments. The 262144-pixel cap and 2048
   training-token cutoff are engineering-check settings only. A configuration
   file alone is not success: status.json requires an exit code of zero, ten
   logged steps, finite loss and saved adapter artifacts. Incomplete runs with
   no checkpoint need a new llama_run_name; existing evidence is preserved.
6. ACTION="baseline_t0" reruns classification and both original box prompts
   with greedy decoding on the official 500 images, for MODEL="both" (or run
   MODEL="3b" and MODEL="7b" separately). Original temperature-0.5 runs remain
   the separate SmokeBench replication row. Run on an allocated GPU.
7. ACTION="stage_a" runs both models with all three temporal formats at k=3:
   two images, labeled side-by-side composite, brightness-matched change
   outlines. It also runs the prompt-matched NOW-only and NOW/NOW controls.
   The run saves the model's visible response text and parses the final box.
8. After BOTH models finish Step A, ACTION="select" freezes one format per
   model using highest mIoU on the same k=3-eligible test cohort. False-alarm
   rate and recall break ties. This is exploratory selection on the test set,
   not an unbiased final estimate of a tuned method's generalization.
9. ACTION="stage_b" runs that selected format at k=1,3,5,10 for both models.
   Completed k=3 outputs are reused. Missing historical frames are logged as
   availability skips, never confused with a failed/incomplete model run.
10. ACTION="report" writes tables, event-cluster bootstrap intervals, paired
    comparisons, five success/five failure examples and a draft conclusion.
    Inspect reports/run_status.csv and reports/deliverable_status.json. Review
    the selected examples and conclusion, then add your interpretation.

ACTION="status" records observed local evidence and lists manual work.
ACTION="slurm" only writes job scripts in WEEK3_DIR/slurm; it does not submit
jobs. Inspect GPU/account/partition settings before using sbatch. Default GPU
request is --gpus=a100:1, 64G memory, four CPUs and twelve hours, configurable
with slurm_gpus/slurm_mem/slurm_cpus/slurm_time and optional slurm_partition,
slurm_account or slurm_qos. Finish both Step A jobs, run select, then submit
Step B. Set OFFLINE=True after caches are populated if compute nodes lack
internet. Do not run GPU inference or training on a login node.

METHOD AND INTERPRETATION

The test sample is the original byte-identical 500-image JSONL, not an ID list
reconstructed from results. Images are tagged in a sidecar for house/VEGMGMT,
and reports retain both all-image and excluded-image populations. Time zero
means first visible plume; all time bins are minutes since visible plume.

For an image at t and gap k, a historical frame must be at or before t-k and
within one minute of it. Exact matches, earlier substitutions and skips are
recorded. Step A compares all arms on the same eligible k=3 cohort. Controls
also receive separately labeled full-frozen-cohort results. Step B includes
per-k availability and a common cohort across k to avoid treating different
image difficulty as a temporal-window improvement.

The temporal conditions share greedy decoding, the Week 2 resolution policy
and coordinate mapping, and a 512-token response limit. Composite coordinates
are mapped back to NOW. The prompt asks for observable change, smoke versus
listed confusers, then native bbox_2d JSON or an empty list. Invalid replies
remain explicit; they are not silently dropped from denominators.

Metrics include smoke recall, false alarms, mIoU, size/time breakdowns, and
localization hits (IoU >= 0.1 OR predicted-box center inside ground truth).
Confidence intervals resample whole event groups. The format's paired gain
against the NOW-only control is the main test of temporal context, and the
NOW/NOW control checks the two-image presentation. Baseline classification
comes from the separate original classification task; temporal classification
comes from the temporal response, so read those definitions when comparing.

The SmokeBench sensitivity audit reinterprets SAVED raw boxes as normalized
0–1, normalized 0–1000, or resized-image coordinates without mapping back.
A low counterfactual score is a plausible explanation, not proof of how the
paper's evaluators behaved. This bounded audit does not rerun those models.

SUBMISSION AND ACCESS

The code does not create GitHub invitations or upload raw artifacts. Confirm
the private AI-Course-Fall2026 repository includes the code, reviewed event
map, original frozen manifest, raw JSONL predictions, run configurations,
metric tables and relevant logs. Preserve the original Week 2 artifacts.
Add the advisor at sayedpedramhaeri@gmail.com and all team members through
GitHub collaborator settings, and verify their access. Keep raw datasets and
model weights outside Git. Include generated reports and the short Part 1
notes, the Step A/B comparison tables, ten examples with response text, and
your reviewed conclusion for the Oct 27, 2026 submission.

DIRECT CLI (after the one-cell script writes the sources and config)

The exact config path is printed by the cell. Use the installed source folder
as PYTHONPATH, then:
  /home/nzafarm/results2/AgenticAI/.venv-week3/bin/python -m week3.cli \
      --config /absolute/path/to/config.json --action status
Use --model 3b or --model 7b for independent model jobs.

The standalone Python file contains the identical cell and can also be run:
  python3 Wildfire_Week3_One_Cell.py --action help
  /path/to/python3.11 Wildfire_Week3_One_Cell.py --action setup
After ACTION="slurm", submit the generated baseline and dummy-training jobs:
  sbatch week3/slurm/w3_baseline_t0_3b.sbatch
  sbatch week3/slurm/w3_baseline_t0_7b.sbatch
  sbatch week3/slurm/w3_llama_3b.sbatch
When Part 1 is closed and prepare says ready, submit the two stage_a scripts.
After both finish, run ACTION="select", then submit both stage_b scripts.
Rerun the same job after an interruption; completed image responses are reused.
Do not edit bundled modules or model settings between segments of one run.

VALIDATION AND LIMITS

The Week 3 CPU suite checks temporal eligibility, immutable split assignments,
coordinate mapping, schema handling, resume safety, cluster bootstrapping,
matched-cohort reporting and dummy-training evidence. The packaged launcher's
audit action was also run against the actual original 500-image manifest and
3,000 saved responses, reproducing the Week 2 metrics exactly. No full-release
download or real GPU inference/training was performed in the preparation
environment. Two original generation-config tests require transformers; they
must run in the installed project environment with ACTION="test".

The composite keeps the common per-input pixel policy, so its NOW pane can
receive fewer processed pixels than NOW in the two-image condition; input
sizes and visual token counts are logged. Overlay brightness matching assumes
a fixed camera and does not perform geometric registration. These differences
should be acknowledged when interpreting a winning temporal format.

The existing temperature-0.5 baseline audit confirmed 35 house/VEGMGMT images.
On all 250 positives, SmokeBench-prompt mIoU was 0.067239 (3B) and 0.140400 (7B).
Deliberately reading these saved absolute coordinates as normalized 0-1 or
0-1000 gives 0.000000 for both models. Omitting resized-to-original mapping
gives 0.067356 and 0.139141. These are counterfactual scores, not new model runs
or proof of the published paper's implementation.

LLaMA-Factory configuration/API verified against official v0.9.3 sources:
https://github.com/hiyouga/LlamaFactory/blob/v0.9.3/examples/train_lora/qwen2_5vl_lora_sft.yaml
https://github.com/hiyouga/LlamaFactory/blob/v0.9.3/data/README.md
https://github.com/hiyouga/LlamaFactory/blob/v0.9.3/src/llamafactory/cli.py
https://github.com/hiyouga/LlamaFactory/blob/v0.9.3/src/llamafactory/train/sft/workflow.py
