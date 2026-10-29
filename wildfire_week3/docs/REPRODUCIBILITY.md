# Reproducing the saved results and running new experiments

## 1. Verify the delivered results without a GPU

Use Python 3.10–3.12. These commands assume a Linux/macOS terminal inside the `Week3` directory; Windows users can use the equivalent virtual-environment Python path.

```bash
python3 -m venv .venv-audit
.venv-audit/bin/python -m pip install -r requirements-audit.txt
.venv-audit/bin/python scripts/run_week3.py verify
```

The audit validates original file checksums, the frozen sample, all saved temporal responses and run fingerprints, temporal-pair rules, response parsing and coordinate projection, independent union IoU, per-image scores, and 52 headline rows with confidence intervals. It also writes the separately labeled classification-parsing sensitivity and matched-baseline accuracy tables. Outputs are in `results/week3_a100/audit/`. The original predictions, metadata and metric tables are read-only inputs.

This route needs neither photographs nor access to any `/home/nzafarm` or `/scratch/nzafarm` directory. It verifies the saved evidence; it does not execute new inference, inspect unavailable source photographs, or revalidate the absent LoRA adapter weights.

The original export's checksums can also be checked with standard `sha256sum` on Linux:

```bash
cd results/week3_a100
sha256sum -c SHA256SUMS.txt
```

Return to the `Week3` directory before following the remaining commands.

## 2. Scientific source and provenance

`code/` is an unchanged copy of the scientific modules exported with the completed experiment (bundle `6eed29a5f7d1ff33`). Its second copy under `results/week3_a100/code/` is part of the checksum-preserved original evidence. The original engine, prompts, parser, geometry, exclusion list, resolution settings and metrics are unchanged.

The new `scripts/run_week3.py` only resolves paths, initializes a new output directory, and dispatches to those modules and the archived exclusion-aware A100 runner. It does not require the former external `Wildfire_Week3_Run_Kit` folder. It refuses an existing output directory at initialization and refuses to use the archived results directory for new runs.

The old launch scripts and `code/README_RUN.txt` describe the original Palmetto deployment, including the historical one-cell materializer. They are preserved as provenance. Use this document and the new repository entry point from inside `Week3` after a fresh checkout.

## 3. Optional new GPU experiment

The submitted experiment is complete; new inference is optional. It requires the full source-image release and pinned model snapshots. CPU verification above is sufficient to inspect and reproduce the saved numerical evidence.

Use Python 3.11 and the original inference dependencies in a separate environment:

```bash
python3.11 -m venv .venv-week3
.venv-week3/bin/python -m pip install -r requirements-inference.txt
.venv-week3/bin/python -m pip check
```

The archived environment used PyTorch 2.6.0 with CUDA 12.4, Transformers 4.51.3, Accelerate 1.6.0, NumPy 1.26.4 and Pillow 11.2.1. The job needs a CUDA-capable installation and a compatible driver. The provided Slurm file requests one A100, two CPUs, 48 GB system RAM and 12 hours on Palmetto's `work1` partition, matching the archived run configuration. Allocation names are site-specific.

Initialize a new run. Replace `/absolute/path/to/figlib_full315` with your data location. For a new download, this may be a new directory.

```bash
.venv-week3/bin/python scripts/run_week3.py init \
  --output run_outputs/rerun \
  --data-root /absolute/path/to/figlib_full315
```

The generated configuration is `run_outputs/rerun/config.json`. It points to the original frozen manifest and reference evidence inside this `Week3` folder and uses the selected external dataset location. It does not rewrite original evidence paths.

If the full release is absent, run the archived downloader from a network-enabled host:

```bash
.venv-week3/bin/python scripts/run_week3.py download \
  --config run_outputs/rerun/config.json
```

The dataset root must contain `metadata.json` produced by the pinned downloader and `images/SEQUENCE/FRAME` files for the original 315-sequence release. Existing full-release data prepared by the original pipeline can be used directly. Preparation checks the metadata identity, image counts, hashes, dimensions, fixed event assignments and retained cohort.

Cache the exact model revisions from a network-enabled host:

```bash
.venv-week3/bin/python scripts/run_week3.py prefetch \
  --config run_outputs/rerun/config.json
```

| Model | Pinned revision |
|---|---|
| Qwen/Qwen2.5-VL-3B-Instruct | `66285546d2b821cf421d4f5eb2576359d3770cd3` |
| Qwen/Qwen2.5-VL-7B-Instruct | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |

Set `HF_HOME` before `init` to use an existing shared model cache. Otherwise it defaults to `.cache/huggingface` in this `Week3` folder. GPU actions use offline mode after prefetch.

Prepare the new data metadata and temporal pairs:

```bash
.venv-week3/bin/python scripts/run_week3.py prepare \
  --config run_outputs/rerun/config.json
```

This reuses the delivered reviewed assignments for the included 298 sequences, keeps the same 17 explicit exclusions, and leaves all 500 targets intact. It rechecks source-image hashes and leakage for the included cohort. It does not declare the unresolved 17 sequences reviewed. The full315 requirement remains incomplete.

## 4. Stage A, selection, Stage B and reports

Submit from the `Week3` directory so Slurm can find `.venv-week3` and `scripts/`. Pass an absolute configuration path:

```bash
sbatch scripts/run_a100.sh stage_a 3b "$PWD/run_outputs/rerun/config.json"
sbatch scripts/run_a100.sh stage_a 7b "$PWD/run_outputs/rerun/config.json"
```

Wait for both jobs to complete successfully. Stage A runs both controls and all three temporal formats at k = 3. Then select one format for each model on CPU:

```bash
.venv-week3/bin/python scripts/run_week3.py select \
  --config run_outputs/rerun/config.json
```

Submit the two Stage B jobs:

```bash
sbatch scripts/run_a100.sh stage_b 3b "$PWD/run_outputs/rerun/config.json"
sbatch scripts/run_a100.sh stage_b 7b "$PWD/run_outputs/rerun/config.json"
```

Wait for both to complete, then generate reports on CPU. Source images are needed to regenerate the qualitative examples.

```bash
.venv-week3/bin/python scripts/run_week3.py report \
  --config run_outputs/rerun/config.json
```

New results stay under `run_outputs/rerun/`. Slurm stdout/stderr are `wildfire-rerun-JOBID.out` and `.err` in the submission directory. `status` reads the new preparation, selection and report markers:

```bash
.venv-week3/bin/python scripts/run_week3.py status \
  --config run_outputs/rerun/config.json
```

Completed condition outputs are reused when resuming the same stage with the same configuration. Do not change prompts, code, model revisions or prepared data between segments of one run. Initialize another output directory for a changed experiment. Do not run two jobs writing the same model/stage directory simultaneously.

## 5. Baseline and LoRA evidence

Both original temperature-0.5 baseline runs and both temperature-0 greedy runs are included, with raw predictions and configurations. The report uses those archived references. To optionally repeat a greedy baseline into the new run's `runs_baseline_t0/` directory:

```bash
sbatch scripts/run_a100.sh baseline_t0 3b "$PWD/run_outputs/rerun/config.json"
sbatch scripts/run_a100.sh baseline_t0 7b "$PWD/run_outputs/rerun/config.json"
```

These repeat outputs are separate. The generated configuration's `greedy_runs` continues to point to the original archived reference; it does not silently replace that reference with a repeat run.

The completed ten-step dummy LoRA status/configuration/trainer evidence is under `results/week3_a100/evidence/lora/`. Training code is included in `code/week3/llama_smoke.py`, with CLI support in `code/week3/cli.py`. Its separate LLaMA-Factory 0.9.3 environment required the documented PyArrow fix: NumPy 1.26.4, PyArrow 19.0.1 and Datasets 3.6.0. The dummy adapter was not used for scientific inference, and adapter weights are not part of this repository export. The new temporal launcher does not rerun or revalidate that training check.

## 6. Validation of this repository package

The report edit removes only the personal name from the subtitle and author metadata. The report remains 14 pages; pages 2–14 render identically to the prior version.

The saved-output audit was run against this expanded package. The portable launcher's initialization and help paths, shell syntax, archived source identity, relative documentation links, and ZIP integrity were checked. The newly added path wrapper has not executed a fresh GPU experiment in this packaging environment. Actual completed GPU evidence is the unchanged archived experiment; new GPU execution still requires the cluster, data and model cache.
