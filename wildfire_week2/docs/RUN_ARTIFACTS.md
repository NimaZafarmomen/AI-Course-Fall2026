# Original Week 2 run artifacts

Recovered from Nima's Palmetto project on **October 22, 2026**, from
`wildfire_run_artifacts_20261022_114141.zip`. The original experiment ran on
October 13 in `/home/nzafarm/results2/AgenticAI`.

The repository now contains the original frozen sample and saved model responses.
The original Week 2 ZIP and Word reports describe the earlier packaging state;
their statements that these artifacts were missing are historical.

## Where are the files?

Paths below are relative to `wildfire_week2/`.

| File or directory | Purpose |
| --- | --- |
| [`manifests/figlib500.jsonl`](../manifests/figlib500.jsonl) | Original frozen 500-image evaluation manifest, with image paths, dimensions, ground-truth boxes, split metadata, and image hashes |
| [`manifests/figlib500.all_splits.jsonl`](../manifests/figlib500.all_splits.jsonl) | 11,428 imported frames with event-group split assignments |
| [`manifests/figlib500.protocol.json`](../manifests/figlib500.protocol.json) | Sampling settings, group counts, and source/sample/event-map hashes |
| [`manifests/`](../manifests/) | Original import manifest, reviewed/installed event maps, bounding-box audit, and skipped-frame inventory |
| [`runs/baseline_native/3b/predictions.jsonl`](../runs/baseline_native/3b/predictions.jsonl) | 1,500 original 3B responses, including raw text and parsed outputs |
| [`runs/baseline_native/7b/predictions.jsonl`](../runs/baseline_native/7b/predictions.jsonl) | 1,500 original 7B responses, including raw text and parsed outputs |
| `runs/baseline_native/{3b,7b}/run.json` and `completion.json` | Original model revisions, prompts, decoding settings, manifest hash, response counts, and available environment metadata |
| `runs/baseline_native/smoke_test_{3b,7b}/` | Separate five-image preliminary runs; excluded from the 500-image baseline scoring command |
| [`data/prompts/prompts.json`](../data/prompts/prompts.json) | Original prompt file, identical to the earlier verified reference |
| [`reports/baseline_native/`](../reports/baseline_native/) | Five original exported report files; metric CSVs match the earlier copies in `results/baseline_native/` |
| [`evidence/recovered_artifacts_verification.json`](../evidence/recovered_artifacts_verification.json) | Recorded integrity, parsing, and scoring audit |

All **26 recovered text artifacts** are preserved byte-for-byte. The source
archive also contained a downloaded paper PDF, preview JPEGs, notebook
checkpoints, lock files, and an older event-map backup. Those supplementary or
transient files are not part of this repository import. Dataset images and model
weights remain outside GitHub. Complete installed-package snapshots were not in
the recovered archive; `run.json` contains only the recorded environment fields.

## Recompute saved scores on your own computer

From the repository root:

```bash
cd wildfire_week2
python3 -m wildfire.evaluate --metadata-only \
  --manifest manifests/figlib500.jsonl \
  --runs runs/baseline_native/3b runs/baseline_native/7b \
  --out reports/recomputed
```

This requires only Python's standard library. It scores the stored parsed
predictions against frozen annotations and writes new reports under
`reports/recomputed/`, leaving the original reports untouched. It requires no
GPU, model weights, image downloads, or new inference.

`--metadata-only` skips image-file existence checks. Manifest structure and box
bounds, the exact manifest hash, selected IDs and order, response completeness,
configuration IDs, and controlled settings are still checked. This command does
not verify image pixels or regenerate model responses. Without the flag, the
evaluator retains its original image-file existence requirement.

The flag was added on October 22 to the readable `wildfire/evaluate.py`; scoring
formulas are unchanged. Use the direct module command above. The preserved
one-cell launcher and notebook embed the original evaluator and do not expose
this new flag.

## Why are there home and scratch paths?

The original run project was `/home/nzafarm/results2/AgenticAI`. The frozen
manifest records original image paths under
`/scratch/nzafarm/wildfire_bulk/data/figlib/images/`. These are Palmetto filesystem
locations, not missing GitHub folders. They are retained because the run records
contain the exact manifest hash:

```text
f6195b9519721cfc4aca5b11adb5797bd78ada63bb29ab277eab7ebd21c19ef6
```

Do not rewrite the original manifest paths to evaluate saved results; use
`--metadata-only`. New inference elsewhere requires the images and a separate
manifest copy with correct local paths, plus a new run directory. Changing paths
changes the manifest hash, so that copy cannot replace the original manifest for
these saved runs.

The launcher also has an older example default,
`/home/nzafarm/results2/WildfireBaseline`. Override it explicitly for launcher
actions, for example from your prepared project directory:

```bash
python3 wildfire_one_cell.py --project-dir "$PWD" --action status
```

Set `PROJECT_DIR` in the notebook before execution. For new PyroNear inventory
work, `WILDFIRE_PROJECT_DIR="$PWD" bash run_pyronear_report.sh` overrides that
script's cluster default; this action can download data and is unnecessary for
saved-result verification. The original embedded code is retained for provenance
and resuming the original experiment with its original code/configuration hash.
Do not run preparation or freeze actions over the original completed experiment.

## Verification completed

- The frozen sample contains 500 unique images: 250 positives and 250 negatives,
  spanning 21 held-out groups and 43 sequences. Its IDs and labels match the
  previously published per-image results.
- Each full model run has 1,500 unique responses, with 500 for each task.
  Manifest, configuration, generation-setting, and original module-code hashes
  match; completion records and original prompts agree.
- All 3,000 raw responses were reparsed and bounding boxes rescaled using the
  original parsing rules. No differences from recorded parsed fields were found.
- All 2,000 per-image score rows reproduce byte-for-byte. The 28 aggregate rows
  and 12 paired comparisons agree within `1e-12`; the largest observed difference
  was `8.33e-17`, in floating-point final digits. Original report bytes are kept.
- All 11,428 split records have disjoint event groups: 43 train, 7 validation,
  and 21 test groups.

The audit used Python 3.12; the original cluster run used Python 3.11. No source
image pixels or image-file hashes were rechecked, and no GPU inference was run.
The code-hash check refers to the original package modules before the optional
metadata-only evaluator update.

From `wildfire_week2/`, verify current repository files:

```bash
sha256sum -c SHA256SUMS.txt
# macOS alternative:
shasum -a 256 -c SHA256SUMS.txt
```

`SHA256SUMS.txt` covers the current extracted project, including the recovered
artifacts and compressed PyroNear inventory. The old checksum list is retained
as `docs/ORIGINAL_PACKAGE_SHA256SUMS.txt` and applies only to the original code ZIP.
