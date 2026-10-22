# October 22 recovery validation update

The original manifests, predictions, prompts, run configurations, and completion records have now been recovered. See [RUN_ARTIFACTS.md](RUN_ARTIFACTS.md) and [the recovery verification record](../evidence/recovered_artifacts_verification.json). The original validation notes below describe the October 13 package and its then-missing artifacts. Four additional portability tests cover the optional metadata-only evaluator.

# Packaging and validation record

The completed inference experiment ran on Palmetto. Packaging did not rerun GPU
inference or alter its model responses.

## Checks completed

- The uploaded launcher matches the packaged `wildfire_one_cell.py`.
- The embedded source hashes to bundle ID `693683369ce387af`, the ID printed in
  the completed cluster logs. The readable modules and original test file match
  that bundle exactly.
- All 17 existing CPU tests passed using local Python 3.12 and Transformers
  4.51.3 configuration code. The recorded GPU jobs used Python 3.11.5.
- All 13 Python source files compile. All three shell scripts pass `bash -n`.
  The notebook contains one executable Python cell, which also compiles.
- All 28 aggregate result rows reconcile with the 2,000 per-image metric rows.
  There are 500 unique image IDs from 21 event groups. The classification
  columns are identical across each model's two localization conditions.
- The installed reviewed map contains 145 rows and 71 groups and agrees with
  the group assignments of all 500 scored images.
- The added export helper was checked with temporary fixtures for complete
  and incomplete inputs, refusal to overwrite an export, preservation of source
  files, and exclusion of dataset images, weights and virtual environments.
- The Word document was rendered and all eight pages were visually inspected
  for clipped text, split tables and accidental blank pages.

## Limits

The included tests and metric checks do not independently validate image labels,
physical incident identities or the truth of a model response. Raw predictions,
the original frozen manifest, baseline run configurations and environment
snapshots must still be exported from the cluster. See `PROVENANCE.json` and the
README for the exact missing artifacts and the export command.

The PyroNear inventory is a structural audit. Its unresolved class, coordinate
and source-grouping issues must be addressed before independent model testing.
No PyroNear inference, fine-tuning or completed LLaMA-Factory installation is
claimed by this package.
