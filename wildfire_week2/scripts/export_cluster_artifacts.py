#!/usr/bin/env python3
"""Export small baseline artifacts from an existing project; never runs inference."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import zipfile

REQUIRED = [
    'manifests/figlib500.jsonl', 'manifests/figlib500.all_splits.jsonl',
    'manifests/figlib500.protocol.json', 'manifests/figlib.event_map.csv',
    'data/prompts/prompts.json',
    *[f'runs/baseline_native/{model}/{name}' for model in ('3b', '7b')
      for name in ('predictions.jsonl', 'run.json', 'completion.json')],
    'reports/baseline_native/results_by_size.csv',
    'reports/baseline_native/per_image_metrics.csv',
]
OPTIONAL = [
    'wildfire_one_cell.py', 'run_wildfire.sh', 'review_wildfire_events.py',
    'run_pyronear_report.sh', 'environment-installed.txt',
    'environment-llamafactory-installed.txt',
    'manifests/figlib.jsonl',
    'reports/baseline_native/paired_prompt_differences.csv',
    'reports/baseline_native/metric_definitions.json',
    'reports/baseline_native/results.md',
    'reports/figlib_data/data_report.json',
    'wildfire-17164124.out', 'wildfire-17164124.err',
    'wildfire-17164125.out', 'wildfire-17164125.err',
    'wildfire-17164126.out', 'wildfire-17164126.err',
    'wildfire-eval-17164127.out', 'wildfire-eval-17164127.err',
]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir', type=Path, required=True)
    p.add_argument('--output', type=Path,
                   default=Path('wildfire_cluster_artifacts_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.zip'))
    a = p.parse_args()
    root = a.project_dir.expanduser().resolve()
    if not root.is_dir():
        p.error(f'Project directory not found: {root}')
    out = a.output.expanduser().resolve()
    if out.exists():
        p.error(f'Refusing to overwrite {out}; choose a new --output path.')
    missing = [name for name in REQUIRED if not (root / name).is_file()]
    selected = [name for name in REQUIRED + OPTIONAL if (root / name).is_file()]
    code = root / '_wildfire_code' / '693683369ce387af'
    if code.is_dir():
        selected += [str(f.relative_to(root)) for f in code.rglob('*')
                     if f.is_file() and f.suffix in ('.py', '.txt') and '__pycache__' not in f.parts]
    selected = sorted(set(selected))
    oversized = [name for name in selected if (root / name).stat().st_size > 100 * 1024**2]
    if oversized:
        p.error('Unexpected files over 100 MiB: ' + ', '.join(oversized))
    out.parent.mkdir(parents=True, exist_ok=True)
    checksums = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in selected}
    inventory = {'source_project': str(root), 'exported_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                 'status': 'complete_required_set' if not missing else 'missing_required_files',
                 'missing_required': missing, 'sha256': checksums,
                 'scope': 'Baseline metadata, raw responses, reviewed mapping and code only; no images, model weights, caches or virtual environments.'}
    # Exclusive creation protects earlier exports, including under simultaneous calls.
    with zipfile.ZipFile(out, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name in selected:
            z.write(root / name, 'wildfire_cluster_artifacts/' + name)
        z.writestr('wildfire_cluster_artifacts/EXPORT_INVENTORY.json', json.dumps(inventory, indent=2) + '\n')
    print(f'Created: {out}')
    print(f'Exported {len(selected)} files. No source files were changed.')
    if missing:
        print('Missing required artifacts:')
        for name in missing:
            print('  ' + name)
        raise SystemExit(2)

if __name__ == '__main__':
    main()
