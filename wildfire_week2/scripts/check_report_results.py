#!/usr/bin/env python3
"""Check supplied aggregate tables against per-image scores without a GPU."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

def boolean(value):
    if value not in ('True', 'False'):
        raise ValueError(f'Unexpected boolean: {value!r}')
    return value == 'True'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'results/baseline_native')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    with (a.results_dir / 'per_image_metrics.csv').open(newline='') as f:
        per = list(csv.DictReader(f))
    with (a.results_dir / 'results_by_size.csv').open(newline='') as f:
        agg = list(csv.DictReader(f))
    models = sorted({r['model'] for r in per})
    assert len(models) == 2 and len(per) == 2000 and len(agg) == 28
    keys = [(r['model'], r['prompt'], r['image_id']) for r in per]
    assert len(set(keys)) == len(keys), 'Duplicate per-image rows'
    by_image = {}
    for r in per:
        value = (r['event_id'], r['bin'], r['smoke'])
        assert r['image_id'] not in by_image or by_image[r['image_id']] == value
        by_image[r['image_id']] = value
    assert len(by_image) == 500 and len({v[0] for v in by_image.values()}) == 21
    for m in models:
        for prompt in ('smokebench', 'native'):
            rs = [r for r in per if r['model'] == m and r['prompt'] == prompt]
            assert {r['image_id'] for r in rs} == set(by_image)
            assert sum(boolean(r['smoke']) for r in rs) == 250
        c = {(r['prompt'], r['image_id']): r for r in per if r['model'] == m}
        for image_id in by_image:
            assert c['smokebench', image_id]['classification_correct'] == c['native', image_id]['classification_correct']
    fields = {
        'classification_accuracy': 'classification_correct',
        'classification_strict_accuracy': 'classification_strict_correct',
        'classification_strict_invalid_rate': 'classification_strict_invalid',
        'classification_period_recovered_rate': 'classification_period_recovered',
        'bbox_presence_accuracy': 'box_presence_correct',
        'classification_invalid_rate': 'classification_invalid',
        'bbox_parse_invalid_rate': 'bbox_parse_invalid',
        'bbox_schema_noncompliant_rate': 'bbox_schema_noncompliant',
        'coordinate_clipped_rate': 'clipped',
    }
    seen = set()
    for summary in agg:
        key = (summary['model'], summary['prompt'], summary['bin'])
        assert key not in seen; seen.add(key)
        rs = [r for r in per if r['model'] == key[0] and r['prompt'] == key[1]
              and (key[2] == 'Overall' or r['bin'] == key[2])]
        assert int(summary['n']) == len(rs)
        assert int(summary['n_smoke']) == sum(boolean(r['smoke']) for r in rs)
        assert int(summary['n_bbox_scored']) == sum(r['iou'] != '' for r in rs)
        for field, column in fields.items():
            actual = sum(boolean(r[column]) for r in rs) / len(rs)
            assert math.isclose(actual, float(summary[field]), abs_tol=1e-12), (key, field)
        for field, column in [('miou_positive', 'iou'), ('miou_positive_strict_schema', 'strict_schema_iou'),
                              ('negative_false_positive_rate_valid_outputs', 'negative_false_positive')]:
            values = [float(r[column]) for r in rs if r[column] != '']
            if values:
                assert math.isclose(sum(values) / len(values), float(summary[field]), abs_tol=1e-12), (key, field)
            else:
                assert summary[field] == ''
    result = {'status': 'passed', 'images': 500, 'held_out_groups': 21,
              'aggregate_rows_checked': len(agg), 'per_image_rows_checked': len(per), 'models': {}}
    for m in models:
        rs = [r for r in per if r['model'] == m and r['prompt'] == 'smokebench']
        counts = Counter(('TP' if boolean(r['classification_correct']) else 'FN') if boolean(r['smoke'])
                         else ('TN' if boolean(r['classification_correct']) else 'FP') for r in rs)
        result['models'][m] = {k: counts[k] for k in ('TP', 'FN', 'TN', 'FP')}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
