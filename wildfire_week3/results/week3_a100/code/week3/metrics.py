"""Saved-output scoring, event-cluster intervals, and auditable Week 3 reports.

No images are needed to score saved records. Original manifest bytes are never
rewritten. Source image pixels are used only by qualitative example rendering.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from wildfire.common import (BIN_NAMES, digest, parse_boxes, read_jsonl, region_iou,
                             rescale_boxes, sha256_file, smoke_bin, validate_manifest,
                             write_csv, write_json)

FORMATS = ('two_image', 'composite', 'overlay')
CONTROLS = ('single', 'same_twice')
METRICS = ('accuracy', 'smoke_recall', 'false_alarm_rate', 'false_alarm_or_invalid_rate',
           'miou', 'localization_hit_rate', 'iou_hit_rate', 'centre_hit_rate',
           'classification_invalid_rate', 'bbox_invalid_rate')
TIME_BINS = ('Pre-plume (<0)', '0–5', '5–10', '10–20', '20+', 'Unknown')
SELECTION_RULE = 'Highest positive mIoU on the shared k=3 cohort; ties: lower false-alarm-or-invalid rate, then higher recall, then format name.'
SELECTION_SCOPE = 'Exploratory choice on the frozen test set; subsequent k sweeps are descriptive, not unbiased final confirmation.'


def _paths(cfg):
    return Path(cfg['project_dir']), Path(cfg['week3_dir'])


def _write_jsonl(path, rows):
    from wildfire.common import write_jsonl
    write_jsonl(path, rows)


def is_nonwildfire(row):
    if 'nonwildfire' in row:
        return bool(row['nonwildfire'])
    text = str(row.get('sequence_id', row.get('image_id', '')))
    return bool(re.search(r'(?:^|[_/\-])(?:house|VEGMGMT)(?:[_/\-]|$)', text, re.I))


def time_bin(minutes):
    if minutes is None:
        return 'Unknown'
    value = float(minutes)
    if not math.isfinite(value):
        return 'Unknown'
    if value < 0:
        return 'Pre-plume (<0)'
    if value < 5:
        return '0–5'
    if value < 10:
        return '5–10'
    if value < 20:
        return '10–20'
    return '20+'


def _official_rows(cfg, prepared=False):
    path = Path(cfg['manifest'])
    observed = sha256_file(path)
    expected = cfg.get('expected_manifest_sha256')
    if expected and observed != expected:
        raise ValueError('Official frozen manifest hash changed; use the original Week 2 manifest.')
    rows = read_jsonl(path)
    validate_manifest(rows, check_files=False)
    if len(rows) != int(cfg.get('n_images', cfg.get('expected_test_images', 500))):
        raise ValueError('Frozen sample size does not match the declared official sample.')
    if any(r.get('split') != 'test' for r in rows):
        raise ValueError('Official sample contains a non-test record.')
    _, work = _paths(cfg)
    if prepared:
        from week3.data import load_current
        enriched = load_current(cfg)
        if [r['image_id'] for r in enriched] != [r['image_id'] for r in rows]:
            raise ValueError('Prepared current-frame IDs/order differ from frozen sample.')
        for old, new in zip(rows, enriched):
            for key in ('event_id', 'sequence_id', 'smoke', 'boxes', 'width', 'height'):
                if old[key] != new[key]:
                    raise ValueError('Prepared current-frame labels changed: ' + old['image_id'])
        rows = enriched
    return rows, observed


def _valid_boxes(boxes, width, height):
    if not isinstance(boxes, list):
        return False
    for box in boxes:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return False
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in box):
            return False
        if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            return False
    return True


def score_record(gt, prediction):
    """One row per current image. Invalid labels are never true negatives."""
    label = prediction.get('smoke_prediction')
    if type(label) is not bool:
        label = None
    valid = prediction.get('parse_status') == 'ok'
    boxes = prediction.get('boxes_original_pixels', []) if valid else []
    valid = valid and _valid_boxes(boxes, gt['width'], gt['height'])
    boxes = boxes if valid else []
    positive = bool(gt['smoke']) and gt.get('bbox_status') == 'annotated'
    iou = region_iou(boxes, gt['boxes']) if positive else None
    centre_hit = None
    if positive:
        centre_hit = any(g[0] <= (p[0] + p[2]) / 2 <= g[2] and
                         g[1] <= (p[1] + p[3]) / 2 <= g[3]
                         for p in boxes for g in gt['boxes'])
    iou_hit = iou >= 0.1 if positive else None
    hit = bool(iou_hit or centre_hit) if positive else None
    negative = not gt['smoke']
    return {'image_id': gt['image_id'], 'event_id': gt['event_id'],
            'sequence_id': gt['sequence_id'], 'smoke': gt['smoke'],
            'nonwildfire': is_nonwildfire(gt), 'size_bin': smoke_bin(gt),
            'minutes_since_visible_plume': gt.get('minutes_since_visible_plume'),
            'time_bin': time_bin(gt.get('minutes_since_visible_plume')),
            'smoke_prediction': label,
            'classification_correct': label is not None and label == gt['smoke'],
            'true_positive': bool(gt['smoke'] and label is True),
            'false_alarm': bool(negative and label is True),
            'negative_invalid': bool(negative and label is None),
            'classification_invalid': label is None, 'bbox_invalid': not valid,
            'schema_noncompliant': not prediction.get('schema_compliant', False),
            'iou': iou, 'localization_hit': hit, 'iou_hit': iou_hit,
            'centre_hit': centre_hit,
            'decision_box_disagreement': label is not None and valid and label != bool(boxes)}


def _contributions(row):
    positive = int(row['smoke']); negative = 1 - positive
    annotated = int(row['iou'] is not None)
    return ((int(row['classification_correct']), 1),
            (int(row['true_positive']), positive),
            (int(row['false_alarm']), negative),
            (int(row['false_alarm'] or row['negative_invalid']), negative),
            (row['iou'] or 0.0, annotated),
            (int(bool(row['localization_hit'])), annotated),
            (int(bool(row['iou_hit'])), annotated),
            (int(bool(row['centre_hit'])), annotated),
            (int(row['classification_invalid']), 1),
            (int(row['bbox_invalid']), 1))


def cluster_bootstrap_weights(n_groups, draws, seed):
    """Each row resamples n_groups event clusters, preserving multiplicity."""
    import numpy as np
    if n_groups <= 0 or draws <= 0:
        return np.zeros((0, n_groups), dtype=int)
    return np.random.default_rng(seed).multinomial(n_groups, [1 / n_groups] * n_groups, size=draws)


def summarize(rows, draws=2000, seed=42):
    import numpy as np
    rows = list(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['event_id']].append(row)
    groups = sorted(grouped)
    result = {'n': len(rows), 'n_events': len(groups),
              'n_smoke': sum(r['smoke'] for r in rows),
              'n_negatives': sum(not r['smoke'] for r in rows),
              'n_localized_positives': sum(r['iou'] is not None for r in rows),
              'false_alarm_count': sum(r['false_alarm'] for r in rows),
              'negative_invalid_count': sum(r['negative_invalid'] for r in rows),
              'bbox_invalid_count': sum(r['bbox_invalid'] for r in rows),
              'classification_invalid_count': sum(r['classification_invalid'] for r in rows),
              'schema_noncompliant_count': sum(r['schema_noncompliant'] for r in rows),
              'decision_box_disagreement_count': sum(r['decision_box_disagreement'] for r in rows),
              'bootstrap_draws': draws, 'bootstrap_unit': 'event_group',
              'ci_note': 'Fewer than two event groups; interval is not informative.' if len(groups) < 2 else ''}
    totals = np.zeros((len(groups), len(METRICS), 2), dtype=float)
    for i, group in enumerate(groups):
        for row in grouped[group]:
            totals[i] += np.asarray(_contributions(row), dtype=float)
    sums = totals.sum(axis=0)
    weights = cluster_bootstrap_weights(len(groups), draws, seed)
    boot = np.einsum('bg,gmk->bmk', weights, totals) if len(weights) else np.zeros((0, len(METRICS), 2))
    for j, name in enumerate(METRICS):
        result[name] = float(sums[j, 0] / sums[j, 1]) if sums[j, 1] else None
        valid = boot[:, j, 1] > 0
        values = boot[valid, j, 0] / boot[valid, j, 1]
        result[name + '_ci_valid_draws'] = int(valid.sum())
        if len(values):
            lo, hi = np.quantile(values, [0.025, 0.975])
            result[name + '_ci_low'], result[name + '_ci_high'] = float(lo), float(hi)
        else:
            result[name + '_ci_low'] = result[name + '_ci_high'] = None
    return result


def paired_differences(left, right, draws=2000, seed=42):
    """Paired event-cluster bootstrap; the same multiplicities weight both arms."""
    import numpy as np
    a = {r['image_id']: r for r in left}; b = {r['image_id']: r for r in right}
    if len(a) != len(left) or len(b) != len(right) or set(a) != set(b):
        raise ValueError('Paired comparison requires identical unique image IDs.')
    if any(a[k]['event_id'] != b[k]['event_id'] for k in a):
        raise ValueError('Paired comparison event IDs differ.')
    groups = sorted({r['event_id'] for r in left}); index = {g: i for i, g in enumerate(groups)}
    arrays = [np.zeros((len(groups), len(METRICS), 2), dtype=float) for _ in range(2)]
    for arm, table in enumerate((a, b)):
        for row in table.values():
            arrays[arm][index[row['event_id']]] += np.asarray(_contributions(row), dtype=float)
    weights = cluster_bootstrap_weights(len(groups), draws, seed)
    boots = [np.einsum('bg,gmk->bmk', weights, x) for x in arrays]
    sums = [x.sum(axis=0) for x in arrays]
    output = {'n': len(left), 'n_events': len(groups), 'bootstrap_draws': draws}
    for j, metric in enumerate(METRICS):
        observed = [s[j, 0] / s[j, 1] if s[j, 1] else None for s in sums]
        output[metric + '_delta'] = float(observed[0] - observed[1]) if all(x is not None for x in observed) else None
        valid = (boots[0][:, j, 1] > 0) & (boots[1][:, j, 1] > 0)
        delta = boots[0][valid, j, 0] / boots[0][valid, j, 1] - boots[1][valid, j, 0] / boots[1][valid, j, 1]
        output[metric + '_ci_valid_draws'] = int(valid.sum())
        if len(delta):
            lo, hi = np.quantile(delta, [0.025, 0.975]); output[metric + '_ci_low'], output[metric + '_ci_high'] = float(lo), float(hi)
        else:
            output[metric + '_ci_low'] = output[metric + '_ci_high'] = None
    return output


def _breakdowns(scored, context, cfg):
    out = []
    for population in ('all', 'without_nonwildfire'):
        population_rows = [r for r in scored if population == 'all' or not r['nonwildfire']]
        subsets = [('overall', 'Overall', population_rows)]
        for label in BIN_NAMES + ['No smoke', 'Outside paper range', 'Unannotated smoke']:
            subset = [r for r in population_rows if r['size_bin'] == label]
            if subset:
                subsets.append(('size', label, subset))
        for label in TIME_BINS:
            subset = [r for r in population_rows if r['time_bin'] == label]
            if subset:
                subsets.append(('minutes_since_visible_plume', label, subset))
        for dimension, label, subset in subsets:
            out.append(dict(context, population=population, breakdown=dimension, stratum=label,
                            **summarize(subset, int(cfg.get('bootstrap_draws', 2000)), int(cfg.get('seed', 42)))))
    return out


def _load_pairs(cfg):
    from week3.data import load_pairs
    rows = load_pairs(cfg)
    keys = [(r['image_id'], int(r['k'])) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate temporal pair records.')
    eligible = {int(k): {r['image_id'] for r in rows if int(r['k']) == int(k) and r['status'] in ('exact', 'substitute')}
                for k in cfg.get('ks', [1, 3, 5, 10])}
    return rows, eligible


def _run_specs(cfg):
    _, work = _paths(cfg)
    models = cfg.get('models', ['3b', '7b'])
    specs = []
    for model in models:
        for condition in FORMATS + CONTROLS:
            k = 0 if condition in CONTROLS else 3
            specs.append({'model': model, 'condition': condition, 'k': k,
                          'path': str(work / 'runs' / model / condition / ('k' + str(k)))})
    selected = work / 'selection.json'
    if selected.exists():
        selection = json.loads(selected.read_text())
        best = selection.get('best_formats', {})
        for model, condition in best.items():
            for k in cfg.get('ks', [1, 3, 5, 10]):
                if int(k) != 3:
                    specs.append({'model': model, 'condition': condition, 'k': int(k),
                                  'path': str(work / 'runs' / model / condition / ('k' + str(k)))})
    return specs


def _load_temporal_run(spec, expected_ids, manifest_hash, data_provenance):
    path = Path(spec['path'])
    required = ['predictions.jsonl', 'run.json', 'completion.json']
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        return None, 'missing files: ' + ', '.join(missing)
    meta = json.loads((path / 'run.json').read_text()); config = meta.get('config', {})
    if meta.get('config_id') != digest(config):
        raise ValueError('Run configuration digest mismatch: ' + str(path))
    if config.get('data_provenance') != data_provenance:
        raise ValueError('Prepared data provenance changed since inference: ' + str(path))
    for key in ('model', 'condition', 'k'):
        if config.get(key) != spec[key]:
            raise ValueError('Run specification mismatch for ' + key + ': ' + str(path))
    if config.get('manifest_sha256') != manifest_hash:
        raise ValueError('Manifest hash mismatch in ' + str(path))
    if config.get('selected_ids') != list(expected_ids):
        raise ValueError('Selected image IDs/order mismatch in ' + str(path))
    if float(config.get('temperature', -1)) != 0:
        raise ValueError('Week 3 comparisons require greedy temperature=0: ' + str(path))
    pred = read_jsonl(path / 'predictions.jsonl'); ids = [p['image_id'] for p in pred]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate predictions: ' + str(path))
    if set(ids) - set(expected_ids):
        raise ValueError('Unexpected image predictions: ' + str(path))
    if set(ids) != set(expected_ids):
        return None, f'incomplete inference: {len(ids)}/{len(expected_ids)} responses'
    if any(p.get('config_id') != meta.get('config_id') for p in pred):
        raise ValueError('Mixed response configuration IDs: ' + str(path))
    if any(any(p.get(k) != spec[k] for k in ('model', 'condition', 'k')) for p in pred):
        raise ValueError('Response model/condition/lag mismatch: ' + str(path))
    completion = json.loads((path / 'completion.json').read_text())
    if completion.get('config_id') != meta.get('config_id'):
        raise ValueError('Completion configuration ID mismatch: ' + str(path))
    for key in ('responses', 'images'):
        if completion.get(key) != len(expected_ids):
            raise ValueError('Completion count mismatch: ' + str(path))
    return {'predictions': {p['image_id']: p for p in pred}, 'config': config,
            'config_id': meta['config_id'], 'path': str(path)}, None


def evaluate(cfg, run_specs=None):
    """Write available complete results plus explicit missing-run status.

    Step A uses the same eligible k=3 images for every arm. Controls also receive
    a separately labelled full-frozen-cohort table. Step B reports both per-k
    coverage and the intersection of eligible samples across all requested k.
    """
    _, work = _paths(cfg); out = work / 'reports'; out.mkdir(parents=True, exist_ok=True)
    rows, manifest_hash = _official_rows(cfg, prepared=True)
    pair_rows, eligible = _load_pairs(cfg)
    data_provenance = {name: sha256_file(work / 'metadata' / name) for name in
                       ('current_frames.jsonl', 'pairs.jsonl', 'event_map_full315.csv')}
    official_ids = [r['image_id'] for r in rows]; official_set = set(official_ids)
    for k in cfg.get('ks', [1, 3, 5, 10]):
        k_rows = [r for r in pair_rows if int(r['k']) == int(k)]
        if {r['image_id'] for r in k_rows} != official_set:
            raise ValueError('Pair index must explicitly record every frozen image, including skips, at k=' + str(k))
        if any(r.get('status') not in ('exact', 'substitute', 'skip') for r in k_rows):
            raise ValueError('Unexpected temporal-pair status at k=' + str(k))
    for k, ids in eligible.items():
        if not ids <= official_set:
            raise ValueError('Temporal pair index contains images outside official test sample.')
    specs = list(run_specs) if run_specs is not None else _run_specs(cfg)
    loaded, status_rows, summary, per_image = {}, [], [], []
    for spec in specs:
        model, condition, k = str(spec['model']), spec['condition'], int(spec['k'])
        key = (model, condition, k)
        expected = official_set if condition in CONTROLS else eligible.get(k, set())
        expected_ids = [x for x in official_ids if x in expected]
        if not expected_ids:
            status_rows.append(dict(model=model, condition=condition, k=k, status='no_eligible_images', reason='No temporal pairs available.', expected=0))
            continue
        entry, error = _load_temporal_run(spec, expected_ids, manifest_hash, data_provenance)
        status_rows.append(dict(model=model, condition=condition, k=k,
                                status='incomplete' if error else 'complete', reason=error or '', expected=len(expected_ids)))
        if error:
            continue
        scored = [score_record(gt, entry['predictions'][gt['image_id']]) for gt in rows if gt['image_id'] in expected]
        entry['scored'] = scored; loaded[key] = entry
        per_image += [dict(r, model=model, condition=condition, k=k) for r in scored]
    # These fields should be held fixed for all own temporal conditions.
    signatures = []
    for key, entry in loaded.items():
        c = entry['config']
        signatures.append(tuple(c.get(k) for k in ('manifest_sha256', 'temperature', 'min_pixels', 'max_pixels', 'repetition_penalty', 'max_new_tokens')))
    if signatures and any(s != signatures[0] for s in signatures[1:]):
        raise ValueError('Loaded Week 3 runs differ in controlled inference settings.')
    models = list(cfg.get('models', ['3b', '7b'])); common3 = eligible.get(3, set())
    required_a = [(m, c, 0 if c in CONTROLS else 3) for m in models for c in FORMATS + CONTROLS]
    a_complete = all(k in loaded for k in required_a) and bool(common3)
    for key, entry in loaded.items():
        model, condition, k = key
        if k == 3 or condition in CONTROLS:
            subset = [r for r in entry['scored'] if r['image_id'] in common3]
            summary += _breakdowns(subset, {'stage': 'A', 'cohort': 'matched_k3', 'model': model, 'condition': condition, 'k': 3}, cfg)
        if condition in CONTROLS:
            summary += _breakdowns(entry['scored'], {'stage': 'control', 'cohort': 'full_frozen', 'model': model, 'condition': condition, 'k': 0}, cfg)
    selection_path = work / 'selection.json'
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else None
    b_complete = False
    if selection:
        if selection.get('manifest_sha256') != manifest_hash:
            raise ValueError('Format selection refers to a different frozen manifest.')
        if selection.get('data_provenance') != data_provenance:
            raise ValueError('Prepared metadata changed since Step A format selection.')
        ks = [int(k) for k in cfg.get('ks', [1, 3, 5, 10])]
        intersection = set.intersection(*(eligible.get(k, set()) for k in ks)) if ks else set()
        required_b = [(m, selection['best_formats'][m], k) for m in models for k in ks]
        b_complete = all(key in loaded for key in required_b)
        for key in required_b:
            if key not in loaded:
                continue
            m, c, k = key
            for cohort, ids in [('available_at_k', eligible[k]), ('matched_all_k', intersection)]:
                subset = [r for r in loaded[key]['scored'] if r['image_id'] in ids]
                summary += _breakdowns(subset, {'stage': 'B', 'cohort': cohort, 'model': m, 'condition': c, 'k': k}, cfg)
    paired = []
    for model in models:
        comparisons = [(c, 'single') for c in FORMATS + ('same_twice',)] + [(c, 'same_twice') for c in FORMATS]
        for left, right in comparisons:
            lk = (model, left, 0 if left in CONTROLS else 3); rk = (model, right, 0)
            if lk not in loaded or rk not in loaded:
                continue
            for population in ('all', 'without_nonwildfire'):
                ids = {r['image_id'] for r in rows if r['image_id'] in common3 and (population == 'all' or not is_nonwildfire(r))}
                a = [r for r in loaded[lk]['scored'] if r['image_id'] in ids]
                b = [r for r in loaded[rk]['scored'] if r['image_id'] in ids]
                paired.append(dict(model=model, left=left, right=right, population=population, cohort='matched_k3',
                                   **paired_differences(a, b, int(cfg.get('bootstrap_draws', 2000)), int(cfg.get('seed', 42)))))
    write_csv(out / 'temporal_comparison.csv', summary)
    write_csv(out / 'temporal_per_image.csv', per_image)
    write_csv(out / 'paired_differences.csv', paired)
    write_csv(out / 'run_status.csv', status_rows)
    write_json(out / 'evaluation_status.json', {'status': 'complete' if a_complete and b_complete else 'incomplete',
               'step_a_complete': a_complete, 'step_b_complete': b_complete, 'runs': status_rows,
               'manifest_sha256': manifest_hash, 'official_images': len(rows),
               'nonwildfire_images': sum(is_nonwildfire(r) for r in rows),
               'eligible_by_k': {str(k): len(v) for k, v in eligible.items()},
               'source_pixels_verified_by_evaluation': False,
               'note': 'Pair unavailability and incomplete inference are different; only the former is an eligible cohort exclusion.'})
    _render_report(out, summary, paired, status_rows, a_complete, b_complete)
    return {'status': 'complete' if a_complete and b_complete else 'incomplete',
            'step_a_complete': a_complete, 'step_b_complete': b_complete,
            'summary_rows': summary, 'paired_rows': paired, 'run_status': status_rows,
            'output': str(out)}


def _fmt(x, digits=4):
    return '—' if x is None else f'{x:.{digits}f}'


def _render_report(out, summary, paired, status, a_complete, b_complete):
    lines = ['# Week 3 temporal comparison', '',
             f'Step A complete: **{a_complete}**. Step B complete: **{b_complete}**.', '',
             'All own comparisons use greedy decoding. Time bins are minutes since visible plume. '
             'CIs are 95% percentile intervals from resampling event groups with replacement, preserving all frames and cluster multiplicities.', '',
             'Main comparison rows use common eligible cohorts. Available-at-k rows are descriptive and may contain different images.', '',
             '| Stage/cohort | Population | Model | Condition | k | n | Recall [95% CI] | False alarms / negatives | mIoU [95% CI] | Hit rate [95% CI] |',
             '|---|---|---|---|---:|---:|---|---|---|---|']
    for r in summary:
        if r['breakdown'] != 'overall':
            continue
        interval = lambda k: f"{_fmt(r[k])} [{_fmt(r[k+'_ci_low'])}, {_fmt(r[k+'_ci_high'])}]"
        lines.append(f"| {r['stage']}/{r['cohort']} | {r['population']} | {r['model']} | {r['condition']} | {r['k']} | {r['n']} | {interval('smoke_recall')} | {r['false_alarm_count']} / {r['n_negatives']} | {interval('miou')} | {interval('localization_hit_rate')} |")
    lines += ['', 'Detailed size/time breakdowns and invalid-output rates are in `temporal_comparison.csv`; '
              'paired temporal-minus-control intervals are in `paired_differences.csv`.', '',
              'A localization hit means box-union IoU ≥ 0.1 OR at least one predicted box centre inside a ground-truth box. '
              'Invalid localization outputs score zero on annotated positives. Classification uses the separately parsed smoke decision. '
              'Invalid classification is counted incorrect; on negatives it is reported separately and included in `false_alarm_or_invalid_rate`, never called a correct rejection.', '',
              'Any incomplete runs are listed in `run_status.csv`. Missing model outputs are not treated as missing temporal references.', '']
    (out / 'comparison.md').write_text('\n'.join(lines), encoding='utf-8')


def select_best(cfg):
    """Freeze an exploratory Step A selection; never silently overwrite it."""
    result = evaluate(cfg)
    if not result['step_a_complete']:
        raise RuntimeError('Complete all Step A formats and controls on both models before selecting formats. See run_status.csv.')
    _, work = _paths(cfg); rows, manifest_hash = _official_rows(cfg)
    candidates = [r for r in result['summary_rows'] if r['stage'] == 'A' and r['cohort'] == 'matched_k3'
                  and r['population'] == 'all' and r['breakdown'] == 'overall' and r['condition'] in FORMATS]
    best = {}; source_rows = {}
    for model in cfg.get('models', ['3b', '7b']):
        options = [r for r in candidates if r['model'] == model]
        if len(options) != 3 or any(r['miou'] is None for r in options):
            raise RuntimeError('No complete annotated-positive comparison for ' + model)
        rank = lambda r: (-r['miou'], r['false_alarm_or_invalid_rate'] if r['false_alarm_or_invalid_rate'] is not None else 1,
                          -(r['smoke_recall'] if r['smoke_recall'] is not None else 0), r['condition'])
        chosen = sorted(options, key=rank)[0]
        best[model] = chosen['condition']; source_rows[model] = chosen
    selection = {'manifest_sha256': manifest_hash, 'best_formats': best, 'criterion': SELECTION_RULE,
                 'scope': SELECTION_SCOPE, 'selection_cohort': 'all frozen IDs with eligible k=3 reference',
                 'data_provenance': {name: sha256_file(work / 'metadata' / name) for name in
                                     ('current_frames.jsonl', 'pairs.jsonl', 'event_map_full315.csv')},
                 'source_rows': source_rows,
                 'source_table_sha256': sha256_file(work / 'reports/temporal_comparison.csv')}
    path = work / 'selection.json'
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get('best_formats') != best or existing.get('manifest_sha256') != manifest_hash:
            raise RuntimeError('Existing format selection differs. Preserve it and use a new Week 3 output directory for a new exploratory protocol.')
        return existing
    write_json(path, selection)
    return selection


def _old_run(cfg, model, run_root):
    path = Path(run_root) / model
    for name in ('run.json', 'predictions.jsonl', 'completion.json'):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    rows, manifest_hash = _official_rows(cfg); meta = json.loads((path / 'run.json').read_text()); config = meta['config']
    if config['manifest_sha256'] != manifest_hash or config['selected_ids'] != [r['image_id'] for r in rows]:
        raise ValueError('Original run frozen sample mismatch: ' + str(path))
    outputs = read_jsonl(path / 'predictions.jsonl'); pred = {(p['image_id'], p['task']): p for p in outputs}
    expected = {(r['image_id'], t) for r in rows for t in ('classification', 'smokebench', 'native')}
    if len(pred) != len(outputs) or set(pred) != expected:
        raise ValueError('Original baseline outputs incomplete/duplicate: ' + str(path))
    if any(p['config_id'] != meta['config_id'] for p in outputs):
        raise ValueError('Original baseline mixed configurations: ' + str(path))
    complete = json.loads((path / 'completion.json').read_text())
    if complete['config_id'] != meta['config_id'] or complete.get('responses') != len(expected):
        raise ValueError('Original baseline completion mismatch: ' + str(path))
    return rows, meta, pred


def baseline_report(cfg, run_root, label=None):
    """Both original box prompts, shared classification, with/without 35 frames."""
    _, work = _paths(cfg); label = label or Path(run_root).name
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', label):
        raise ValueError('Unsafe baseline report label.')
    out = work / 'reports' / label; summary = []; per_image = []; temperatures = {}
    for model in cfg.get('models', ['3b', '7b']):
        rows, meta, pred = _old_run(cfg, model, run_root)
        temperatures[model] = float(meta['config']['temperature'])
        if label in ('baseline_t05', 'baseline_t0') and temperatures[model] != (0.5 if label == 'baseline_t05' else 0):
            raise ValueError('Baseline label disagrees with recorded decoding temperature: ' + model)
        for prompt in ('smokebench', 'native'):
            scored = []
            for gt in rows:
                box = pred[(gt['image_id'], prompt)]
                record = dict(box, smoke_prediction=pred[(gt['image_id'], 'classification')].get('class_prediction'))
                scored.append(score_record(gt, record))
            summary += _breakdowns(scored, {'stage': 'baseline', 'cohort': 'full_frozen', 'model': model,
                                             'condition': prompt, 'k': 0, 'temperature': meta['config']['temperature']}, cfg)
            per_image += [dict(r, model=model, condition=prompt, temperature=meta['config']['temperature']) for r in scored]
    write_csv(out / 'comparison.csv', summary); write_csv(out / 'per_image.csv', per_image)
    write_json(out / 'scope.json', {'source_run_root': str(run_root), 'manifest_sha256': sha256_file(cfg['manifest']),
                                  'recorded_temperatures': temperatures,
                                  'classification_shared_across_box_prompts': True,
                                  'nonwildfire_images': sum(is_nonwildfire(r) for r in rows),
                                  'pixels_verified': False, 'inference_rerun': False})
    return {'status': 'complete', 'output': str(out), 'rows': summary}


def _clip(boxes, width, height):
    return rescale_boxes(boxes, width, height, width, height)[0]


def coordinate_gap(cfg):
    """Counterfactual coordinate bugs on saved SmokeBench replies, without inference."""
    project, work = _paths(cfg); run_root = Path(cfg.get('original_runs', project / 'runs/baseline_native'))
    per_image = []; summary = []
    for model in cfg.get('models', ['3b', '7b']):
        rows, meta, pred = _old_run(cfg, model, run_root)
        if float(meta['config']['temperature']) != 0.5:
            raise ValueError('SmokeBench gap diagnostic must use original temperature-0.5 saved responses.')
        for gt in rows:
            if not (gt['smoke'] and gt.get('bbox_status') == 'annotated'):
                continue
            p = pred[(gt['image_id'], 'smokebench')]
            boxes, status, compliant = parse_boxes(p['raw_response'], 'smokebench')
            boxes = boxes if status == 'ok' else []
            width, height = gt['width'], gt['height']; iw, ih = p['input_width'], p['input_height']
            if iw <= 0 or ih <= 0:
                raise ValueError('Invalid recorded processor dimensions.')
            variants = {
                'correct_mapping': [[b[0]*width/iw, b[1]*height/ih, b[2]*width/iw, b[3]*height/ih] for b in boxes],
                'mistake_normalized_0_1': [[b[0]*width, b[1]*height, b[2]*width, b[3]*height] for b in boxes],
                'mistake_normalized_0_1000': [[b[0]*width/1000, b[1]*height/1000, b[2]*width/1000, b[3]*height/1000] for b in boxes],
                'mistake_resized_not_mapped': boxes,
            }
            for variant, raw_boxes in variants.items():
                for clipping in ('unclipped', 'clipped'):
                    used = _clip(raw_boxes, width, height) if clipping == 'clipped' else raw_boxes
                    per_image.append({'model': model, 'image_id': gt['image_id'], 'event_id': gt['event_id'],
                                      'nonwildfire': is_nonwildfire(gt), 'variant': variant, 'clipping': clipping,
                                      'size_bin': smoke_bin(gt), 'time_bin': time_bin(gt.get('minutes_since_visible_plume')),
                                      'parse_status': status, 'iou': region_iou(used, gt['boxes']) or 0.0,
                                      'processor_width': iw, 'processor_height': ih, 'original_width': width, 'original_height': height})
    for model in cfg.get('models', ['3b', '7b']):
        for population in ('all', 'without_nonwildfire'):
            for variant in ('correct_mapping', 'mistake_normalized_0_1', 'mistake_normalized_0_1000', 'mistake_resized_not_mapped'):
                for clipping in ('unclipped', 'clipped'):
                    rows = [r for r in per_image if r['model'] == model and r['variant'] == variant and r['clipping'] == clipping
                            and (population == 'all' or not r['nonwildfire'])]
                    mean_iou = sum(r['iou'] for r in rows) / len(rows) if rows else None
                    summary.append({'model': model, 'population': population, 'variant': variant, 'clipping': clipping,
                                    'n_annotated_positives': len(rows), 'miou': mean_iou,
                                    'near_zero_threshold': 0.01, 'near_zero': mean_iou is not None and mean_iou <= 0.01})
    out = work / 'reports/smokebench_gap'; write_csv(out / 'coordinate_gap.csv', summary); write_csv(out / 'coordinate_gap_per_image.csv', per_image)
    lines = ['# Saved-response coordinate sensitivity', '',
             'Counterfactual scoring of the original temperature-0.5 SmokeBench-prompt replies. '
             'These are deliberately incorrect coordinate interpretations. A drop toward zero makes a hypothesis plausible; '
             'it does not establish which code or coordinate convention the SmokeBench authors used. '
             'No model was rerun. The near-zero threshold of 0.01 is a declared diagnostic convention.', '',
             '| Model | Population | Interpretation | Clipping | Positive n | mIoU |', '|---|---|---|---|---:|---:|']
    for r in summary:
        lines.append(f"| {r['model']} | {r['population']} | {r['variant']} | {r['clipping']} | {r['n_annotated_positives']} | {_fmt(r['miou'], 6)} |")
    (out / 'coordinate_gap.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(out / 'scope.json', {'status': 'complete', 'manifest_sha256': sha256_file(cfg['manifest']),
               'source_runs': str(run_root), 'near_zero_threshold': 0.01, 'cause_of_published_gap_established': False})
    return {'status': 'complete', 'output': str(out), 'rows': summary}


def qualitative_examples(cfg, n_success=5, n_failure=5):
    """Ten deterministically selected examples, full visible model text, and PNGs."""
    from PIL import Image, ImageDraw
    project, work = _paths(cfg); rows, manifest_hash = _official_rows(cfg, prepared=True); gt = {r['image_id']: r for r in rows}
    _, eligible = _load_pairs(cfg)
    provenance = {name: sha256_file(work / 'metadata' / name) for name in
                  ('current_frames.jsonl', 'pairs.jsonl', 'event_map_full315.csv')}
    selection = json.loads((work / 'selection.json').read_text())
    if selection.get('manifest_sha256') != manifest_hash or selection.get('data_provenance') != provenance:
        raise ValueError('Qualitative selection metadata no longer matches current prepared data.')
    candidates = []
    for model, condition in selection['best_formats'].items():
        run = work / 'runs' / model / condition / 'k3'
        spec = {'model': model, 'condition': condition, 'k': 3, 'path': str(run)}
        ids = [r['image_id'] for r in rows if r['image_id'] in eligible[3]]
        entry, error = _load_temporal_run(spec, ids, manifest_hash, provenance)
        if error:
            raise RuntimeError('Qualitative run incomplete: ' + error)
        for p in entry['predictions'].values():
            if p['image_id'] not in gt:
                raise ValueError('Qualitative example is outside frozen manifest.')
            score = score_record(gt[p['image_id']], p)
            # Require localized positives for successes; failures include missed/poorly
            # localized smoke, false alarms, and invalid negative decisions.
            success = score['smoke'] and score['true_positive'] and score['localization_hit']
            failure = (score['smoke'] and not (score['true_positive'] and score['localization_hit'])) or \
                      (not score['smoke'] and (score['false_alarm'] or score['classification_invalid']))
            if success or failure:
                candidates.append({'kind': 'success' if success else 'failure', 'model': model,
                                   'condition': condition, 'prediction': p, 'score': score, 'gt': gt[p['image_id']]})
    seen_images = set()
    def choose(kind, n):
        pool = sorted([x for x in candidates if x['kind'] == kind], key=lambda x: (x['model'], x['score']['event_id'], x['score']['image_id']))
        chosen = []; seen_event_model = set()
        # Round-robin model picks; first prefer distinct event/model combinations.
        models = sorted({x['model'] for x in pool})
        for diversity in (True, False):
            while len(chosen) < n:
                changed = False
                for model in models:
                    choices = [x for x in pool if x['model'] == model and x['score']['image_id'] not in seen_images
                               and (not diversity or (model, x['score']['event_id']) not in seen_event_model)]
                    if not choices:
                        continue
                    item = choices[0]; chosen.append(item); seen_images.add(item['score']['image_id']); seen_event_model.add((model, item['score']['event_id'])); changed = True
                    if len(chosen) == n:
                        break
                if not changed:
                    break
        return chosen
    selected = choose('success', n_success) + choose('failure', n_failure)
    out = work / 'reports/qualitative'; out.mkdir(parents=True, exist_ok=True)
    lines = ['# Qualitative examples', '',
             'Selection is deterministic and descriptive: successes are smoke positives with a correct smoke decision and localization hit; '
             'failures include missed/poorly localized smoke, false alarms, and invalid negative decisions. '
             'Models are alternated and event diversity preferred. These selected examples do not estimate a population success rate.', '']
    records = []; html_sections = []
    for index, item in enumerate(selected, 1):
        p, row, score = item['prediction'], item['gt'], item['score']
        now = Path(p.get('now_path') or row.get('resolved_image_path') or row['image_path'])
        if not now.is_file():
            raise FileNotFoundError('Qualitative images need local pixels: ' + str(now))
        image = Image.open(now).convert('RGB'); draw = ImageDraw.Draw(image)
        for box in row['boxes']:
            draw.rectangle(tuple(box), outline='lime', width=max(2, image.width // 500))
        if p.get('parse_status') == 'ok':
            for box in p.get('boxes_original_pixels', []):
                draw.rectangle(tuple(box), outline='red', width=max(2, image.width // 500))
        image.thumbnail((1100, 700)); now_panel = image
        before_path = p.get('before_path'); before_panel = None
        if before_path and Path(before_path).is_file():
            before_panel = Image.open(before_path).convert('RGB'); before_panel.thumbnail((1100, 700))
        width = now_panel.width + (before_panel.width if before_panel else 0)
        height = max(now_panel.height, before_panel.height if before_panel else 0) + 35
        panel = Image.new('RGB', (width, height), 'white'); d = ImageDraw.Draw(panel)
        x = 0
        if before_panel:
            panel.paste(before_panel, (0, 35)); d.text((8, 8), 'BEFORE', fill='black'); x = before_panel.width
        panel.paste(now_panel, (x, 35)); d.text((x + 8, 8), 'NOW: ground truth green; prediction red', fill='black')
        name = f'{index:02d}_{item["kind"]}_{item["model"]}.png'; panel.save(out / name)
        raw = p.get('raw_response', '')
        title = f'{index}. {item["kind"]}: {item["model"]}, {item["condition"]}'
        info = f"Image: {row['image_id']}; {row.get('minutes_since_visible_plume')} minutes since visible plume; IoU={_fmt(score['iou'])}; smoke decision={score['smoke_prediction']}."
        # Raw text in separate .txt files is byte-preserved as UTF-8; JSON escaping
        # in Markdown prevents model-generated backticks from closing a code block.
        text_name = name.replace('.png', '_full_response.txt'); (out / text_name).write_text(raw, encoding='utf-8')
        fence = '`' * max(3, max((len(x) for x in re.findall(r'`+', raw)), default=0) + 1)
        lines += [f'## {title}', '', info, '', f'![{item["kind"]}]({name})', '', f'Full visible model response: [{text_name}]({text_name})', '', fence + 'text', raw, fence, '']
        html_sections.append(f'<h2>{html.escape(title)}</h2><p>{html.escape(info)}</p><img style="max-width:100%" src="{name}"><pre style="white-space:pre-wrap">{html.escape(raw)}</pre>')
        records.append({'index': index, 'kind': item['kind'], 'model': item['model'], 'condition': item['condition'],
                        'image_id': row['image_id'], 'event_id': row['event_id'], 'iou': score['iou'],
                        'image_file': name, 'full_response_file': text_name})
    write_json(out / 'selection.json', {'requested_successes': n_success, 'requested_failures': n_failure,
               'actual_successes': sum(x['kind'] == 'success' for x in selected),
               'actual_failures': sum(x['kind'] == 'failure' for x in selected), 'examples': records})
    (out / 'examples.md').write_text('\n'.join(lines), encoding='utf-8')
    (out / 'examples.html').write_text('<!doctype html><meta charset="utf-8"><title>Week 3 examples</title><main>' + ''.join(html_sections) + '</main>', encoding='utf-8')
    return {'status': 'complete' if len(selected) == n_success + n_failure else 'insufficient_examples', 'output': str(out), 'examples': len(selected)}


def conclusion(cfg):
    """A data-derived paragraph, without attributing a cause the experiment cannot show."""
    _, work = _paths(cfg); path = work / 'reports/temporal_comparison.csv'
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    paired_path = work / 'reports/paired_differences.csv'
    with paired_path.open(newline='', encoding='utf-8') as stream:
        pairs = list(csv.DictReader(stream))
    selected = json.loads((work / 'selection.json').read_text())
    pieces = []
    for model, condition in selected['best_formats'].items():
        lookup = lambda c: next((r for r in rows if r['stage'] == 'A' and r['cohort'] == 'matched_k3'
                                 and r['population'] == 'all' and r['breakdown'] == 'overall'
                                 and r['model'] == model and r['condition'] == c), None)
        best, control = lookup(condition), lookup('single')
        if best is None or control is None:
            raise RuntimeError('Missing shared-cohort result for conclusion.')
        delta = float(best['miou']) - float(control['miou'])
        paired = next((r for r in pairs if r['model'] == model and r['left'] == condition
                       and r['right'] == 'single' and r['population'] == 'all'), None)
        ci = ''
        if paired and paired['miou_ci_low'] and paired['miou_ci_high']:
            lo, hi = float(paired['miou_ci_low']), float(paired['miou_ci_high'])
            interpretation = ('supports a gain over the prompt-matched single frame' if lo > 0 else
                              'supports a decrease from the prompt-matched single frame' if hi < 0 else
                              'includes zero, so a temporal benefit remains uncertain')
            ci = f' The paired mIoU difference CI [{lo:+.4f}, {hi:+.4f}] {interpretation}.'
        pieces.append(f"For Qwen2.5-VL-{model.upper()}, {condition.replace('_', ' ')} ranked highest among the three temporal formats at k=3 "
                      f"under the prespecified mIoU-first criterion, "
                      f"with mIoU {float(best['miou']):.4f} versus {float(control['miou']):.4f} for the prompt-matched single frame "
                      f"(difference {delta:+.4f}); smoke recall was {float(best['smoke_recall']):.1%} and false alarms were "
                      f"{best['false_alarm_count']}/{best['n_negatives']}." + ci)
        same = next((r for r in pairs if r['model'] == model and r['left'] == condition
                     and r['right'] == 'same_twice' and r['population'] == 'all'), None)
        if same and same['miou_delta']:
            pieces.append(f"Against NOW supplied twice, its mIoU difference was {float(same['miou_delta']):+.4f} "
                          f"(95% event-bootstrap CI [{float(same['miou_ci_low']):+.4f}, {float(same['miou_ci_high']):+.4f}]).")
        sweep = [r for r in rows if r['stage'] == 'B' and r['cohort'] == 'matched_all_k'
                 and r['model'] == model and r['population'] == 'all' and r['breakdown'] == 'overall' and r['miou']]
        expected_ks = {int(k) for k in cfg.get('ks', [1, 3, 5, 10])}
        if {int(r['k']) for r in sweep} == expected_ks:
            winner = sorted(sweep, key=lambda r: (-float(r['miou']), int(r['k'])))[0]
            pieces.append(f"On the {winner['n']}-image intersection available at every lag, k={winner['k']} had the highest observed "
                          f"mIoU ({float(winner['miou']):.4f}) for this model's selected format.")
        else:
            pieces.append('The complete common-cohort lag sweep is not yet available for this model.')
    pieces.append('These rankings and their intervals are exploratory summaries on the fixed test sample, without adjustment for choosing among formats or lags. The two-image versus NOW-twice comparison holds the input format constant; comparisons of composites or overlays to NOW-twice also change format. Mechanistic explanations require inspection of the saved full responses and failures.')
    paragraph = ' '.join(pieces)
    (work / 'reports/conclusion.txt').write_text(paragraph + '\n', encoding='utf-8')
    return paragraph


def part1_status(cfg):
    """Record checks evidenced by outputs; never claim collaborators or GPU work."""
    project, work = _paths(cfg); report = work / 'reports'; items = []
    def exists(relative):
        return (work / relative).is_file()
    items.append({'item': 'GitHub and collaborators', 'status': 'manual_verification_required',
                  'note': 'Confirm repository access and accepted invitations in GitHub; this program does not invite people.'})
    try:
        for model in cfg.get('models', ['3b', '7b']):
            _old_run(cfg, model, cfg.get('original_runs', project / 'runs/baseline_native'))
        artifacts = 'verified_locally'
    except (OSError, ValueError, KeyError) as exc:
        artifacts = 'incomplete'; artifact_error = str(exc)
    items.append({'item': 'Original run artifacts', 'status': artifacts,
                  'note': 'Original frozen manifest, three-task raw outputs and matching run/completion records.' if artifacts != 'incomplete' else artifact_error})
    preparation = work / 'metadata/preparation_status.json'
    data_status = 'pending'; data_note = 'Run full-release preparation and complete event-group review.'
    if preparation.is_file():
        state = json.loads(preparation.read_text()); data_status = state.get('status', 'incomplete')
        data_note = state.get('message', data_note)
        if data_status == 'ready':
            try:
                from week3.data import _assert_ready
                _assert_ready(cfg)
                leakage = json.loads((work / 'metadata/leakage_report.json').read_text())
                if not leakage.get('passed'):
                    raise ValueError('Saved leakage audit did not pass.')
                data_status = 'complete'; data_note = 'Full-release event-map review and leakage audit passed; split counts: ' + json.dumps(leakage.get('counts_by_split', {}), sort_keys=True)
            except (OSError, ValueError, KeyError) as exc:
                data_status = 'incomplete'; data_note = str(exc)
    items.append({'item': 'Full 315-sequence inventory and leakage review',
                  'status': data_status, 'note': data_note})
    task = work / 'llamafactory_dummy' / cfg.get('llama_run_name', 'qwen25vl3b_lora10')
    llama_status = 'pending'; llama_note = 'A prepared configuration does not establish successful training.'
    if (task / 'status.json').is_file():
        state = json.loads((task / 'status.json').read_text())
        llama_status = state.get('status', 'incomplete')
        if llama_status == 'complete' and state.get('exit_code') == 0:
            try:
                from week3.llama_smoke import validate
                validate(task / 'adapter')
                llama_note = 'Successful exit, exactly 10 optimizer steps, finite losses and saved rank-8 LoRA adapter verified.'
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                llama_status = 'incomplete'; llama_note = str(exc)
        elif llama_status == 'complete':
            llama_status = 'incomplete'; llama_note = 'No recorded successful training process exit.'
    items.append({'item': '10-step LLaMA-Factory dummy LoRA', 'status': llama_status, 'note': llama_note})
    greedy_status = 'pending'; greedy_note = 'Both models need complete 1,500-response runs with recorded temperature 0.'
    greedy_root = cfg.get('greedy_runs')
    if greedy_root:
        try:
            for model in cfg.get('models', ['3b', '7b']):
                _, meta, _ = _old_run(cfg, model, greedy_root)
                if float(meta['config']['temperature']) != 0:
                    raise ValueError('Greedy baseline is not temperature 0: ' + model)
            greedy_status = 'complete'; greedy_note = 'Both models have complete matching temperature-0 classification and two-box-prompt outputs.'
        except (OSError, ValueError, KeyError) as exc:
            greedy_status = 'incomplete'; greedy_note = str(exc)
    items.append({'item': 'Greedy baselines', 'status': greedy_status, 'note': greedy_note})
    items.append({'item': 'SmokeBench coordinate sensitivity', 'status': 'complete' if exists('reports/smokebench_gap/scope.json') else 'pending',
                  'note': 'Saved-response counterfactuals suggest possible explanations, not proof of the paper implementation.'})
    rows, manifest_hash = _official_rows(cfg)
    tags = [{'image_id': r['image_id'], 'sequence_id': r['sequence_id'], 'event_id': r['event_id'], 'nonwildfire': is_nonwildfire(r)} for r in rows]
    write_csv(work / 'metadata/nonwildfire_tags.csv', tags)
    items.append({'item': 'Non-wildfire images', 'status': 'tagged_sidecar',
                  'note': f"{sum(r['nonwildfire'] for r in tags)} of {len(tags)} images tagged; frozen manifest remains byte-identical. Reports include both populations."})
    write_csv(report / 'part1_status.csv', items)
    write_json(report / 'part1_status.json', {'manifest_sha256': manifest_hash, 'items': items})
    return items
