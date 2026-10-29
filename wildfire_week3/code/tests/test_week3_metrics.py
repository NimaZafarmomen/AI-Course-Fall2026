import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from wildfire.common import digest, sha256_file, write_json, write_jsonl
from week3.metrics import (CONTROLS, FORMATS, cluster_bootstrap_weights, conclusion,
                           evaluate, is_nonwildfire, paired_differences,
                           qualitative_examples, score_record, select_best,
                           summarize, time_bin)


def truth(index=0, smoke=True, event='event_a'):
    return {'image_id': f'figlib:{index}', 'image_path': f'/missing/{index}.jpg',
            'dataset': 'figlib', 'sequence_id': f'20200101_FIRE_camera{index}',
            'event_id': event, 'width': 100, 'height': 100, 'split': 'test',
            'smoke': smoke, 'boxes': [[10, 10, 30, 30]] if smoke else [],
            'bbox_status': 'annotated' if smoke else 'negative',
            'minutes_since_visible_plume': float(index) if smoke else -3.0}


def response(row, label=None, boxes=None, status='ok'):
    return {'smoke_prediction': label, 'parse_status': status,
            'schema_compliant': status == 'ok',
            'boxes_original_pixels': [] if boxes is None else boxes}


class MetricTests(unittest.TestCase):
    def test_time_bins_use_disjoint_visible_plume_boundaries(self):
        self.assertEqual([time_bin(x) for x in [-1, 0, 4.999, 5, 9.999, 10, 19.999, 20, None]],
                         ['Pre-plume (<0)', '0–5', '0–5', '5–10', '5–10', '10–20', '10–20', '20+', 'Unknown'])

    def test_nonwildfire_marker_not_substring(self):
        self.assertTrue(is_nonwildfire({'sequence_id': '20181112_house_wc-n-mobo-c'}))
        self.assertTrue(is_nonwildfire({'sequence_id': '20190101_VEGMGMT_camera'}))
        self.assertFalse(is_nonwildfire({'sequence_id': '20190101_household_camera'}))

    def test_invalid_negative_never_counted_correct(self):
        row = truth(smoke=False)
        scored = score_record(row, response(row, status='invalid'))
        summary = summarize([scored], draws=30)
        self.assertEqual(summary['accuracy'], 0)
        self.assertEqual(summary['false_alarm_count'], 0)
        self.assertEqual(summary['negative_invalid_count'], 1)
        self.assertEqual(summary['false_alarm_or_invalid_rate'], 1)
        self.assertIsNone(summary['smoke_recall'])
        self.assertEqual(summary['smoke_recall_ci_valid_draws'], 0)

    def test_classification_and_localization_are_separate(self):
        row = truth()
        scored = score_record(row, response(row, label=True, status='invalid'))
        self.assertTrue(scored['true_positive'])
        self.assertEqual(scored['iou'], 0)
        self.assertFalse(scored['localization_hit'])
        self.assertTrue(scored['bbox_invalid'])

    def test_center_hit_and_iou_hit_are_distinct(self):
        row = truth(); row['boxes'] = [[45, 45, 55, 55]]
        scored = score_record(row, response(row, label=True, boxes=[[0, 0, 100, 100]]))
        self.assertAlmostEqual(scored['iou'], 0.01)
        self.assertTrue(scored['centre_hit'])
        self.assertFalse(scored['iou_hit'])
        self.assertTrue(scored['localization_hit'])

    def test_invalid_box_geometry_scores_zero(self):
        row = truth()
        for boxes in ([[30, 20, 10, 30]], [[10, 10, 110, 30]], [[10, 10, float('nan'), 30]]):
            with self.subTest(boxes=boxes):
                scored = score_record(row, response(row, label=True, boxes=boxes))
                self.assertEqual(scored['iou'], 0)
                self.assertTrue(scored['bbox_invalid'])

    def test_event_bootstrap_preserves_duplicate_cluster_multiplicity(self):
        rows = [truth(0, True, 'a'), truth(1, True, 'a'), truth(2, True, 'b')]
        scored = [score_record(r, response(r, label=i < 2, boxes=r['boxes'] if i < 2 else []))
                  for i, r in enumerate(rows)]
        weights = np.array([[2, 0], [0, 2], [1, 1]])
        with patch('week3.metrics.cluster_bootstrap_weights', return_value=weights):
            summary = summarize(scored, draws=3)
        self.assertAlmostEqual(summary['accuracy'], 2 / 3)
        self.assertAlmostEqual(summary['accuracy_ci_low'], np.quantile([1, 0, 2 / 3], 0.025))
        self.assertAlmostEqual(summary['accuracy_ci_high'], np.quantile([1, 0, 2 / 3], 0.975))
        sampled = cluster_bootstrap_weights(3, 100, 42)
        self.assertTrue(np.all(sampled.sum(axis=1) == 3))
        self.assertTrue(np.any(sampled > 1))

    def test_paired_identical_predictions_have_zero_width_difference(self):
        rows = [truth(0, True, 'a'), truth(1, False, 'b')]
        scored = [score_record(r, response(r, label=r['smoke'], boxes=r['boxes'])) for r in rows]
        result = paired_differences(scored, list(reversed(scored)), draws=100)
        self.assertEqual(result['miou_delta'], 0)
        self.assertEqual(result['miou_ci_low'], 0)
        self.assertEqual(result['miou_ci_high'], 0)
        with self.assertRaisesRegex(ValueError, 'identical unique'):
            paired_differences(scored, scored[:1])


class CohortTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name); self.work = self.base / 'week3'
        self.rows = [truth(0, True, 'a'), truth(1, False, 'a'), truth(2, True, 'b'), truth(3, False, 'b')]
        self.rows[2]['sequence_id'] = '20200101_house_camera2'
        self.manifest = self.base / 'manifest.jsonl'; write_jsonl(self.manifest, self.rows)
        self.cfg = {'project_dir': str(self.base), 'week3_dir': str(self.work),
                    'manifest': str(self.manifest), 'expected_manifest_sha256': sha256_file(self.manifest),
                    'n_images': 4, 'models': ['3b'], 'ks': [1, 3, 5, 10], 'bootstrap_draws': 20}
        self.eligible = {1: 4, 3: 3, 5: 2, 10: 3}
        pairs = [dict(image_id=r['image_id'], k=k, status='exact' if i < n else 'skip')
                 for k, n in self.eligible.items() for i, r in enumerate(self.rows)]
        write_jsonl(self.work / 'metadata/pairs.jsonl', pairs)
        write_jsonl(self.work / 'metadata/current_frames.jsonl', self.rows)
        review = self.work / 'metadata/event_map_full315.csv'
        review.write_text('sequence_id,event_id,reviewed\nfixture,a,1\n')
        self.mark_ready()

    def mark_ready(self):
        self.provenance = {name: sha256_file(self.work / 'metadata' / name) for name in
                           ('current_frames.jsonl', 'pairs.jsonl', 'event_map_full315.csv')}
        write_json(self.work / 'metadata/preparation_status.json', {
            'status': 'ready', 'ready': True, 'manifest_sha256': sha256_file(self.manifest),
            'review_csv': str(self.work / 'metadata/event_map_full315.csv'),
            'event_map_sha256': self.provenance['event_map_full315.csv'],
            'current_frames_sha256': self.provenance['current_frames.jsonl'],
            'pairs_sha256': self.provenance['pairs.jsonl']})

    def write_run(self, condition, k, omit_last=False):
        n = len(self.rows) if condition in CONTROLS else self.eligible[k]
        selected = self.rows[:n]
        path = self.work / 'runs/3b' / condition / f'k{k}'
        config = {'model': '3b', 'condition': condition, 'k': k, 'temperature': 0,
                  'manifest_sha256': sha256_file(self.manifest),
                  'selected_ids': [r['image_id'] for r in selected],
                  'data_provenance': self.provenance,
                  'min_pixels': 3136, 'max_pixels': 12845056,
                  'repetition_penalty': 1.05, 'max_new_tokens': 512}
        config_id = digest(config)
        predictions = []
        for row in selected:
            # Overlay wins the fixed criterion, while controls still receive all IDs.
            good = condition == 'overlay'
            p = response(row, label=row['smoke'] if good else False,
                         boxes=row['boxes'] if good else [])
            p.update(image_id=row['image_id'], event_id=row['event_id'], model='3b',
                     condition=condition, k=k, config_id=config_id)
            predictions.append(p)
        write_json(path / 'run.json', {'config': config, 'config_id': config_id})
        write_jsonl(path / 'predictions.jsonl', predictions[:-1] if omit_last else predictions)
        write_json(path / 'completion.json', {'config_id': config_id, 'images': n, 'responses': n})
        return path

    def complete_a(self):
        for condition in FORMATS + CONTROLS:
            self.write_run(condition, 0 if condition in CONTROLS else 3)

    def test_matched_step_a_and_step_b_intersection(self):
        self.complete_a()
        selection = select_best(self.cfg)
        self.assertEqual(selection['best_formats'], {'3b': 'overlay'})
        for k in (1, 5, 10):
            self.write_run('overlay', k)
        result = evaluate(self.cfg)
        self.assertEqual(result['status'], 'complete')
        overall = [r for r in result['summary_rows'] if r['breakdown'] == 'overall' and r['population'] == 'all']
        self.assertEqual({r['n'] for r in overall if r['stage'] == 'A'}, {3})
        self.assertEqual({r['n'] for r in overall if r['stage'] == 'control'}, {4})
        self.assertEqual({r['n'] for r in overall if r['cohort'] == 'matched_all_k'}, {2})
        self.assertEqual({r['k']: r['n'] for r in overall if r['cohort'] == 'available_at_k'}, self.eligible)
        paragraph = conclusion(self.cfg)
        self.assertIn('paired mIoU difference CI', paragraph)
        self.assertIn('NOW supplied twice', paragraph)
        self.assertIn('2-image intersection', paragraph)

    def test_qualitative_exports_preserve_full_visible_response(self):
        from PIL import Image
        self.complete_a()
        path = self.work / 'runs/3b/overlay/k3/predictions.jsonl'
        predictions = [json.loads(line) for line in path.read_text().splitlines()]
        raw = 'The plume grew.\n``` quoted text ```\nSMOKE: true\n[{"bbox_2d":[10,10,30,30]}]'
        for index, p in enumerate(predictions):
            image = self.base / f'{index}.png'; Image.new('RGB', (100, 100), 'gray').save(image)
            p['now_path'] = str(image); p['raw_response'] = raw
        predictions[-1].update(smoke_prediction=False, boxes_original_pixels=[])
        write_jsonl(path, predictions)
        select_best(self.cfg)
        result = qualitative_examples(self.cfg, n_success=1, n_failure=1)
        self.assertEqual(result['status'], 'complete')
        out = Path(result['output'])
        records = json.loads((out / 'selection.json').read_text())['examples']
        self.assertEqual([r['kind'] for r in records], ['success', 'failure'])
        for record in records:
            self.assertEqual((out / record['full_response_file']).read_text(), raw)
            self.assertTrue((out / record['image_file']).is_file())

    def test_missing_inference_is_incomplete_not_a_pair_skip(self):
        self.complete_a(); self.write_run('two_image', 3, omit_last=True)
        result = evaluate(self.cfg)
        self.assertFalse(result['step_a_complete'])
        self.assertTrue(any(r['condition'] == 'two_image' and '2/3' in r['reason'] for r in result['run_status']))
        self.assertFalse(any(r['condition'] == 'two_image' for r in result['summary_rows']))
        with self.assertRaisesRegex(RuntimeError, 'Complete all Step A'):
            select_best(self.cfg)

    def test_mixed_run_settings_are_rejected(self):
        self.complete_a()
        path = self.work / 'runs/3b/overlay/k3/run.json'
        metadata = json.loads(path.read_text()); metadata['config']['max_new_tokens'] = 999
        write_json(path, metadata)
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            evaluate(self.cfg)

    def test_pair_index_must_explicitly_log_skips(self):
        path = self.work / 'metadata/pairs.jsonl'
        pairs = [json.loads(line) for line in path.read_text().splitlines()]
        write_jsonl(path, pairs[:-1])
        self.mark_ready()
        with self.assertRaisesRegex(ValueError, 'including skips'):
            evaluate(self.cfg)

    def test_preparation_review_gate_blocks_scoring_stale_outputs(self):
        self.complete_a()
        write_json(self.work / 'metadata/preparation_status.json', {'status': 'needs_review', 'message': 'Review new sequences.'})
        with self.assertRaisesRegex(ValueError, 'Review new sequences'):
            evaluate(self.cfg)

    def test_reprepared_data_cannot_be_scored_with_old_predictions(self):
        self.complete_a()
        review = self.work / 'metadata/event_map_full315.csv'
        review.write_text(review.read_text() + 'changed,b,1\n')
        self.mark_ready()
        with self.assertRaisesRegex(ValueError, 'provenance changed'):
            evaluate(self.cfg)


if __name__ == '__main__':
    unittest.main()
