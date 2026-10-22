"""Portability checks for saved-prediction evaluation without cluster images."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from wildfire.common import sha256_file, write_json, write_jsonl
from wildfire.evaluate import evaluate


class SavedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifest = self.root / 'frozen.jsonl'
        self.run = self.root / 'run'
        self.out = self.root / 'report'
        write_jsonl(self.manifest, [{
            'image_id': 'image-1', 'image_path': str(self.root / 'missing.jpg'),
            'dataset': 'FIgLib', 'sequence_id': 'sequence-1', 'event_id': 'event-1',
            'width': 20, 'height': 20, 'smoke': True,
            'boxes': [[0, 0, 10, 10]], 'bbox_status': 'annotated',
        }])
        self.meta = {
            'config_id': 'fixture-config',
            'config': {'model_id': 'fixture-model', 'provisional': False,
                       'manifest_sha256': sha256_file(self.manifest),
                       'selected_ids': ['image-1']},
        }
        write_json(self.run / 'run.json', self.meta)
        base = {'image_id': 'image-1', 'config_id': 'fixture-config'}
        write_jsonl(self.run / 'predictions.jsonl', [
            dict(base, task='classification', class_prediction=True),
            dict(base, task='smokebench', parse_status='ok', schema_compliant=True,
                 boxes_original_pixels=[[0, 0, 10, 10]]),
            dict(base, task='native', parse_status='ok', schema_compliant=True,
                 boxes_original_pixels=[[0, 0, 10, 10]]),
        ])

    def test_default_requires_original_image_files(self):
        with self.assertRaises(FileNotFoundError):
            evaluate(self.manifest, [self.run], self.out)
        self.assertFalse(self.out.exists())

    def test_metadata_only_scores_without_changing_originals(self):
        original = self.manifest.read_bytes()
        messages = io.StringIO()
        with contextlib.redirect_stdout(messages):
            evaluate(self.manifest, [self.run], self.out, metadata_only=True)
        self.assertEqual(self.manifest.read_bytes(), original)
        self.assertIn('original image files are not checked', messages.getvalue())
        self.assertTrue((self.out / 'results_by_size.csv').is_file())
        self.assertIn('1.0000', (self.out / 'results.md').read_text())

    def test_metadata_only_rejects_manifest_hash_mismatch(self):
        self.meta['config']['manifest_sha256'] = 'incorrect-hash'
        write_json(self.run / 'run.json', self.meta)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'Manifest mismatch'):
                evaluate(self.manifest, [self.run], self.out, metadata_only=True)
        self.assertFalse(self.out.exists())

    def test_metadata_only_rejects_selected_id_mismatch(self):
        self.meta['config']['selected_ids'] = ['different-image']
        write_json(self.run / 'run.json', self.meta)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'Partial --limit run'):
                evaluate(self.manifest, [self.run], self.out, metadata_only=True)
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
