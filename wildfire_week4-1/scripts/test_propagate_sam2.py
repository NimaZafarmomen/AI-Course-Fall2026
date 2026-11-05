"""CPU checks, including end-to-end output using a simulated video predictor."""
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import propagate_sam2 as runner


class Tensor:
    def __init__(self, value): self.value = np.asarray(value)
    def __getitem__(self, index): return Tensor(self.value[index])
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return self.value
    def reshape(self, *shape): return Tensor(self.value.reshape(*shape))
    def item(self): return self.value.item()


class Predictor:
    def __init__(self, fail_at=1): self.fail_at = fail_at
    def init_state(self, **kwargs):
        return {'output_dict_per_obj': {0: {'cond_frame_outputs': {}, 'non_cond_frame_outputs': {}}}}
    def add_new_points_or_box(self, state, **kwargs): pass
    def propagate_in_video(self, state, start_frame_idx, reverse):
        assert reverse
        for i in range(start_frame_idx, -1, -1):
            # Frame 1 drops below the threshold, so frame 0 must not be attempted.
            state['output_dict_per_obj'][0]['non_cond_frame_outputs'][i] = {
                'object_score_logits': Tensor([2.0 if i != self.fail_at else -0.1])}
            mask = np.full((1, 1, 20, 20), -2.0)
            mask[:, :, 3:15, 3:15] = 2.0
            yield i, [1], Tensor(mask)


class Tests(unittest.TestCase):
    def test_stopping_rules(self):
        mask = np.ones((10, 10))
        measure = lambda m, c: runner.mask_measurements(m, c, 4, 0, 2)
        self.assertIsNone(measure(mask, 0.5)[2])
        self.assertEqual(measure(mask, 0.499)[2], 'low_confidence')
        self.assertEqual(measure(-mask, 0.9)[2], 'empty_mask')
        tiny = -mask.copy(); tiny[0, 0] = 1
        self.assertEqual(measure(tiny, 0.9)[2], 'mask_too_small')
        with self.assertRaises(ValueError): measure(mask, float('nan'))

    def test_frame_order_and_t0(self):
        with tempfile.TemporaryDirectory() as directory:
            seq = Path(directory)/'camera'; seq.mkdir()
            for offset in (-60, 0, 60, 120, 180):
                (seq/f'{1600000000+offset}_{offset:+06d}.jpg').touch()
            seed = dict(sequence_id='camera', seed_image_id='figlib:camera/1600000120_+00120.jpg')
            frames = runner.frame_list(Path(directory), seed)
            self.assertEqual([f[1] for f in frames], [0, 60, 120])
            self.assertTrue(all(f[2].parent == seq for f in frames))

    def test_seed_filtering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'seeds.json'
            base = dict(status='labeled', reviewed=True, quality_flags=[], quality_review_required=False,
                        event_id='event', split='train', width=20, height=20,
                        bbox_xyxy_original_pixels=[2, 2, 12, 12])
            records = [dict(base, sequence_id=s, seed_image_id=f'figlib:{s}/1600000060_+00060.jpg')
                       for s in ('train_camera', 'test_camera', 'excluded_camera')]
            path.write_text(json.dumps({'annotations': records}))
            mapping = {r['sequence_id']: dict(event_id='event', split='train') for r in records}
            mapping['test_camera']['split'] = 'test'
            selected, skipped = runner.load_seeds([path], mapping, {'excluded_camera'})
            self.assertEqual([r['sequence_id'] for r in selected], ['train_camera'])
            self.assertEqual(len(skipped), 2)
            records.append(dict(records[0], bbox_xyxy_original_pixels=[1, 1, 9, 9]))
            path.write_text(json.dumps({'annotations': records}))
            with self.assertRaises(ValueError): runner.load_seeds([path], mapping, {'excluded_camera'})

    def test_output_stops_and_preserves_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); camera = root/'camera'; camera.mkdir()
            for offset in (0, 60, 120, 180):
                Image.new('RGB', (20, 20)).save(camera/f'{1600000000+offset}_{offset:+06d}.jpg')
            seed = dict(sequence_id='camera', event_id='event', split='val', width=20, height=20,
                        seed_image_id='figlib:camera/1600000180_+00180.jpg',
                        bbox_xyxy_original_pixels=[3, 3, 15, 15])
            frames = runner.frame_list(root, seed)
            seed['image_sha256'] = runner.digest(frames[-1][2])
            args = types.SimpleNamespace(output=root/'output', work_dir=None,
                min_mask_pixels=4, min_mask_fraction=0, min_box_side=2, save_masks=True)
            fake_torch = types.SimpleNamespace(inference_mode=nullcontext,
                autocast=lambda *a, **kw: nullcontext(), bfloat16=None,
                sigmoid=lambda x: Tensor(1/(1+np.exp(-x.value))))
            # The fake predictor does not require symlinks. Copy fixture bytes
            # during this CPU test so Windows does not need symlink privileges.
            with patch.dict('sys.modules', {'torch': fake_torch}), patch.object(
                    Path, 'symlink_to', lambda link, target: link.write_bytes(Path(target).read_bytes())):
                runner.run_sequence(seed, frames, Predictor(), args, {'test': True}, set())
            out = root/'output/camera'
            rows = [json.loads(line) for line in (out/'frames.jsonl').read_text().splitlines()]
            self.assertEqual([r['minutes_since_visible_plume'] for r in rows], [3, 2, 1])
            self.assertEqual([r['accepted'] for r in rows], [True, True, False])
            self.assertEqual(rows[-1]['boxes'], [])
            self.assertEqual(rows[-1]['stop_reason'], 'low_confidence')
            self.assertEqual(rows[0]['human_seed_box'], seed['bbox_xyxy_original_pixels'])
            self.assertEqual(len(list((out/'annotated').glob('*.jpg'))), 3)
            self.assertFalse((out/'.lock').exists())
            args.output = root/'t0_output'
            with patch.dict('sys.modules', {'torch': fake_torch}), patch.object(
                    Path, 'symlink_to', lambda link, target: link.write_bytes(Path(target).read_bytes())):
                runner.run_sequence(seed, frames, Predictor(fail_at=None), args, {'test': True}, set())
            complete = json.loads((args.output/'camera/completion.json').read_text())
            self.assertEqual(complete['stop_reason'], 'reached_t0')
            self.assertEqual(complete['accepted'], 4)


if __name__ == '__main__':
    unittest.main()
