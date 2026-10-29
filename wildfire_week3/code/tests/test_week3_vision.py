import json
from pathlib import Path
import tempfile
import unittest

from week3.vision import render_inputs, prompt, parse_response, project_boxes


class TemporalVisionTests(unittest.TestCase):
    def test_single_mapping_uses_actual_processor_dimensions(self):
        geom = {'input_sizes': [[1000, 500]], 'original_now_size': [1000, 500],
                'now_image_index': 0, 'now_panel': [0, 0, 1000, 500]}
        boxes, flags = project_boxes([[25, 10, 75, 30]], geom, [(100, 50)])
        self.assertEqual(boxes, [[250., 100., 750., 300.]])
        self.assertFalse(flags['coordinates_clipped'])

    def test_composite_rejects_before_and_subtracts_label_offset(self):
        geom = {'input_sizes': [[200, 120]], 'original_now_size': [100, 100],
                'now_image_index': 0, 'now_panel': [100, 20, 200, 120]}
        # Processor shrank the composite by exactly two.
        boxes, flags = project_boxes([[5, 20, 25, 40], [60, 20, 90, 50],
                                      [40, 0, 70, 25]], geom, [(100, 60)])
        self.assertEqual(boxes, [[20., 20., 80., 80.], [0., 0., 40., 30.]])
        self.assertEqual(flags['rejected_box_count'], 1)
        self.assertTrue(flags['coordinates_clipped'])

    def test_two_image_mapping_uses_second_grid(self):
        geom = {'input_sizes': [[100, 80], [200, 100]], 'original_now_size': [200, 100],
                'now_image_index': 1, 'now_panel': [0, 0, 200, 100]}
        boxes, _ = project_boxes([[20, 10, 50, 30]], geom, [(50, 40), (100, 50)])
        self.assertEqual(boxes, [[40., 20., 100., 60.]])

    def test_explicit_classification_survives_invalid_localization(self):
        raw = 'A plume rises above the ridge.\nSMOKE_PRESENT: true\nFINAL_JSON: broken'
        parsed = parse_response(raw)
        self.assertIs(parsed['class_prediction'], True)
        self.assertEqual(parsed['parse_status'], 'invalid_json')
        self.assertEqual(parsed['raw_response'], raw)
        self.assertEqual(parsed['reasoning_text'], 'A plume rises above the ridge.')

    def test_empty_list_is_valid_but_missing_list_is_not_negative(self):
        parsed = parse_response('No plume.\nSMOKE_PRESENT: false\nFINAL_JSON: []')
        self.assertEqual(parsed['parse_status'], 'ok')
        self.assertTrue(parsed['schema_compliant'])
        self.assertIs(parsed['class_prediction'], False)
        self.assertTrue(parsed['decision_box_consistent'])
        missing = parse_response('No plume.')
        self.assertIsNone(missing['class_prediction'])
        self.assertEqual(missing['parse_status'], 'missing_final_json')

    def test_multiple_final_fields_and_trailing_prose_are_invalid(self):
        self.assertEqual(parse_response('FINAL_JSON: []\nFINAL_JSON: []')['parse_status'],
                         'multiple_final_json')
        self.assertEqual(parse_response('FINAL_JSON: []\nNo smoke.')['parse_status'],
                         'invalid_json')

    def test_native_fenced_json_and_strict_labels(self):
        raw = 'Smoke.\nSMOKE_PRESENT: true\nFINAL_JSON:\n```json\n' + json.dumps(
            [{'bbox_2d': [1, 2, 3, 4], 'label': 'smoke'}]) + '\n```'
        parsed = parse_response(raw)
        self.assertEqual(parsed['boxes'], [[1., 2., 3., 4.]])
        self.assertTrue(parsed['schema_compliant'])
        self.assertEqual(parse_response(raw.replace('"smoke"', '"cloud"'))['parse_status'],
                         'invalid_label')

    def test_duplicate_decisions_are_not_guessed(self):
        p = parse_response('SMOKE_PRESENT: true\nSMOKE_PRESENT: false\nFINAL_JSON: []')
        self.assertIsNone(p['class_prediction'])
        self.assertEqual(p['classification_status'], 'multiple_smoke_present')

    def test_same_twice_is_prompt_matched_and_keeps_pixels(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'now.png'; Image.new('RGB', (120, 70), (20, 30, 40)).save(path)
            images, geometry, aux = render_inputs(path, None, 'same_twice', {})
            self.assertEqual(images[0].tobytes(), images[1].tobytes())
            self.assertEqual(prompt('same_twice', geometry), prompt('two_image', geometry))
            self.assertEqual(geometry['now_image_index'], 1)

    def test_constant_brightness_shift_does_not_outline_entire_image(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            before, now = Path(tmp) / 'before.png', Path(tmp) / 'now.png'
            Image.new('RGB', (120, 70), (20, 20, 20)).save(before)
            Image.new('RGB', (120, 70), (70, 70, 70)).save(now)
            images, geometry, aux = render_inputs(now, before, 'overlay', {})
            self.assertEqual(aux['changed_pixel_fraction'], 0.)
            self.assertEqual(aux['outlined_pixel_fraction'], 0.)
            self.assertEqual(images[0].size, (120, 70))

    def test_composite_records_complete_now_rectangle(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            before, now = Path(tmp) / 'before.png', Path(tmp) / 'now.png'
            Image.new('RGB', (80, 80), 'white').save(before)
            Image.new('RGB', (120, 70), (20, 30, 40)).save(now)
            images, geometry, aux = render_inputs(now, before, 'composite', {'composite_header_pixels': 28})
            self.assertEqual(images[0].size, (240, 98))
            self.assertEqual(geometry['now_panel'], [120, 28, 240, 98])
            self.assertTrue(aux['reference_letterboxed'])
            self.assertEqual(images[0].crop((120, 28, 240, 98)).tobytes(),
                             Image.open(now).convert('RGB').tobytes())


if __name__ == '__main__':
    unittest.main()
