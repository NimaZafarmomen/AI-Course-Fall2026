import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image
from temporal.inputs import match_histogram, make_side_by_side, build_request, boxes_to_now, change_mask


class T(unittest.TestCase):
    def test_hist_match_removes_global_brightness_shift(self):
        rng = np.random.default_rng(0)
        base = rng.integers(40, 160, (64, 64, 3), dtype=np.uint8)
        bright = np.clip(base.astype(int) + 60, 0, 255).astype(np.uint8)
        out = match_histogram(base, bright)
        self.assertLess(np.abs(out.astype(int) - bright.astype(int)).mean(), 2)

    def test_global_light_change_not_flagged_but_local_change_is(self):
        rng = np.random.default_rng(1)
        base = np.clip(rng.normal(100, 20, (200, 300, 1)), 0, 255).repeat(3, 2).astype(np.uint8)
        now = np.clip(base.astype(int) + 50, 0, 255).astype(np.uint8)
        m, _, _ = change_mask(Image.fromarray(now), Image.fromarray(base))
        self.assertLess((m > 0).mean(), 0.01)
        now2 = now.copy(); now2[60:120, 100:200] = 250
        m, c, _ = change_mask(Image.fromarray(now2), Image.fromarray(base))
        self.assertTrue(m[90, 150] > 0 and len(c) >= 1)

    def test_side_by_side_box_roundtrip(self):
        now, before = Image.new("RGB", (400, 300), "gray"), Image.new("RGB", (400, 300), "black")
        img, lay = make_side_by_side(now, before)
        # processor halves the canvas; a box at NOW (100,50)-(200,150) in original px
        s = 0.5
        x0, y0 = lay.now_x0 + 100, lay.now_y0 + 50
        model_box = [[x0 * s, y0 * s, (x0 + 100) * s, (y0 + 100) * s]]
        b, dropped = boxes_to_now(model_box, lay, img.width * s, img.height * s, 400, 300)
        self.assertEqual(dropped, 0)
        np.testing.assert_allclose(b[0], [100, 50, 200, 150], atol=1e-6)
        left = [[10 * s, (lay.now_y0 + 20) * s, 60 * s, (lay.now_y0 + 60) * s]]   # in BEFORE panel
        self.assertEqual(boxes_to_now(left, lay, img.width * s, img.height * s, 400, 300), ([], 1))

    def test_two_image_layout(self):
        r = build_request("two_image", Image.new("RGB", (64, 48)), Image.new("RGB", (64, 48)), 5, "BOX.")
        self.assertEqual((len(r.images), r.layout.image_index), (2, 1))
        self.assertIn("5 minutes", r.content[-1]["text"])



class TestChangeFirst(unittest.TestCase):
    def test_parser(self):
        from temporal.parse import parse_change_first
        raw = 'Step 1: a region [x1, y1] grew.\nStep 3:\n```json\n[{"bbox_2d": [10, 20, 30, 40], "label": "smoke"}]\n```'
        self.assertEqual(parse_change_first(raw)[:3], ([[10.0, 20.0, 30.0, 40.0]], "ok", True))
        self.assertEqual(parse_change_first("Nothing appeared. []")[:3], ([], "ok", True))
        self.assertEqual(parse_change_first("The plume is rising")[1], "no_final_json")
        self.assertEqual(parse_change_first('[{"bbox_2d": [5, 5, 1, 9]}]')[1], "invalid_geometry")
        b, s, final, _ = parse_change_first('[{"bbox_2d": [1, 2, 3, 4]}] I hope this helps')
        self.assertEqual((b, s, final), ([[1.0, 2.0, 3.0, 4.0]], "ok", False))

    def test_modes(self):
        from temporal.inputs import build_request
        a, b = Image.new("RGB", (64, 48), "red"), Image.new("RGB", (64, 48), "blue")
        s = build_request("single_frame", a, b, 3, "", style="change_first")
        self.assertEqual(len(s.images), 1); self.assertIn("confuser", s.content[-1]["text"])
        t = build_request("same_twice", a, b, 3, "", style="change_first")
        self.assertEqual(len(t.images), 2); self.assertEqual(t.images[0].getpixel((0, 0)), t.images[1].getpixel((0, 0)))
        self.assertIn("3 minutes", t.content[-1]["text"])
        for m in ("two_image", "side_by_side", "overlay"):
            q = build_request(m, a, b, 3, "", style="change_first"); self.assertIn("Step 3", q.content[-1]["text"])
        with self.assertRaises(ValueError): build_request("single_frame", a, b, 3, "BOX")


if __name__ == "__main__":
    unittest.main()
