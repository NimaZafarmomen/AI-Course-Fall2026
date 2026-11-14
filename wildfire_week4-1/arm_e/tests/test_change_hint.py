import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import change_hint as H


def img(arr):
    return Image.fromarray(arr.astype(np.uint8), "L").convert("RGB")


def base():
    rng = np.random.default_rng(0)
    # wide-range, continuous histogram like a real photo (histogram matching is ill-posed on 4-level images)
    grad = np.tile(np.linspace(20, 235, 256 * 4), (192 * 4, 1))
    return np.clip(grad + rng.normal(0, 2, grad.shape), 0, 255)


def test_no_change_and_global_brightness_shift_ignored():
    a = base()
    assert H.change_regions(img(a), img(a)) == []
    # a global exposure change leaves at most isolated tail pixels of the histogram mapping
    assert H.change_fraction(img(a), img(a * 0.8 + 15)) < 0.001


def test_regions_largest_first_max_five_and_now_coordinates():
    a = base(); b = a.copy()
    for k, (x, y, s) in enumerate([(100, 100, 120), (500, 80, 90), (700, 400, 70), (50, 500, 60), (300, 300, 50), (800, 650, 30)]):
        b[y:y + s, x:x + s] = 220
    boxes = H.change_regions(img(a), img(b))
    assert len(boxes) == 5                       # 6 regions, only 5 kept
    areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes]
    assert areas == sorted(areas, reverse=True)
    x1, y1, x2, y2 = boxes[0]                    # biggest square, 1024x768 image
    assert x1 <= 100 and y1 <= 100 and x2 >= 220 and y2 >= 220 and x2 - x1 < 160
    big = H.change_regions(img(a), img(b), now_size=(2048, 1536))
    assert abs(big[0][0] - 2 * x1) <= 8 and abs(big[0][2] - 2 * x2) <= 8   # scales to NOW size
    assert all(0 <= x1 < x2 <= 2048 and 0 <= y1 < y2 <= 1536 for x1, y1, x2, y2 in big)


def test_deterministic_and_text():
    a = base(); b = a.copy(); b[100:200, 100:200] = 230
    assert H.make_hint(img(a), img(b)) == H.make_hint(img(a), img(b))
    assert "no region" in H.hint_text([])
    assert "[" in H.hint_text([[1, 2, 3, 4]])
