"""Arm E change-region hint. ONE implementation used for training-data export AND evaluation.

Recipe (fixed, do not fork):
  1. Convert BEFORE and NOW to grayscale and resize both to a 256x192 grid.
  2. Brightness-match BEFORE to NOW by histogram matching (same mapping as
     wildfire_finish_week4.change_score), so global exposure shifts are not "change".
  3. diff = |matched_before - now| / 255; changed pixel = diff > 0.08.
  4. 8-connected components of the changed mask; keep the (up to) 5 largest by pixel
     count (ties broken by top-left position) -> boxes.
  5. Scale the boxes to NOW coordinates, i.e. the pixel grid of the NOW image the model
     actually receives (pass that size as `now_size`), integer box [x1, y1, x2, y2],
     x2/y2 exclusive-style outer bounds (floor of min, ceil of max), clipped to the image.
"""
from __future__ import annotations
import math
from typing import Sequence

import numpy as np
from PIL import Image

GRID = (256, 192)
THRESHOLD = 0.08
MAX_REGIONS = 5


def _gray_grid(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("L").resize(GRID), dtype=np.uint8)


def brightness_matched_difference(before: Image.Image, now: Image.Image) -> np.ndarray:
    """|histogram-matched BEFORE - NOW| / 255 on the 256x192 grid (float64, 0..1)."""
    x, y = _gray_grid(before), _gray_grid(now)
    cx = np.cumsum(np.bincount(x.ravel(), minlength=256))
    cy = np.cumsum(np.bincount(y.ravel(), minlength=256))
    mapping = np.interp(cx / cx[-1], cy / cy[-1], np.arange(256))
    return np.abs(mapping[x] - y.astype(float)) / 255


def change_fraction(before: Image.Image, now: Image.Image, threshold: float = THRESHOLD) -> float:
    return float((brightness_matched_difference(before, now) > threshold).mean())


def change_regions(before: Image.Image, now: Image.Image, now_size: Sequence[int] | None = None,
                   threshold: float = THRESHOLD, max_regions: int = MAX_REGIONS) -> list[list[int]]:
    """Up to `max_regions` largest changed regions as [x1,y1,x2,y2] in NOW coordinates."""
    import cv2
    w, h = (now_size if now_size is not None else now.size)
    mask = (brightness_matched_difference(before, now) > threshold).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = [(int(stats[i, cv2.CC_STAT_AREA]), int(stats[i, cv2.CC_STAT_TOP]), int(stats[i, cv2.CC_STAT_LEFT]), i)
             for i in range(1, n)]
    comps.sort(key=lambda c: (-c[0], c[1], c[2]))
    sx, sy = w / GRID[0], h / GRID[1]
    boxes = []
    for _, _, _, i in comps[:max_regions]:
        l, t, cw, ch = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        x1, y1 = max(0, math.floor(l * sx)), max(0, math.floor(t * sy))
        x2, y2 = min(w, math.ceil((l + cw) * sx)), min(h, math.ceil((t + ch) * sy))
        boxes.append([x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)])
    return boxes


def hint_text(boxes: Sequence[Sequence[int]]) -> str:
    """The sentence appended to the Arm E prompt."""
    if not boxes:
        return "Change hint: no region differs noticeably from the earlier frame. This is only a hint and may be wrong."
    body = ", ".join("[%d, %d, %d, %d]" % tuple(b) for b in boxes)
    return ("Change hint: these regions of NOW (largest first, absolute NOW pixel coordinates) differ from an "
            f"earlier frame: {body}. This is only a hint; changed regions are not necessarily smoke.")


def make_hint(before: Image.Image, now: Image.Image, now_size: Sequence[int] | None = None) -> tuple[list[list[int]], str]:
    boxes = change_regions(before, now, now_size)
    return boxes, hint_text(boxes)
