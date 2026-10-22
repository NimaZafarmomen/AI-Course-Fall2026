"""Three ways to show temporal information to a VLM (Week 3).

(a) two_image    BEFORE and NOW as two separate images in one prompt
(b) side_by_side one image: BEFORE | NOW, each under a text banner
(c) overlay      NOW frame with outlines of a thresholded BEFORE/NOW difference map; BEFORE is
                 brightness-matched to NOW first (per-channel histogram matching) so sunlight
                 changes do not light up the whole image

Every builder returns an ``Request`` whose ``layout`` records where NOW sits inside the image the
model sees, so boxes can be mapped back to NOW's original pixels with the Week 1/2 policy
(model coordinates are in the processor's resized pixels -> rescale to the image given to the
processor -> subtract the NOW-panel offset). Requires numpy, Pillow and OpenCV.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

MODES = ("two_image", "side_by_side", "overlay", "same_twice", "single_frame")
STYLES = ("box", "change_first")
PROMPT_FILE = Path(__file__).resolve().parent.parent / "prompts" / "temporal_prompts.json"


@dataclass
class OverlayParams:
    blur_sigma_frac: float = 0.004     # Gaussian sigma as a fraction of the image width
    threshold: float = 25.0            # abs gray difference (0-255) after histogram matching
    min_area_frac: float = 0.0002      # drop blobs smaller than this fraction of the image
    open_close_frac: float = 0.004     # morphology kernel as a fraction of the image width
    color: tuple = (255, 0, 0)         # RGB outline color
    thickness_frac: float = 0.002      # outline thickness as a fraction of the image width
    alpha: float = 0.6                 # outline opacity


@dataclass
class Layout:
    """Where NOW sits inside the image shown to the model (pixels of the image passed to the processor)."""
    image_index: int                   # which supplied image the model's boxes refer to
    canvas_w: int
    canvas_h: int
    now_x0: int = 0
    now_y0: int = 0
    now_w: int = 0
    now_h: int = 0


@dataclass
class Request:
    mode: str
    images: list                       # PIL images in order
    content: list                      # chat content: {'type':'image'} / {'type':'text','text':..}
    layout: Layout
    extra: dict = field(default_factory=dict)


def match_histogram(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-channel histogram matching of uint8 HxWx3 `src` onto `ref`."""
    out = np.empty_like(src)
    for c in range(src.shape[2]):
        s, r = src[..., c].ravel(), ref[..., c].ravel()
        sv, si, sc = np.unique(s, return_inverse=True, return_counts=True)
        rv, rc = np.unique(r, return_counts=True)
        sq = np.cumsum(sc) / s.size
        rq = np.cumsum(rc) / r.size
        out[..., c] = np.interp(sq, rq, rv)[si].reshape(src.shape[:2]).round().astype(np.uint8)
    return out


def _rgb(im):
    return np.asarray(im.convert("RGB"))


def change_mask(now: Image.Image, before: Image.Image, p: OverlayParams = OverlayParams()):
    """Binary change mask (uint8 0/255) at NOW's resolution, plus the brightness-matched BEFORE."""
    n = _rgb(now)
    b = _rgb(before.resize(now.size, Image.BILINEAR) if before.size != now.size else before)
    bm = match_histogram(b, n)
    g1, g2 = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (n, bm))
    w = n.shape[1]
    sigma = max(0.5, p.blur_sigma_frac * w)
    d = cv2.absdiff(cv2.GaussianBlur(g1, (0, 0), sigma), cv2.GaussianBlur(g2, (0, 0), sigma))
    m = (d >= p.threshold).astype(np.uint8) * 255
    k = max(1, int(p.open_close_frac * w)) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = [c for c in cnt if cv2.contourArea(c) >= p.min_area_frac * m.size]
    clean = np.zeros_like(m)
    cv2.drawContours(clean, keep, -1, 255, -1)
    return clean, keep, Image.fromarray(bm)


def make_overlay(now, before, p: OverlayParams = OverlayParams()):
    mask, contours, bm = change_mask(now, before, p)
    base = _rgb(now)
    ol = np.zeros_like(base)
    cv2.drawContours(ol, contours, -1, (255, 255, 255), max(1, int(p.thickness_frac * base.shape[1])))
    on = ol[..., 0] > 0
    out = base.copy()
    out[on] = (p.alpha * np.array(p.color) + (1 - p.alpha) * base[on]).round().astype(np.uint8)
    frac = float((mask > 0).mean())
    return Image.fromarray(out), {"n_regions": len(contours), "changed_fraction": frac}


def _banner(width, height, text):
    img = np.full((height, width, 3), 255, np.uint8)
    scale = height / 40.0
    th = max(1, int(scale * 2))
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    cv2.putText(img, text, ((width - tw) // 2, (height + tht) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), th, cv2.LINE_AA)
    return img


def make_side_by_side(now, before, gap_frac=0.01, banner_frac=0.06):
    """BEFORE | NOW, each under a banner; a white gap separates the panels."""
    w, h = now.size
    before = before.convert("RGB").resize((w, h), Image.BILINEAR) if before.size != now.size else before.convert("RGB")
    bh, gap = max(24, int(banner_frac * h)), max(4, int(gap_frac * w))
    canvas = np.full((bh + h, 2 * w + gap, 3), 255, np.uint8)
    canvas[bh:, :w] = _rgb(before)
    canvas[bh:, w + gap:] = _rgb(now)
    canvas[:bh, :w] = _banner(w, bh, "BEFORE")
    canvas[:bh, w + gap:] = _banner(w, bh, "NOW")
    return Image.fromarray(canvas), Layout(0, canvas.shape[1], canvas.shape[0], w + gap, bh, w, h)


def load_prompts(path=PROMPT_FILE):
    return json.loads(Path(path).read_text())


def build_request(mode, now, before, k, box_prompt, preambles=None, overlay_params=OverlayParams(), style="box"):
    """mode in MODES; now/before PIL images; style 'box': context + Week 2 box prompt (box_prompt);
    style 'change_first': context + describe/decide/box steps (box_prompt ignored).
    same_twice = format (a) with NOW as both images; single_frame = NOW only (prompt-matched control)."""
    pre = (preambles or load_prompts())
    if style == "box":
        if mode == "single_frame":
            raise ValueError("single_frame is only defined for the change_first style")
        text = pre[mode].format(k=k) + " " + box_prompt
    elif style == "change_first":
        steps = pre["single_frame_steps" if mode == "single_frame" else "change_first_steps"]
        text = pre[mode].format(k=k) + " " + steps
    else:
        raise ValueError(style)
    w, h = now.size
    if mode == "single_frame":
        return Request(mode, [now.convert("RGB")], [{"type": "image"}, {"type": "text", "text": text}],
                       Layout(0, w, h, 0, 0, w, h))
    if mode == "same_twice":
        before = now
        mode = "two_image"
    if mode == "two_image":
        content = [{"type": "text", "text": "BEFORE:"}, {"type": "image"},
                   {"type": "text", "text": "NOW:"}, {"type": "image"}, {"type": "text", "text": text}]
        return Request(mode, [before.convert("RGB"), now.convert("RGB")], content,
                       Layout(1, w, h, 0, 0, w, h), extra={"same_twice": before is now})
    if mode == "side_by_side":
        img, lay = make_side_by_side(now, before)
        return Request(mode, [img], [{"type": "image"}, {"type": "text", "text": text}], lay)
    if mode == "overlay":
        img, info = make_overlay(now, before, overlay_params)
        return Request(mode, [img], [{"type": "image"}, {"type": "text", "text": text}],
                       Layout(0, w, h, 0, 0, w, h), extra={**info, "overlay_params": asdict(overlay_params)})
    raise ValueError(mode)


def boxes_to_now(boxes, layout: Layout, input_w, input_h, now_w, now_h):
    """Map boxes from the processor's resized pixels of the supplied image to NOW's original pixels.

    Week 1/2 policy (rescale_boxes) first, then remove the NOW-panel offset; boxes are clipped to the
    NOW panel, and boxes lying outside it (e.g. in the BEFORE panel) are dropped.
    Returns (boxes, dropped_count)."""
    out, dropped = [], 0
    for x1, y1, x2, y2 in boxes:
        X1, X2 = x1 * layout.canvas_w / input_w, x2 * layout.canvas_w / input_w
        Y1, Y2 = y1 * layout.canvas_h / input_h, y2 * layout.canvas_h / input_h
        X1, X2 = X1 - layout.now_x0, X2 - layout.now_x0
        Y1, Y2 = Y1 - layout.now_y0, Y2 - layout.now_y0
        sx, sy = now_w / layout.now_w, now_h / layout.now_h
        b = [min(max(X1 * sx, 0), now_w), min(max(Y1 * sy, 0), now_h),
             min(max(X2 * sx, 0), now_w), min(max(Y2 * sy, 0), now_h)]
        if b[2] > b[0] and b[3] > b[1]:
            out.append(b)
        else:
            dropped += 1
    return out, dropped
