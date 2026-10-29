"""Temporal image presentations and explicit original-image coordinate mapping.

No labels or annotations are read while constructing model inputs. Qwen boxes
are interpreted as absolute pixels of the processor-resized supplied image.
"""
from __future__ import annotations

import json
import math
import re

from wildfire.common import parse_boxes, strip_fence

CONDITIONS = ('two_image', 'composite', 'overlay', 'single', 'same_twice')


def _open_rgb(path):
    from PIL import Image
    with Image.open(path) as image:
        # Dataset coordinates refer to the stored image dimensions; never apply
        # an unrecorded EXIF rotation or crop.
        return image.convert('RGB')


def _histogram_match_luminance(before, now):
    """Match BEFORE's luminance CDF to NOW without using spatial labels."""
    import numpy as np
    by = np.asarray(before.convert('YCbCr'), dtype=np.uint8)[..., 0]
    ny = np.asarray(now.convert('YCbCr'), dtype=np.uint8)[..., 0]
    source_counts = np.bincount(by.ravel(), minlength=256).astype(float)
    target_counts = np.bincount(ny.ravel(), minlength=256).astype(float)
    source_levels = np.flatnonzero(source_counts)
    target_levels = np.flatnonzero(target_counts)
    source_cdf = np.cumsum(source_counts[source_levels]) / by.size
    target_cdf = np.cumsum(target_counts[target_levels]) / ny.size
    matched = np.interp(source_cdf, target_cdf, target_levels)
    lut = np.interp(np.arange(256), source_levels, matched)
    return lut[by].astype(np.float32), ny.astype(np.float32)


def render_inputs(now_path, before_path, condition, cfg):
    """Return ``(images, geometry, auxiliary_metadata)`` for one example.

    Images are PIL RGB objects before model preprocessing. Geometry is entirely
    JSON-serializable; ``now_panel`` is a rectangle in the relevant *supplied*
    input image. The inference code must pass actual processor dimensions to
    :func:`project_boxes`, not guessed dimensions from the pixel cap.
    """
    if condition not in CONDITIONS:
        raise ValueError(f'Unknown temporal condition: {condition}')
    from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
    now = _open_rgb(now_path)
    nw, nh = now.size
    aux = {'presentation_version': 'week3_temporal_v1',
           'uses_ground_truth': False, 'reference_resized': False}
    geometry = {'condition': condition, 'original_now_size': [nw, nh],
                'now_image_index': 0, 'now_panel': [0, 0, nw, nh],
                'coordinate_frame': 'processor_resized_absolute_pixels'}
    if condition == 'single':
        images = [now]
    elif condition == 'same_twice':
        images = [now.copy(), now]
        geometry['now_image_index'] = 1
        aux['reference_is_current_frame'] = True
    else:
        if before_path is None:
            raise ValueError(f'{condition} requires an eligible BEFORE frame')
        before = _open_rgb(before_path)
        aux['original_before_size'] = list(before.size)
        if condition == 'two_image':
            # Preserve the native resolution/aspect ratio of each separate input.
            images = [before, now]
            geometry['now_image_index'] = 1
        elif condition == 'composite':
            # The entire NOW frame is kept. BEFORE is fitted, never cropped, in
            # an equal-size pane. The model processor applies the declared common
            # min/max-pixel policy to this complete composite afterwards.
            header = max(28, int(cfg.get('composite_header_pixels', 56)))
            canvas = Image.new('RGB', (2 * nw, nh + header), (24, 24, 24))
            fitted = ImageOps.contain(before, (nw, nh), Image.Resampling.LANCZOS)
            bx, by = (nw - fitted.width) // 2, header + (nh - fitted.height) // 2
            canvas.paste(fitted, (bx, by)); canvas.paste(now, (nw, header))
            draw = ImageDraw.Draw(canvas)
            try:
                font = ImageFont.truetype('DejaVuSans.ttf', max(14, int(header * .58)))
            except OSError:
                font = ImageFont.load_default()
            draw.text((10, 4), 'BEFORE', fill='white', font=font)
            draw.text((nw + 10, 4), 'NOW', fill='white', font=font)
            images = [canvas]
            geometry['now_panel'] = [nw, header, 2 * nw, nh + header]
            geometry['before_panel'] = [bx, by, bx + fitted.width, by + fitted.height]
            geometry['label_strip_pixels'] = header
            aux['reference_resized'] = fitted.size != before.size
            aux['reference_render_size'] = list(fitted.size)
            aux['reference_letterboxed'] = fitted.size != now.size
        elif condition == 'overlay':
            import numpy as np
            if before.size != now.size:
                # No registration is inferred. Explicitly record this elementary
                # size alignment so motion/crop changes remain a limitation.
                before = before.resize(now.size, Image.Resampling.BILINEAR)
                aux['reference_resized'] = True
                aux['reference_resize_method'] = 'bilinear_to_now_dimensions'
            matched_y, now_y = _histogram_match_luminance(before, now)
            difference = np.abs(now_y - matched_y)
            minimum = float(cfg.get('overlay_threshold', 20.0))
            percentile = float(cfg.get('overlay_percentile', 95.0))
            alpha = float(cfg.get('overlay_alpha', .55))
            if not (0 <= minimum <= 255 and 0 <= percentile <= 100 and 0 <= alpha <= 1):
                raise ValueError('Invalid fixed overlay threshold, percentile, or alpha')
            threshold = max(minimum, float(np.percentile(difference, percentile)))
            # A strict positive difference is required even if threshold is zero.
            binary = ((difference >= threshold) & (difference > 0)).astype(np.uint8) * 255
            mask = Image.fromarray(binary, mode='L')
            # A fixed 3x3 opening removes isolated pixels. Contours are outlined,
            # not filled, so the original plume texture stays visible.
            cleaned = mask.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
            eroded = cleaned.filter(ImageFilter.MinFilter(3))
            boundary = np.maximum(np.asarray(cleaned, dtype=np.int16) -
                                  np.asarray(eroded, dtype=np.int16), 0).astype(np.uint8)
            edge = Image.fromarray(boundary, mode='L').filter(ImageFilter.MaxFilter(3))
            edge_array = np.asarray(edge, dtype=np.uint8)
            tint = Image.new('RGBA', now.size, (255, 96, 0, 0))
            tint.putalpha(Image.fromarray((edge_array.astype(float) * alpha).astype(np.uint8), mode='L'))
            images = [Image.alpha_composite(now.convert('RGBA'), tint).convert('RGB')]
            aux.update({'brightness_matching': 'global_luminance_histogram_cdf',
                        'difference_units': 'absolute_Y_channel_0_to_255',
                        'threshold_policy': 'max(fixed_minimum, per_pair_percentile)',
                        'threshold_minimum': minimum, 'threshold_percentile': percentile,
                        'effective_threshold': threshold, 'outline_alpha': alpha,
                        'changed_pixel_fraction': float(np.mean(binary > 0)),
                        'outlined_pixel_fraction': float(np.mean(edge_array > 0)),
                        'morphology': '3x3_opening_then_3x3_outline_dilation',
                        'registration': 'none; fixed-camera assumption'})
    geometry['input_sizes'] = [list(image.size) for image in images]
    return images, geometry, aux


def prompt(condition, geometry):
    """One controlled reasoning template with condition-specific visual context."""
    if condition not in CONDITIONS:
        raise ValueError(f'Unknown temporal condition: {condition}')
    if condition in ('two_image', 'same_twice'):
        presentation = (
            'Two images are supplied in order: image 1 is BEFORE and image 2 is NOW. '
            'Compare the same scene across these images. Localize smoke only in NOW. '
            'All output coordinates must refer to image 2 (NOW), not image 1.')
    elif condition == 'composite':
        presentation = (
            'One side-by-side composite is supplied: the left pane is labeled BEFORE '
            'and the right pane is labeled NOW. Compare the same scene across these panes. '
            'Localize smoke only in the right NOW pane, excluding the label strip. '
            'Output coordinates in the full composite image coordinate system, including '
            'the offset of the right pane and its label strip; do not use coordinates '
            'relative to the right pane alone.')
    elif condition == 'overlay':
        presentation = (
            'The supplied image is NOW with orange outlines highlighting changes from '
            'BEFORE after global brightness matching. The outlines are an automatic '
            'difference visualization, not smoke labels, and may include noise. '
            'Describe apparent new or growing regions using the NOW image and outlines. '
            'Localize smoke only in this NOW image; never box the outlines merely because '
            'they are colored.')
    else:
        presentation = (
            'Only the NOW image is supplied; no BEFORE image is available. Use the same '
            'change-first analysis below, but state that actual temporal change cannot '
            'be verified from this single image. Describe only visible features that '
            'could indicate an appearing or growing plume. Localize smoke in NOW.')
    return (
        presentation + '\n\n'
        'First describe what appeared or grew, or what visible evidence supports a '
        'possible emerging plume. Then decide whether the NOW image contains visible '
        'smoke. Smoke may rise from a fixed point near the ground and expand; confusers '
        'include cloud, fog, haze, dust, and glare, which may drift or change uniformly. '
        'These cues are evidence, not guarantees. Persistent smoke still counts as '
        'smoke even when little changed. Do not infer absent details. Give a short '
        'evidence-based explanation, then finish with exactly these two labeled lines:\n'
        'SMOKE_PRESENT: true or false\n'
        'FINAL_JSON: [{"bbox_2d": [x1, y1, x2, y2], "label": "smoke"}]\n'
        'Replace the example with the tightest reasonable boxes for all visible smoke '
        'plumes, or [] if no smoke is visible. Use absolute pixel coordinates in the '
        'processor-resized supplied image indicated above, with top-left and bottom-right '
        'corners. Do not use normalized 0–1 or 0–1000 coordinates. If SMOKE_PRESENT is '
        'false, the final list must be empty. Do not put commentary after FINAL_JSON.')


def parse_response(raw):
    """Parse explicit final fields, keeping raw text and reasoning intact.

    A damaged/missing final field is never interpreted as a smoke-free answer.
    Recoverable box schemas are flagged separately from strictly native schemas.
    """
    if not isinstance(raw, str):
        raise TypeError('Model response must be text')
    text = raw.strip()
    result = {'raw_response': raw, 'reasoning_text': text, 'raw_reasoning': text,
              'boxes': [], 'parse_status': 'missing_final_json',
              'schema_compliant': False, 'class_prediction': None,
              'classification_status': 'missing_smoke_present',
              'decision_box_consistent': None}
    finals = list(re.finditer(r'(?im)^\s*FINAL_JSON\s*:', text))
    prefix = text[:finals[0].start()] if finals else text
    markers = list(re.finditer(r'(?im)^\s*SMOKE_PRESENT\s*:', prefix))
    decisions = list(re.finditer(r'(?im)^\s*SMOKE_PRESENT\s*:\s*(true|false)\s*$', prefix))
    if len(markers) > 1:
        result['classification_status'] = 'multiple_smoke_present'
    elif len(markers) == 1 and len(decisions) == 1:
        result['class_prediction'] = decisions[0].group(1).lower() == 'true'
        result['classification_status'] = 'ok'
    elif markers:
        result['classification_status'] = 'invalid_smoke_present'
    reasoning = re.sub(r'(?im)^\s*SMOKE_PRESENT\s*:[^\n]*\n?', '', prefix).strip()
    result['reasoning_text'] = result['raw_reasoning'] = reasoning
    if len(finals) != 1:
        if len(finals) > 1:
            result['parse_status'] = 'multiple_final_json'
        return result
    payload = text[finals[0].end():].strip()
    result['final_json_text'] = payload
    boxes, status, compliant = parse_boxes(payload, 'native')
    if status == 'ok':
        value = json.loads(strip_fence(payload))
        objects = [value] if isinstance(value, dict) else value
        for obj in objects:
            if isinstance(obj, dict):
                label = obj.get('label')
                if label is None:
                    compliant = False  # recover coordinates, record schema deviation
                elif not isinstance(label, str) or label.strip().lower() != 'smoke':
                    status, boxes, compliant = 'invalid_label', [], False
                    break
                elif label != 'smoke':
                    compliant = False
    result.update(boxes=boxes, parse_status=status, schema_compliant=compliant)
    if status == 'ok' and result['class_prediction'] is not None:
        result['decision_box_consistent'] = result['class_prediction'] == bool(boxes)
    return result


def project_boxes(boxes, geometry, processed_sizes):
    """Map processor-space predictions to original NOW-image coordinates.

    Predictions outside a composite's NOW image are rejected. Predictions that
    partially cross into BEFORE, labels, or padding are clipped to NOW and logged.
    """
    source_sizes = geometry['input_sizes']
    if len(processed_sizes) != len(source_sizes):
        raise ValueError('Actual processor image count does not match supplied inputs')
    index = int(geometry['now_image_index'])
    if index < 0 or index >= len(source_sizes):
        raise ValueError('Invalid NOW image index')
    sw, sh = map(float, source_sizes[index]); pw, ph = map(float, processed_sizes[index])
    nw, nh = map(float, geometry['original_now_size'])
    x0, y0, x1, y1 = map(float, geometry['now_panel'])
    dimensions = [sw, sh, pw, ph, nw, nh, x1 - x0, y1 - y0]
    if any(not math.isfinite(v) or v <= 0 for v in dimensions):
        raise ValueError('All original, supplied, processor, and NOW-panel dimensions must be positive')
    if not (0 <= x0 < x1 <= sw and 0 <= y0 < y1 <= sh):
        raise ValueError('NOW panel must be contained in supplied image')
    flags = {'coordinates_clipped': False, 'rejected_box_count': 0,
             'rejected_reasons': [], 'projection': 'processor_to_supplied_to_original_now',
             'processed_sizes': [list(s) for s in processed_sizes],
             'now_image_index': index}
    output = []
    for number, box in enumerate(boxes):
        if len(box) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                                not math.isfinite(v) for v in box):
            raise ValueError('Cannot project malformed coordinates')
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('Cannot project reversed or zero-area box')
        supplied = [box[0] * sw / pw, box[1] * sh / ph,
                    box[2] * sw / pw, box[3] * sh / ph]
        clipped = [max(x0, min(x1, supplied[0])), max(y0, min(y1, supplied[1])),
                   max(x0, min(x1, supplied[2])), max(y0, min(y1, supplied[3]))]
        changed = any(abs(a - b) > 1e-9 for a, b in zip(supplied, clipped))
        flags['coordinates_clipped'] |= changed
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            flags['rejected_box_count'] += 1
            flags['rejected_reasons'].append({'box_index': number, 'reason': 'outside_now_panel'})
            continue
        output.append([(clipped[0] - x0) * nw / (x1 - x0),
                       (clipped[1] - y0) * nh / (y1 - y0),
                       (clipped[2] - x0) * nw / (x1 - x0),
                       (clipped[3] - y0) * nh / (y1 - y0)])
    return output, flags
