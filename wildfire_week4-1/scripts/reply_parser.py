"""Parser for change-first replies (reasoning text, then a final JSON answer).

Contract
--------
The answer is the LAST top-level JSON value in the reply that is an array, or an object carrying
"bbox_2d". Nothing is scraped from prose, coordinates are never reordered, rescaled or repaired, and a reply
without a usable answer is reported as invalid, never as "no smoke".

Answer shapes
  []                                              no smoke                         (compliant)
  [{"bbox_2d": [x1,y1,x2,y2], "label": "smoke"}]  smoke boxes                      (compliant)
  [[x1,y1,x2,y2], ...]                            bare boxes                       (recoverable, compliant=False)
  {"bbox_2d": [x1,y1,x2,y2], ...}                 one object, no array             (recoverable, compliant=False)
Objects whose label is present and is not "smoke" are dropped and counted (`dropped_non_smoke`).

Statuses
  ok                 answer decoded, every box valid (possibly zero boxes)
  no_final_json      no decodable array / bbox_2d object anywhere in the reply
  invalid_structure  the last array/object is not an answer shape (wrong keys, wrong length, nested junk ...)
  invalid_number     a coordinate is not a finite number (strings, null, NaN, booleans)
  invalid_geometry   a box has x2 <= x1 or y2 <= y1, or a negative coordinate
  truncated_answer   an answer fragment (`"bbox_2d"`) exists that does not decode as JSON and is not part of the
                     last decoded answer, e.g. generation cut off mid-box. An earlier "[]" in the reasoning must
                     never turn a cut-off answer into "no smoke".
`smoke` is True/False only when status == "ok" (True iff at least one smoke box); otherwise None.
`final` is False when anything other than whitespace or a closing code fence follows the answer.
Boxes are in the coordinate space of the image the model saw; `to_original` maps them to original pixels
with the project's policy (scale by size ratio, clip to the image, drop boxes that clip to nothing).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

_DEC = json.JSONDecoder()
STATUSES = ("ok", "no_final_json", "invalid_structure", "invalid_number", "invalid_geometry", "truncated_answer")


@dataclass
class Parsed:
    status: str
    smoke: bool | None
    boxes: list = field(default_factory=list)
    compliant: bool = False          # exact requested schema (array of {"bbox_2d", "label"} objects)
    final: bool = False              # nothing but whitespace / a closing fence after the answer
    dropped_non_smoke: int = 0
    reasoning_chars: int = 0
    answer_text: str = ""


def _scan(text):
    """Return (start, end, value) of the last top-level decodable array / bbox_2d object, else None."""
    best, i = None, 0
    while i < len(text):
        if text[i] not in "[{":
            i += 1
            continue
        try:
            value, end = _DEC.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        # A bbox_2d object counts as an answer only when it stands alone. One sitting inside an array that
        # failed to decode (trailing comma, truncation, ...) must not be silently repaired into a box.
        inside_bracket = bool(text[:i].rstrip()) and text[:i].rstrip()[-1] in "[,"
        if isinstance(value, list) or (isinstance(value, dict) and "bbox_2d" in value and not inside_bracket):
            best = (i, end, value)
            i = end                      # skip the answer's own contents
        else:
            i += 1                       # e.g. a prose-level {"note": ...}: look inside it
    return best


def _box(item):
    """Validate one entry. Returns (box | None, status | None, is_object, is_smoke)."""
    is_obj = isinstance(item, dict)
    if is_obj:
        if "bbox_2d" not in item:
            return None, "invalid_structure", True, True
        raw = item["bbox_2d"]
        label = item.get("label")
        is_smoke = label is None or (isinstance(label, str) and label.strip().lower() == "smoke")
    else:
        raw, is_smoke = item, True
    if not isinstance(raw, list) or len(raw) != 4:
        return None, "invalid_structure", is_obj, is_smoke
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in raw):
        return None, "invalid_number", is_obj, is_smoke
    x1, y1, x2, y2 = map(float, raw)
    if min(x1, y1, x2, y2) < 0 or x2 <= x1 or y2 <= y1:
        return None, "invalid_geometry", is_obj, is_smoke
    return [x1, y1, x2, y2], None, is_obj, is_smoke


def parse_reply(text: str) -> Parsed:
    if not isinstance(text, str):
        return Parsed("no_final_json", None)
    found = _scan(text)
    if found is None:
        status = "truncated_answer" if '"bbox_2d"' in text else "no_final_json"
        return Parsed(status, None, reasoning_chars=len(text))
    start, end, value = found
    if '"bbox_2d"' in text[end:]:
        return Parsed("truncated_answer", None, reasoning_chars=start, answer_text=text[start:end])
    tail = text[end:].strip()
    final = tail.strip("`").strip() == ""
    base = dict(final=final, reasoning_chars=start, answer_text=text[start:end])
    items = value if isinstance(value, list) else [value]
    boxes, compliant, dropped = [], isinstance(value, list), 0
    for item in items:
        box, bad, is_obj, is_smoke = _box(item)
        if bad:
            return Parsed(bad, None, **base)
        compliant &= is_obj
        if is_smoke:
            boxes.append(box)
        else:
            dropped += 1
    return Parsed("ok", bool(boxes), boxes, compliant=bool(compliant), dropped_non_smoke=dropped, **base)


def to_original(boxes, input_w, input_h, width, height):
    """Map boxes from the model's image (input_w x input_h) to original pixels (width x height)."""
    if min(input_w, input_h, width, height) <= 0:
        raise ValueError("image dimensions must be positive")
    out = []
    for x1, y1, x2, y2 in boxes:
        b = [x1 * width / input_w, y1 * height / input_h, x2 * width / input_w, y2 * height / input_h]
        b = [min(max(b[0], 0), width), min(max(b[1], 0), height), min(max(b[2], 0), width), min(max(b[3], 0), height)]
        if b[2] > b[0] and b[3] > b[1]:
            out.append(b)
    return out
