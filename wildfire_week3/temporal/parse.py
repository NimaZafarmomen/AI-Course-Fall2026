"""Parse change-first replies: reasoning text, then a final JSON array of bbox_2d objects (or []).

The last decodable JSON array in the reply is the answer. Nothing is scraped from prose, coordinates are
never reordered or rescaled, and a reply without a final array is reported as invalid, never as 'no smoke'.
Statuses: ok | no_final_json | invalid_structure | invalid_number | invalid_geometry
`final` is False when text follows the array (logged, boxes still used, like Week 1's recoverable schema notes).
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "wildfire_week2"))
from wildfire.common import parse_boxes

_DEC = json.JSONDecoder()


def last_json_array(text):
    """Return (array_text, trailing_text) for the last '[' that starts a complete JSON array, else None."""
    best = None
    i = text.find("[")
    while i != -1:
        try:
            value, end = _DEC.raw_decode(text, i)
            if isinstance(value, list):
                best = (text[i:end], text[end:])
                i = text.find("[", end)        # skip the array's own contents
                continue
        except ValueError:
            pass
        i = text.find("[", i + 1)
    return best


def parse_change_first(raw):
    """Return (boxes, status, final_array, reasoning_chars)."""
    found = last_json_array(raw)
    if found is None:
        return [], "no_final_json", False, len(raw)
    arr, tail = found
    boxes, status, _ = parse_boxes(arr, "native")
    final = tail.strip().strip("`").strip() == ""
    return boxes, status, final, len(raw) - len(arr) - len(tail)
