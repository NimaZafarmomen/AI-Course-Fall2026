"""50 hand-written replies for scripts/reply_parser.py.

Every expectation below was written by hand from the parser contract (see the module docstring), not
generated from parser output. Run:  python tests/test_reply_parser.py   (writes tests/reply_parser_results.json)
or:  pytest tests/test_reply_parser.py
Each case: (name, reply, status, boxes, extras) where extras may set compliant / final / dropped
(defaults: compliant=True for ok replies made of bbox_2d objects, final=True, dropped=0).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from reply_parser import parse_reply, to_original  # noqa: E402

S1 = 'Step 1: A new grey region has appeared in the lower left of NOW. Step 2: It rises from a fixed point and widens, so it is smoke. Step 3: '
B = lambda *b: [[float(v) for v in x] for x in b]
J = '[{"bbox_2d": [10, 20, 30, 40], "label": "smoke"}]'

CASES = [
    # --- well-formed replies ------------------------------------------------------------------
    ("01 one smoke box", S1 + J, "ok", B([10, 20, 30, 40]), {}),
    ("02 empty array", "Step 1: Nothing new appeared. Step 2: n/a. Step 3: []", "ok", [], {}),
    ("03 two boxes", S1 + '[{"bbox_2d": [10, 20, 30, 40], "label": "smoke"}, {"bbox_2d": [100, 110, 150, 190], "label": "smoke"}]',
     "ok", B([10, 20, 30, 40], [100, 110, 150, 190]), {}),
    ("04 json code fence", "Reasoning here.\n```json\n" + J + "\n```", "ok", B([10, 20, 30, 40]), {}),
    ("05 plain code fence", "Reasoning here.\n```\n" + J + "\n```\n", "ok", B([10, 20, 30, 40]), {}),
    ("06 empty array in fence", "Nothing changed.\n```json\n[]\n```", "ok", [], {}),
    ("07 float coordinates", S1 + '[{"bbox_2d": [10.5, 20.25, 30.75, 40.5], "label": "smoke"}]', "ok", B([10.5, 20.25, 30.75, 40.5]), {}),
    ("08 scientific notation", S1 + '[{"bbox_2d": [1e1, 2e1, 3e1, 4e1], "label": "smoke"}]', "ok", B([10, 20, 30, 40]), {}),
    ("09 box far outside any image is still valid", S1 + '[{"bbox_2d": [5000, 6000, 7000, 8000], "label": "smoke"}]', "ok", B([5000, 6000, 7000, 8000]), {}),
    ("10 extra keys ignored", S1 + '[{"bbox_2d": [1, 2, 3, 4], "label": "smoke", "confidence": 0.9}]', "ok", B([1, 2, 3, 4]), {}),
    ("11 label missing is kept", S1 + '[{"bbox_2d": [1, 2, 3, 4]}]', "ok", B([1, 2, 3, 4]), {}),
    ("12 label null is kept", S1 + '[{"bbox_2d": [1, 2, 3, 4], "label": null}]', "ok", B([1, 2, 3, 4]), {}),
    ("13 label Smoke (case)", S1 + '[{"bbox_2d": [1, 2, 3, 4], "label": "Smoke"}]', "ok", B([1, 2, 3, 4]), {}),
    ("14 unicode prose", "Schritt 1 – 新しい領域が現れた。Step 3: " + J, "ok", B([10, 20, 30, 40]), {}),
    ("15 whitespace after answer", S1 + J + "\n\n   \n", "ok", B([10, 20, 30, 40]), {}),
    # --- recoverable schema deviations ---------------------------------------------------------
    ("16 bare box lists", S1 + "[[10, 20, 30, 40], [50, 60, 70, 80]]", "ok", B([10, 20, 30, 40], [50, 60, 70, 80]), {"compliant": False}),
    ("17 single object, no array", S1 + '{"bbox_2d": [10, 20, 30, 40], "label": "smoke"}', "ok", B([10, 20, 30, 40]), {"compliant": False}),
    ("18 single object with other label", S1 + '{"bbox_2d": [10, 20, 30, 40], "label": "haze"}', "ok", [], {"compliant": False, "dropped": 1}),
    ("19 non-smoke label dropped", "Step 3: " + '[{"bbox_2d": [10, 20, 30, 40], "label": "cloud"}]', "ok", [], {"dropped": 1}),
    ("20 mixed smoke and cloud", "Step 3: " + '[{"bbox_2d": [10, 20, 30, 40], "label": "smoke"}, {"bbox_2d": [60, 60, 90, 90], "label": "cloud"}]',
     "ok", B([10, 20, 30, 40]), {"dropped": 1}),
    ("21 empty-string label dropped", "Step 3: " + '[{"bbox_2d": [10, 20, 30, 40], "label": ""}]', "ok", [], {"dropped": 1}),
    ("22 text after the answer", S1 + J + " I am fairly confident about this.", "ok", B([10, 20, 30, 40]), {"final": False}),
    # --- last answer wins, prose brackets do not matter ----------------------------------------
    ("23 earlier [] then box", "At first I thought []. On a closer look: " + J, "ok", B([10, 20, 30, 40]), {}),
    ("24 earlier box then []", 'First guess [{"bbox_2d": [1, 2, 3, 4], "label": "smoke"}] was a cloud. Final: []', "ok", [], {}),
    ("25 prose brackets before answer", "[Step 1] new region. [Step 2] smoke. [Step 3] " + J, "ok", B([10, 20, 30, 40]), {}),
    ("26 answer sentence ending in []", "Step 3: The final answer is []", "ok", [], {}),
    ("27 prose object before answer", 'I noted {"region": "left"} earlier. ' + J, "ok", B([10, 20, 30, 40]), {}),
    # --- no usable answer: never read as 'no smoke' ---------------------------------------------
    ("28 prose only", "There is no smoke in this image.", "no_final_json", [], {}),
    ("29 empty reply", "", "no_final_json", [], {}),
    ("30 whitespace reply", "  \n ", "no_final_json", [], {}),
    ("31 classification word only", "False", "no_final_json", [], {}),
    ("32 object without bbox_2d", 'Answer: {"smoke": true}', "no_final_json", [], {}),
    ("33 steps but no step 3 json", "Step 1: nothing new. Step 2: nothing to classify.", "no_final_json", [], {}),
    ("34 cut off inside first box", 'Step 3: [{"bbox_2d": [10, 20, 30', "truncated_answer", [], {}),
    ("35 earlier [] then cut-off box", 'Earlier I noted []. Final: [{"bbox_2d": [10, 20,', "truncated_answer", [], {}),
    ("36 complete box then cut-off second", 'Step 3: [{"bbox_2d": [1, 2, 3, 4], "label": "smoke"}, {"bbox_2d": [5, 6,', "truncated_answer", [], {}),
    ("37 single-quoted python repr", "Step 3: [{'bbox_2d': [1, 2, 3, 4], 'label': 'smoke'}]", "invalid_structure", [], {}),
    ("38 trailing comma is not repaired", 'Step 3: [{"bbox_2d": [1, 2, 3, 4], "label": "smoke"},]', "invalid_structure", [], {}),  # first run expected truncated_answer and got ok+box (silent repair); parser fixed, see README
    # --- invalid structure / numbers / geometry --------------------------------------------------
    ("39 wrong key box", 'Step 3: [{"box": [1, 2, 3, 4], "label": "smoke"}]', "invalid_structure", [], {}),
    ("40 three coordinates", 'Step 3: [{"bbox_2d": [1, 2, 3], "label": "smoke"}]', "invalid_structure", [], {}),
    ("41 five coordinates", 'Step 3: [{"bbox_2d": [1, 2, 3, 4, 5], "label": "smoke"}]', "invalid_structure", [], {}),
    ("42 array of strings", 'Step 3: ["smoke"]', "invalid_structure", [], {}),
    ("43 flat four numbers in prose", "The region spans [10, 20, 30, 40] roughly.", "invalid_structure", [], {}),
    ("44 doubly nested box", "Step 3: [[[1, 2, 3, 4]]]", "invalid_structure", [], {}),
    ("45 string coordinates", 'Step 3: [{"bbox_2d": ["10", "20", "30", "40"], "label": "smoke"}]', "invalid_number", [], {}),
    ("46 null coordinate", 'Step 3: [{"bbox_2d": [10, null, 30, 40], "label": "smoke"}]', "invalid_number", [], {}),
    ("47 boolean coordinate", 'Step 3: [{"bbox_2d": [true, 20, 30, 40], "label": "smoke"}]', "invalid_number", [], {}),
    ("48 NaN coordinate", 'Step 3: [{"bbox_2d": [NaN, 20, 30, 40], "label": "smoke"}]', "invalid_number", [], {}),
    ("49 x2 before x1", 'Step 3: [{"bbox_2d": [30, 20, 10, 40], "label": "smoke"}]', "invalid_geometry", [], {}),
    ("50 one bad box voids the reply", 'Step 3: [{"bbox_2d": [1, 2, 3, 4], "label": "smoke"}, {"bbox_2d": [9, 9, 9, 12], "label": "smoke"}]',
     "invalid_geometry", [], {}),
]
assert len(CASES) == 50 and len({c[0] for c in CASES}) == 50


def check(case):
    name, reply, status, boxes, extra = case
    p = parse_reply(reply)
    errs = []
    if p.status != status:
        errs.append(f"status {p.status!r} != {status!r}")
    want_smoke = (len(boxes) > 0) if status == "ok" else None
    if p.smoke is not want_smoke:
        errs.append(f"smoke {p.smoke!r} != {want_smoke!r}")
    if p.boxes != boxes:
        errs.append(f"boxes {p.boxes} != {boxes}")
    if status == "ok":
        if p.compliant != extra.get("compliant", True):
            errs.append(f"compliant {p.compliant} != {extra.get('compliant', True)}")
        if p.final != extra.get("final", True):
            errs.append(f"final {p.final} != {extra.get('final', True)}")
        if p.dropped_non_smoke != extra.get("dropped", 0):
            errs.append(f"dropped {p.dropped_non_smoke} != {extra.get('dropped', 0)}")
    return errs


def test_all_cases():
    failures = {c[0]: check(c) for c in CASES if check(c)}
    assert not failures, failures


def test_to_original():
    # model saw 1148x868 of a 2048x1536 frame: scale, clip, drop boxes that clip to nothing
    out = to_original([[0, 0, 574, 434], [1100, 800, 1300, 900], [1200, 10, 1300, 20]], 1148, 868, 2048, 1536)
    assert out[0] == [0.0, 0.0, 1024.0, 768.0]
    assert out[1][2] == 2048.0 and out[1][3] == 1536.0
    assert len(out) == 2


if __name__ == "__main__":
    rows, bad = [], 0
    for c in CASES:
        errs = check(c)
        bad += bool(errs)
        rows.append({"case": c[0], "expected_status": c[2], "pass": not errs, "errors": errs})
    cat = {}
    for r in rows:
        d = cat.setdefault(r["expected_status"], [0, 0])
        d[0] += r["pass"]; d[1] += 1
    summary = {"cases": len(rows), "passed": len(rows) - bad, "failed": bad,
               "by_expected_status": {k: f"{v[0]}/{v[1]}" for k, v in cat.items()}, "results": rows}
    (HERE / "reply_parser_results.json").write_text(json.dumps(summary, indent=1))
    print(f"{summary['passed']}/{summary['cases']} passed", summary["by_expected_status"])
    for r in rows:
        if not r["pass"]:
            print("FAIL", r["case"], r["errors"])
    test_to_original()
    print("to_original ok")
    sys.exit(1 if bad else 0)
