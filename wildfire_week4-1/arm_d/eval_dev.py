#!/usr/bin/env python3
"""Evaluate an Arm D LoRA adapter on the frozen dev manifest (strict k=3).

Writes a reference plan, per-image predictions and scores, and summaries into a
new output directory. No training or model/adapter writes are performed.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
CODE = WEEK.parent / "wildfire_week3/code"
sys.path.insert(0, str(CODE))
from wildfire.common import parse_boxes, rescale_boxes
from week3.metrics import score_record, summarize


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select_reference(row, image_root, k=3):
    """Nearest frame at or before t-k, no more than one minute earlier."""
    now_name = Path(row["image_id"]).name
    seq = image_root / row["sequence_id"]
    now = seq / now_name
    if not now.is_file():
        return {"status": "missing_now", "now_path": str(now)}
    ts = int(row["timestamp_utc"])
    candidates = []
    for path in seq.glob("*.jpg"):
        try:
            t = int(path.name.split("_", 1)[0])
        except ValueError:
            continue
        delta = ts - t
        if k * 60 <= delta <= (k + 1) * 60:
            candidates.append((delta, path.name, path))
    if not candidates:
        return {"status": "missing_reference", "now_path": str(now)}
    delta, _, before = min(candidates)
    return {"status": "exact" if delta == k * 60 else "substitute", "actual_gap_seconds": delta,
            "before_path": str(before), "before_image_id": f"figlib:{row['sequence_id']}/{before.name}",
            "now_path": str(now)}


def parse_response(raw, iw, ih, row):
    """Parse the final array following Step 3, never treating invalid as negative."""
    matches = list(re.finditer(r"(?i)step\s*3\s*:", raw))
    if len(matches) != 1:
        return {"parse_status": "missing_or_multiple_step3", "schema_compliant": False,
                "boxes_original_pixels": [], "smoke_prediction": None}
    tail = raw[matches[0].end():].strip()
    start = tail.find("[")
    if start < 0:
        return {"parse_status": "missing_json", "schema_compliant": False,
                "boxes_original_pixels": [], "smoke_prediction": None}
    try:
        value, end = json.JSONDecoder().raw_decode(tail[start:])
    except ValueError:
        return {"parse_status": "invalid_json", "schema_compliant": False,
                "boxes_original_pixels": [], "smoke_prediction": None}
    boxes, status, compliant = parse_boxes(json.dumps(value), "native")
    if status == "ok" and any(not isinstance(x, dict) or str(x.get("label", "")).lower() != "smoke" for x in value):
        status, compliant, boxes = "invalid_label", False, []
    strict = bool(compliant and not tail[:start].strip() and not tail[start + end:].strip()
                  and re.search(r"(?i)step\s*1\s*:", raw) and re.search(r"(?i)step\s*2\s*:", raw))
    projected, clipped = rescale_boxes(boxes, iw, ih, row["width"], row["height"])
    return {"parse_status": status, "schema_compliant": strict, "boxes_input_pixels": boxes,
            "boxes_original_pixels": projected, "coordinates_clipped": clipped,
            "smoke_prediction": bool(boxes) if status == "ok" else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="new directory, separate from model and adapter")
    ap.add_argument("--model", type=Path, default=Path("/scratch/csusant/wildfire/models/Qwen2.5-VL-3B-Instruct"))
    ap.add_argument("--image-root", type=Path, default=Path("/scratch/csusant/wildfire/data/figlib_full315/images"))
    ap.add_argument("--manifest", type=Path, default=WEEK / "manifests/figlib_dev400.jsonl")
    ap.add_argument("--max-pixels", type=int, default=1003520)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--plan-only", action="store_true", help="check references without loading the model")
    a = ap.parse_args()
    out = a.out.resolve()
    for protected in (a.adapter.resolve(), a.model.resolve()):
        if out == protected or protected in out.parents or out in protected.parents:
            ap.error("Output must be separate from model and adapter directories")
    if out.exists() and any(out.iterdir()):
        ap.error("Output directory must be empty; choose a fresh directory")
    out.mkdir(parents=True, exist_ok=True)
    dev = read_jsonl(a.manifest)
    if a.limit:
        dev = dev[:a.limit]
    plan = [{"image_id": r["image_id"], **select_reference(r, a.image_root)} for r in dev]
    (out / "reference_plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plan))
    status = dict(Counter(p["status"] for p in plan))
    run = {"manifest": str(a.manifest.resolve()), "manifest_sha256": hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
           "model": str(a.model.resolve()), "adapter": str(a.adapter.resolve()), "k_minutes": 3,
           "reference_policy": "at or before t-3 min, within one additional minute; skip missing",
           "max_pixels": a.max_pixels, "requested": len(dev), "reference_status": status,
           "decision_policy": "smoke inferred from valid final boxes; independent decision/box agreement unavailable"}
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run, indent=2), flush=True)
    if a.plan_only:
        return
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for evaluation")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(a.model), torch_dtype=torch.bfloat16,
             device_map={"": "cuda:0"}, attn_implementation="sdpa", local_files_only=True).eval()
    model = PeftModel.from_pretrained(model, str(a.adapter), is_trainable=False).eval()
    processor = AutoProcessor.from_pretrained(str(a.model), min_pixels=3136, max_pixels=a.max_pixels,
                                              use_fast=False, local_files_only=True)
    sample = json.loads((HERE / "provisional_dataset/week4_train_two_image.json").read_text())[0]
    template = sample["messages"][0]["content"]
    prompt = re.sub(r"was taken \d+ minutes before", "was taken 3 minutes before", template, count=1)
    if prompt == template and "was taken 3 minutes before" not in template:
        raise ValueError("Could not identify the temporal gap in the training prompt")
    prompt = prompt.replace("BEFORE:\n<image>\nNOW:\n<image>\n", "", 1)
    scores = []
    with (out / "predictions.jsonl").open("w") as predictions, (out / "scores.jsonl").open("w") as scored_file:
        for row, pair in zip(dev, plan):
            if pair["status"] not in ("exact", "substitute"):
                continue
            with Image.open(pair["before_path"]) as im:
                before = im.convert("RGB")
            with Image.open(pair["now_path"]) as im:
                now = im.convert("RGB")
            text = processor.apply_chat_template([{"role": "user", "content": [
                {"type": "text", "text": "BEFORE:\n"}, {"type": "image"},
                {"type": "text", "text": "\nNOW:\n"}, {"type": "image"},
                {"type": "text", "text": "\n" + prompt}]}], tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[before, now], return_tensors="pt", padding=True)
            grids = inputs["image_grid_thw"].tolist()
            patch = processor.image_processor.patch_size
            iw, ih = int(grids[1][2] * patch), int(grids[1][1] * patch)
            inputs = inputs.to("cuda:0")
            set_seed(42)
            started = time.time()
            with torch.inference_mode():
                tokens = model.generate(**inputs, do_sample=False, repetition_penalty=1.05, max_new_tokens=384)
            raw = processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)[0]
            parsed = parse_response(raw, iw, ih, row)
            pred = {"image_id": row["image_id"], "raw_response": raw, "input_width": iw, "input_height": ih,
                    "seconds": time.time() - started, "reference": pair, **parsed}
            score = score_record(row, pred)
            predictions.write(json.dumps(pred) + "\n"); predictions.flush()
            scored_file.write(json.dumps(score) + "\n"); scored_file.flush()
            scores.append(score)
            print(f"Scored {len(scores)}/{sum(p['status'] in ('exact', 'substitute') for p in plan)}", flush=True)
    grouped = {}
    for field in ("size_bin", "time_bin"):
        buckets = defaultdict(list)
        for score in scores:
            buckets[score[field]].append(score)
        grouped[field] = {name: summarize(items, draws=0) for name, items in sorted(buckets.items())}
    summary = {"run": run, "overall": summarize(scores, draws=2000, seed=42), "breakdowns": grouped,
               "note": "Scores cover only targets with a k=3 reference. Decision is derived from boxes, so decision/box agreement is not independently measurable."}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()
