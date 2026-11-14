#!/usr/bin/env python3
"""Evaluate single-image native detection on the frozen 400-image dev set, with or without the change hint (Arm E).

  --hint none    plain single-image native prompt (control)
  --hint change  native prompt + hint_text(change_regions(BEFORE, NOW)) from change_hint.py (Arm E)
  --adapter DIR  optional LoRA adapter (after training); omit for zero-shot
The hint uses the same function as training export. NOW coordinates = the NOW grid the model receives.
Reference frame: the k=3 minute pair from dev_pairs.jsonl; if a target has none, fall back in the order 1, 5, 10.
"""
import argparse, json, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEQ = Path("/scratch/mengelh/Wildfire VLM/data/figlib/seq")
MODEL = Path("/scratch/mengelh/Wildfire VLM/models/Qwen2.5-VL-3B-Instruct")
sys.path.insert(0, str(HERE))
import change_hint as H


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="extracted week4_finish results dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hint", choices=("none", "change"), required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "reference_code")); sys.path.insert(0, str(root / "reference_code/vendor"))
    import clean_infer as engine
    import metrics_core as M
    from wildfire.infer import task_generation_config
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed

    prompt0 = json.load(open(root / "reference_code/prepared/clean_temporal_test_protocol.json"))["original_prompts"]["native"]
    dev = rows(root / "reference_code/prepared/dev_manifest.jsonl")
    if a.limit:
        dev = dev[: a.limit]
    pairs = {}
    for r in rows(root / "reference_code/prepared/dev_pairs.jsonl"):
        if r["status"] != "skip":
            pairs[(r["image_id"], r["k"])] = r
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL), torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).eval()
    processor = AutoProcessor.from_pretrained(str(MODEL), min_pixels=3136, max_pixels=12845056, use_fast=False)
    base_model = model.base_model.model if a.adapter else model
    gen, _ = task_generation_config(base_model.generation_config, 0.0, 1.05, 384)
    patch = getattr(processor.image_processor, "patch_size", 14)
    pred_path = out / "predictions.jsonl"
    done = {json.loads(l)["image_id"] for l in open(pred_path)} if pred_path.exists() else set()
    scored = []
    for n, g in enumerate(dev, 1):
        if g["image_id"] in done:
            continue
        with Image.open(SEQ / g["sequence_id"] / Path(g["image_id"]).name) as im:
            now = im.convert("RGB")
        def build(text_prompt):
            t = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text_prompt}]}],
                                              tokenize=False, add_generation_prompt=True)
            return processor(text=[t], images=[now], return_tensors="pt", padding=True)
        inp = build(prompt0)
        grid = inp["image_grid_thw"].tolist()[0]
        iw, ih = int(grid[2] * patch), int(grid[1] * patch)
        extra = {}
        if a.hint == "change":
            k = next((k for k in (3, 1, 5, 10) if (g["image_id"], k) in pairs), None)
            if k is None:      # no usable reference at any gap: plain prompt, no hint (counted in the summary)
                extra = {"hint_boxes": None, "hint_k": None}
            else:
                pr = pairs[(g["image_id"], k)]
                with Image.open(SEQ / g["sequence_id"] / Path(pr["before_image_id"]).name) as bi:
                    before = bi.convert("RGB")
                boxes, text = H.make_hint(before, now, (iw, ih))
                inp = build(prompt0 + "\n" + text)
                extra = {"hint_boxes": boxes, "hint_k": k}
        set_seed(42)
        inp = inp.to("cuda:0")
        s = time.time()
        with torch.inference_mode():
            o = model.generate(**inp, generation_config=gen)
        tok = o[:, inp.input_ids.shape[1]:]
        raw = processor.batch_decode(tok, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        parsed = engine.parse_response(raw, "native", iw, ih, g["width"], g["height"])
        rec = {"image_id": g["image_id"], "raw_response": raw, "input_width": iw, "input_height": ih,
               "seconds": time.time() - s, **extra, **parsed}
        with open(pred_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if n % 50 == 0:
            print(n, len(dev), flush=True)
    preds = {r["image_id"]: r for r in rows(pred_path)}
    for g in dev:
        p = dict(preds[g["image_id"]])
        p["smoke_prediction"] = bool(p.get("boxes_original_pixels")) if p.get("parse_status") == "ok" else None
        scored.append(M.score_record(g, p))
    pos = [r for r in scored if r["smoke"]]; neg = [r for r in scored if not r["smoke"]]
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    summary = {"hint": a.hint, "adapter": a.adapter or None, "n": len(scored), "positives": len(pos), "negatives": len(neg),
               "accuracy": mean([r["classification_correct"] for r in scored]),
               "smoke_recall": mean([r["true_positive"] for r in pos]),
               "false_alarms": f"{sum(r['false_alarm'] for r in neg)} / {len(neg)}",
               "false_alarm_rate": mean([r["false_alarm"] for r in neg]),
               "positive_miou": mean([r["iou"] or 0.0 for r in pos]),
               "localization_hit_rate": mean([bool(r["localization_hit"]) for r in pos]),
               "invalid_replies": sum(r["bbox_invalid"] for r in scored),
               "targets_without_reference_no_hint": sum(1 for p in preds.values() if "hint_k" in p and p["hint_k"] is None),
               "hint_k_counts": dict(Counter(str(p.get("hint_k")) for p in preds.values()))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
