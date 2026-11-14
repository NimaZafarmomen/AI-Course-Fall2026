#!/usr/bin/env python3
"""Re-mine pre-plume training pairs with the SINGLE-IMAGE 3B native prompt (NOW image only).

Same pairs, split, model revision, resolution cap (12,845,056 px), greedy decoding, repetition penalty 1.05,
384 new tokens and parser as the single-image baseline in the Week 4 clean test. The only change from the first
mining pass (which fed BEFORE+NOW) is that the model sees NOW alone, so a false alarm is a single-image false alarm.
A reply is a hard negative iff it parses ok with at least one box (pre-plume NOW => any box is a false alarm).

  python mine_single_image.py --root <extracted week4_finish dir> --out mining_single [--limit N]
Resumable: finished pair_ids in <out>/predictions.jsonl are skipped.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

SEQ = Path("/scratch/mengelh/Wildfire VLM/data/figlib/seq")
MODEL = Path("/scratch/mengelh/Wildfire VLM/models/Qwen2.5-VL-3B-Instruct")


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "reference_code"))
    sys.path.insert(0, str(root / "reference_code/vendor"))
    import clean_infer as engine
    from wildfire.infer import task_generation_config
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed

    prompt = json.load(open(root / "reference_code/prepared/clean_temporal_test_protocol.json"))["original_prompts"]["native"]
    idx = {r["image_id"]: r for r in rows(root / "inputs/frames.jsonl")}
    pairs = rows(root / "inputs/negative_pairs.jsonl")[a.shard::a.shards]
    if a.limit:
        pairs = pairs[: a.limit]
    pred = out / f"predictions_{a.shard}.jsonl"
    done = {json.loads(l)["pair_id"] for l in open(pred)} if pred.exists() else set()

    min_px, max_px = 3136, 12845056
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL), torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
    processor = AutoProcessor.from_pretrained(str(MODEL), min_pixels=min_px, max_pixels=max_px, use_fast=False)
    gen, _ = task_generation_config(model.generation_config, 0.0, 1.05, 384)
    (out / "run.json").write_text(json.dumps({
        "condition": "single_image_native_NOW_only", "prompt": prompt, "model": str(MODEL), "min_pixels": min_px,
        "max_pixels": max_px, "generation": gen.to_dict(), "pairs": len(pairs), "test_images": 0}, indent=1, default=str))
    patch = getattr(processor.image_processor, "patch_size", 14)
    t0 = time.time()
    for n, p in enumerate(pairs, 1):
        if p["pair_id"] in done:
            continue
        b = idx[p["now"]]
        assert b["minutes_since_visible_plume"] < 0 and b["split"] in ("train", "val"), "not a pre-plume train/val NOW"
        path = SEQ / b["sequence_id"] / Path(b["image_id"]).name
        with Image.open(path) as im:
            im = im.convert("RGB")
            assert im.size == (b["width"], b["height"])
            set_seed(42)
            text = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
                                                 tokenize=False, add_generation_prompt=True)
            inp = processor(text=[text], images=[im], return_tensors="pt", padding=True)
        g = inp["image_grid_thw"].tolist()[0]
        iw, ih = int(g[2] * patch), int(g[1] * patch)
        inp = inp.to("cuda:0")
        s = time.time()
        with torch.inference_mode():
            o = model.generate(**inp, generation_config=gen)
        tok = o[:, inp.input_ids.shape[1]:]
        raw = processor.batch_decode(tok, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        parsed = engine.parse_response(raw, "native", iw, ih, b["width"], b["height"])
        rec = {**p, "raw_response": raw, "parsed": parsed, "input_width": iw, "input_height": ih,
               "at_token_limit": bool(tok.shape[1] >= 384), "seconds": time.time() - s,
               "hard_negative": bool(parsed.get("boxes_original_pixels")) and parsed.get("parse_status") == "ok"}
        with open(pred, "a") as f:
            f.write(json.dumps(rec) + "\n"); f.flush()
        if n % 25 == 0 or n == len(pairs):
            print(f"{n}/{len(pairs)} {(time.time()-t0)/n:.1f}s/pair", flush=True)
        del inp, o, tok


if __name__ == "__main__":
    main()
