#!/usr/bin/env python3
"""Zero-shot temporal inference on the frozen 500 (Week 3). Greedy by default.

One model, one input mode (two_image | side_by_side | overlay), one k. Reuses the Week 2 decoding
config, checkpointing/resume and parsing; resolution policy (min/max pixels) and the
processor-pixels -> original-pixels mapping are unchanged. Boxes are reported in NOW's original pixels.

Usage (GPU node):
  python infer_temporal.py --pairs outputs/temporal/pairs_k5.jsonl --mode overlay --model 3b \
      --output runs/temporal/3b_overlay_k5 [--prompt smokebench native] [--offline]
  --dry-run builds every request without a GPU or model (writes nothing but a count).
"""
import argparse, json, os, sys, time, platform, importlib.metadata
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "wildfire_week2"))
from PIL import Image
from wildfire.common import digest, parse_boxes, sha256_file, write_json
from wildfire.infer import (MODELS, task_generation_config, decoding_signature, append_response,
                            recover_jsonl, run_lock)
from temporal.inputs import MODES, STYLES, build_request, boxes_to_now, load_prompts
from temporal.parse import parse_change_first


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", required=True); p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--model", choices=list(MODELS), required=True); p.add_argument("--output", required=True)
    p.add_argument("--prompt", nargs="+", choices=["smokebench", "native"], default=["smokebench", "native"])
    p.add_argument("--prompts", default=str(HERE.parent / "wildfire_week2/data/prompts/prompts.json"))
    p.add_argument("--temporal-prompts", default=str(HERE / "prompts/temporal_prompts.json"))
    p.add_argument("--manifest", default=str(HERE.parent / "wildfire_week2/manifests/figlib500.jsonl"))
    p.add_argument("--model-path", help="local snapshot dir to load instead of the Hub id");
    p.add_argument("--revision", default="main"); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--max-pixels", type=int, default=16384 * 28 * 28)
    p.add_argument("--min-pixels", type=int, default=4 * 28 * 28)
    p.add_argument("--style", choices=STYLES, default="box", help="box: Week 2 box prompt; change_first: describe/decide/box")
    p.add_argument("--max-new-tokens", type=int, default=None, help="default 384 (box) or 512 (change_first)")
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--offline", action="store_true"); p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.max_new_tokens is None: a.max_new_tokens = 512 if a.style == "change_first" else 384
    if a.style == "change_first": a.prompt = ["change_first"]
    pairs = [json.loads(l) for l in open(a.pairs) if l.strip()]
    if a.limit: pairs = pairs[:a.limit]
    man = {json.loads(l)["image_id"]: json.loads(l) for l in open(a.manifest)}
    prompts, pre = json.loads(Path(a.prompts).read_text()), load_prompts(a.temporal_prompts)
    if a.dry_run:
        for r in pairs:
            q = build_request(a.mode, Image.open(r["now_path"]), Image.open(r["before_path"]), r["k"],
                              prompts.get(a.prompt[0], ""), pre, style=a.style)
        print(f"dry run ok: {len(pairs)} pairs, mode={a.mode}"); return
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        run(a, pairs, man, prompts, pre, out)


def run(a, pairs, man, prompts, pre, out):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed
    if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU not available.")
    mid = MODELS[a.model]; src = a.model_path or mid
    proc = AutoProcessor.from_pretrained(src, revision=a.revision, local_files_only=a.offline,
                                         min_pixels=a.min_pixels, max_pixels=a.max_pixels)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        src, revision=a.revision, local_files_only=a.offline, torch_dtype=getattr(torch, a.dtype),
        device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
    gen = {t: task_generation_config(model.generation_config, a.temperature, a.repetition_penalty,
                                     a.max_new_tokens)[0] for t in a.prompt}
    patch = getattr(proc.image_processor, "patch_size", 14)
    config = {"model_id": mid, "model_path": a.model_path, "requested_revision": a.revision, "mode": a.mode,
              "k": sorted({r["k"] for r in pairs}), "pairs_sha256": sha256_file(a.pairs),
              "manifest_sha256": sha256_file(a.manifest), "selected_ids": [r["image_id"] for r in pairs],
              "style": a.style, "box_prompts": {t: prompts[t] for t in a.prompt if t in prompts}, "temporal_prompts": pre,
              "seed": a.seed, "temperature": a.temperature, "repetition_penalty": a.repetition_penalty,
              "effective_decoding_signature": {t: decoding_signature(g) for t, g in gen.items()},
              "min_pixels": a.min_pixels, "max_pixels": a.max_pixels, "dtype": a.dtype,
              "max_new_tokens": a.max_new_tokens, "coordinate_frame": "resized_processor_pixels",
              "box_report_frame": "NOW original pixels",
              "code_sha256": digest({f.name: sha256_file(f) for f in (HERE / "temporal").glob("*.py")}),
              "packages": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "pillow")}}
    cid = digest(config)
    meta = out / "run.json"
    if meta.exists():
        if json.loads(meta.read_text())["config_id"] != cid:
            raise ValueError("Output directory belongs to a different configuration; use a new --output.")
    else:
        write_json(meta, {"config_id": cid, "config": config, "python": sys.version,
                          "platform": platform.platform(), "gpu": torch.cuda.get_device_name(0),
                          "created_at": time.time()})
    preds = out / "predictions.jsonl"
    done = {(r["image_id"], r["task"]) for r in recover_jsonl(preds)}
    total = len(pairs) * len(a.prompt)
    for r in pairs:
        if all((r["image_id"], t) in done for t in a.prompt): continue
        now, before = Image.open(r["now_path"]).convert("RGB"), Image.open(r["before_path"]).convert("RGB")
        row = man[r["image_id"]]
        for t in a.prompt:
            if (r["image_id"], t) in done: continue
            q = build_request(a.mode, now, before, r["k"], prompts.get(t, ""), pre, style=a.style)
            msgs = [{"role": "user", "content": q.content}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[text], images=q.images, padding=True, return_tensors="pt")
            grid = inp["image_grid_thw"][q.layout.image_index].tolist()
            ih, iw = int(grid[1] * patch), int(grid[2] * patch)
            seed = int(digest([a.seed, r["image_id"], "grounding", r["k"], a.mode])[:8], 16)
            set_seed(seed); inp = inp.to("cuda:0"); t0 = time.perf_counter()
            with torch.inference_mode():
                o = model.generate(**inp, generation_config=gen[t])
            tok = o[:, inp.input_ids.shape[1]:]
            raw = proc.batch_decode(tok, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            if a.style == "change_first":
                boxes, status, compliant, reasoning_chars = parse_change_first(raw)
            else:
                (boxes, status, compliant), reasoning_chars = parse_boxes(raw, t), None
            now_boxes, dropped = boxes_to_now(boxes, q.layout, iw, ih, row["width"], row["height"])
            rec = {"config_id": cid, "image_id": r["image_id"], "task": t, "mode": a.mode, "k": r["k"],
                   "before_path": r["before_path"], "before_status": r["status"],
                   "actual_gap_s": r["actual_gap_s"], "raw_response": raw,
                   "input_width": iw, "input_height": ih, "canvas_width": q.layout.canvas_w,
                   "canvas_height": q.layout.canvas_h, "original_width": row["width"],
                   "original_height": row["height"], "boxes_input_pixels": boxes,
                   "boxes_original_pixels": now_boxes, "boxes_outside_now_dropped": dropped,
                   "style": a.style, "reasoning_chars": reasoning_chars,
                   "parse_status": status, "schema_compliant": compliant, "generation_seed": seed,
                   "input_tokens": int(inp.input_ids.shape[1]), "generated_tokens": int(tok.shape[1]),
                   "at_token_limit": int(tok.shape[1]) >= gen[t].max_new_tokens,
                   "seconds": time.perf_counter() - t0, **{f"overlay_{k_}": v for k_, v in q.extra.items()
                                                           if k_ != "overlay_params"}}
            append_response(preds, rec); done.add((r["image_id"], t))
            print(f"{len(done)}/{total} {a.model} {a.mode} k={r['k']} {t} {status} {rec['seconds']:.1f}s", flush=True)
            del inp, o, tok
    write_json(out / "completion.json", {"responses": len(done), "pairs": len(pairs), "config_id": cid,
                                         "finished_at": time.time()})


if __name__ == "__main__":
    main()
