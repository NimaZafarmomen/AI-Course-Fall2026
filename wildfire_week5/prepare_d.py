"""Validate the team's final B/D exports and prepare a LLaMA-Factory run.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

CATEGORIES = ("smoke_changed", "smoke_unchanged", "clean_changed", "clean_unchanged")


def require(condition, message):
    # Unlike assert, validation must also run under python -O.
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(b, d, dev, lock):
    """Validate matched examples without reading images or loading a model."""
    for key in ("b_pilot_locked", "final_export_approved", "hard_negatives_remined", "seed_cleanup_complete"):
        require(lock.get(key) is True, f"Required completed decision: {key}")
    for key in ("release_review_note", "resolution_check_note", "k_sampling_note"):
        require(isinstance(lock.get(key), str) and lock[key].strip(), f"Missing {key}")
    require(re.fullmatch(r"bb7a909b[0-9a-f]{56}", lock.get("dev_sha256", "")), "Require full agreed dev SHA256")
    require(isinstance(b, list) and isinstance(d, list) and b and len(b) == len(d), "B/D must have equal nonzero sample counts")
    dev_events = {r.get("event_id") for r in dev}
    dev_images = {r.get("image_id") for r in dev}
    require(len(dev) == 400 and len(dev_images) == 400 and None not in dev_images, "Expected 400 distinct dev frames")
    require(all(r.get("split") == "val" and r.get("event_id") for r in dev), "Dev must contain validation groups only")
    index = {}
    for row in b:
        image_id = row.get("meta", {}).get("image_id")
        require(image_id and image_id not in index, "Missing/duplicate B sample ID")
        index[image_id] = row
    seen, counts, gaps = set(), dict.fromkeys(CATEGORIES, 0), {}
    for row in d:
        m = row.get("meta", {})
        peer = index.get(m.get("image_id"))
        require(peer is not None and m["image_id"] not in seen, "Missing/duplicate D sample ID")
        seen.add(m["image_id"])
        require(m.get("split") == peer["meta"].get("split") == "train", "B/D must be train-only")
        require(m.get("event_id") and m.get("ref_event_id") == m["event_id"] and m.get("ref_split") == "train", "Reference must belong to same train event")
        require(m["event_id"] not in dev_events and m["image_id"] not in dev_images and m.get("ref_image_id") not in dev_images, "Train/dev leakage")
        require(m.get("ref_image_id") and m["ref_image_id"] != m["image_id"], "Missing/self reference")
        require(type(m.get("k")) is int and m["k"] in (1, 3, 5, 10), "D k must be in {1,3,5,10}")
        require(m["now_timestamp_utc"] - m["ref_timestamp_utc"] == m["k"] * 60, "Reference timestamp does not match k")
        for key in ("event_id", "category", "model_input_wh", "image_max_pixels"):
            require(m.get(key) == peer["meta"].get(key), f"B/D differ: {key}")
        require(m.get("category") in CATEGORIES, "Unknown category")
        counts[m["category"]] += 1
        gaps[m["k"]] = gaps.get(m["k"], 0) + 1
        require(m.get("image_max_pixels") == lock["train_config"]["image_max_pixels"], "Resolution differs from locked config")
        wh = m.get("model_input_wh")
        require(isinstance(wh, list) and len(wh) == 2 and all(type(v) is int and v > 0 for v in wh), "Invalid model input dimensions")
        require(len(row.get("images", [])) == 2 and len(peer.get("images", [])) == 1, "D needs two images; B needs one")
        require(row["images"][1] == peer["images"][0], "NOW differs between B and D")
        for record, n in ((row, 2), (peer, 1)):
            messages = record.get("messages", [])
            require(len(messages) == 2 and messages[0]["role"] == "user" and messages[1]["role"] == "assistant", "Invalid messages")
            require(messages[0]["content"].count("<image>") == n, "Wrong image placeholder count")
        require(re.search(r"BEFORE:.*<image>.*NOW:.*<image>", row["messages"][0]["content"], re.S), "D prompt must order BEFORE then NOW")
        answer = row["messages"][1]["content"]
        require(answer == peer["messages"][1]["content"], "B/D answers must be byte-identical")
        lines = answer.split("\n")
        require(len(lines) == 3 and all(line.startswith(f"Step {i}:") for i, line in enumerate(lines, 1)), "Require three-line answers")
        boxes = json.loads(lines[2][7:].strip())
        require(isinstance(boxes, list), "Final answer must be a JSON array")
        require(bool(boxes) == m["category"].startswith("smoke_"), "Boxes disagree with smoke category")
        for box in boxes:
            v = box.get("bbox_2d")
            require(box.get("label") == "smoke" and isinstance(v, list) and len(v) == 4
                    and all(type(x) in (int, float) and math.isfinite(x) for x in v), "Invalid smoke box")
            require(0 <= v[0] < v[2] <= wh[0] and 0 <= v[1] < v[3] <= wh[1], "Invalid box geometry")
    require(len(set(counts.values())) == 1, "Four categories must be balanced")
    return {"samples": len(d), "categories": counts, "gaps": gaps}


def prepare(lock_path, b_path, d_path, dev_path, out_path):
    lock = read_json(lock_path)
    cfg = lock.get("train_config")
    require(isinstance(cfg, dict) and cfg, "Missing locked B train_config")
    for key in ("model_name_or_path", "model_revision", "lora_rank", "lora_target", "learning_rate",
                "max_steps", "image_max_pixels", "cutoff_len", "seed", "data_seed",
                "per_device_train_batch_size", "gradient_accumulation_steps"):
        require(cfg.get(key) is not None, f"Missing locked B setting: {key}")
    require(cfg["model_name_or_path"] == "Qwen/Qwen2.5-VL-3B-Instruct", "Require Qwen2.5-VL-3B-Instruct")
    require(re.fullmatch(r"[0-9a-f]{40}", cfg["model_revision"]), "Require pinned model revision")
    for key, value in {"finetuning_type": "lora", "freeze_vision_tower": True, "stage": "sft", "do_train": True, "template": "qwen2_vl"}.items():
        require(type(cfg.get(key)) is type(value) and cfg[key] == value, f"Required {key}={value}")
    require(cfg["seed"] == cfg["data_seed"], "Seeds differ")
    require(all(cfg[k] > 0 for k in ("max_steps", "image_max_pixels", "learning_rate")), "Invalid training settings")
    require(not any(cfg.get(k) for k in ("packing", "max_samples", "resume_from_checkpoint")), "No packing, subsampling or implicit resume")
    require(sha256(dev_path) == lock.get("dev_sha256"), "Dev hash mismatch")
    b, d = read_json(b_path), read_json(d_path)
    dev = [json.loads(line) for line in Path(dev_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = validate(b, d, dev, lock)
    for row in d:
        for image in row["images"]:
            require(Path(image).is_absolute() and Path(image).is_file(), f"Missing absolute image path: {image}")
    out = Path(out_path).resolve()
    require(not out.exists(), "Use a fresh output directory")
    train = dict(cfg, dataset="week5_d", dataset_dir=str(out), output_dir=str(out / "adapter"),
                 do_eval=False, eval_strategy="no", overwrite_output_dir=False, push_to_hub=False)
    for key in ("eval_dataset", "val_size"):
        train.pop(key, None)
    artifacts = {
        "d_train.json": d,
        "dataset_info.json": {"week5_d": {"file_name": "d_train.json", "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}},
        "train_d.json": train,
        "provenance.json": {"status": "prepared_not_trained", "created_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": {str(Path(p).resolve()): sha256(p) for p in (lock_path, b_path, d_path, dev_path)}, **summary},
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, value in artifacts.items():
        (out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f'Prepared {out}. Train with: python -m llamafactory.cli train "{out / "train_d.json"}"')
    return artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock_path", "b_path", "d_path", "dev_path", "out_path"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        prepare(**vars(args))
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        print(f"Not ready: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
