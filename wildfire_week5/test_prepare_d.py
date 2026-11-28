"""Run with: python -m unittest discover -s wildfire_week5 -v."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prepare_d import CATEGORIES, prepare, sha256, validate


def fixture():
    dev = [{"image_id": f"dev{i}", "event_id": "dev", "split": "val"} for i in range(400)]
    d = []
    for i, category in enumerate(CATEGORIES):
        boxes = [{"bbox_2d": [1, 1, 10, 10], "label": "smoke"}] if i < 2 else []
        d.append({"images": [f"/ref{i}", f"/now{i}"], "meta": {
            "image_id": f"train{i}", "split": "train", "event_id": "train",
            "ref_event_id": "train", "ref_split": "train", "ref_image_id": f"ref{i}",
            "k": 3, "now_timestamp_utc": 180, "ref_timestamp_utc": 0,
            "category": category, "model_input_wh": [100, 100], "image_max_pixels": 10000},
            "messages": [{"role": "user", "content": "BEFORE:\n<image>\nNOW:\n<image>"},
                         {"role": "assistant", "content": "Step 1: Region.\nStep 2: Decision.\nStep 3: " + json.dumps(boxes)}]})
    b = deepcopy(d)
    for row in b:
        row["images"].pop(0)
        row["messages"][0]["content"] = "<image> NOW"
    lock = dict(b_pilot_locked=True, final_export_approved=True, hard_negatives_remined=True,
                seed_cleanup_complete=True, release_review_note="review record", resolution_check_note="resolution record",
                k_sampling_note="seeded export", dev_sha256="bb7a909b" + "0" * 56,
                train_config={"image_max_pixels": 10000})
    return b, d, dev, lock


class ValidationTests(unittest.TestCase):
    def test_matched_balanced_exports(self):
        self.assertEqual(validate(*fixture())["samples"], 4)

    def test_rejects_invalid_handoffs(self):
        mutations = {
            "different answers": lambda b, d, v, l: d[0]["messages"][1].update(content="changed"),
            "forbidden gap": lambda b, d, v, l: d[0]["meta"].update(k=9),
            "event leakage": lambda b, d, v, l: v[0].update(event_id="train"),
            "reference timing": lambda b, d, v, l: d[0]["meta"].update(ref_timestamp_utc=1),
            "wrong NOW": lambda b, d, v, l: d[0].update(images=["/ref", "/different"]),
            "unapproved data": lambda b, d, v, l: l.update(final_export_approved=False),
            "old dev": lambda b, d, v, l: l.update(dev_sha256="48475afa" + "0" * 56),
            "duplicate IDs": lambda b, d, v, l: d[1]["meta"].update(image_id="train0"),
            "test reference": lambda b, d, v, l: d[0]["meta"].update(ref_split="test"),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                data = fixture()
                mutate(*data)
                with self.assertRaises(ValueError):
                    validate(*data)

    def test_prepare_artifacts_and_reject_existing_output(self):
        b, d, dev, lock = fixture()
        lock["train_config"].update(
            model_name_or_path="Qwen/Qwen2.5-VL-3B-Instruct", model_revision="a" * 40,
            lora_rank=8, lora_target="all", learning_rate=0.0001, max_steps=10,
            cutoff_len=2048, seed=42, data_seed=42, per_device_train_batch_size=1,
            gradient_accumulation_steps=1, finetuning_type="lora", freeze_vision_tower=True,
            stage="sft", do_train=True, template="qwen2_vl", eval_dataset="old_dev", val_size=0.1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for row, peer in zip(d, b):
                row["images"] = [str(root / f'{row["meta"]["image_id"]}_{i}.jpg') for i in range(2)]
                for image in row["images"]:
                    Path(image).touch()
                peer["images"] = [row["images"][1]]
            for name, value in (("lock", lock), ("b", b), ("d", d)):
                (root / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
            dev_path = root / "dev.jsonl"
            dev_path.write_text("\n".join(map(json.dumps, dev)), encoding="utf-8")
            args = (root / "lock.json", root / "b.json", root / "d.json", dev_path, root / "run")
            with self.assertRaisesRegex(ValueError, "Dev hash mismatch"):
                prepare(*args)
            self.assertFalse((root / "run").exists())
            # Synthetic dev data cannot have the real manifest hash. Mock only
            # its digest for the successful artifact-writing integration check.
            with patch("prepare_d.sha256", side_effect=lambda p: lock["dev_sha256"] if Path(p) == dev_path else sha256(p)):
                prepare(*args)
                train = json.loads((root / "run/train_d.json").read_text())
                self.assertEqual(train["dataset"], "week5_d")
                self.assertEqual(train["learning_rate"], lock["train_config"]["learning_rate"])
                self.assertNotIn("eval_dataset", train)
                self.assertNotIn("val_size", train)
                self.assertTrue(train["freeze_vision_tower"])
                self.assertEqual(json.loads((root / "run/provenance.json").read_text())["status"], "prepared_not_trained")
                with self.assertRaisesRegex(ValueError, "fresh output"):
                    prepare(*args)


if __name__ == "__main__":
    unittest.main()
