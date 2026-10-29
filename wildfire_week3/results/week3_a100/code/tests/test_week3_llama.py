"""CPU checks for the dummy-training preparation and evidence gates.

These tests do not import torch, train a model, or establish GPU compatibility.
"""
import json
from pathlib import Path
import tempfile
import unittest

from week3 import llama_smoke


class LlamaSmokeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cfg = {"project_dir": self.temp.name,
                    "week3_dir": str(Path(self.temp.name) / "week3"),
                    "model_revisions": {"3b": "a" * 40}}

    def test_prepare_is_synthetic_and_pinned(self):
        info = llama_smoke.prepare(self.cfg)
        task = Path(info["task_dir"])
        config = json.loads(Path(info["config"]).read_text())
        data = json.loads((task / "synthetic_color_shapes.json").read_text())
        self.assertEqual(len(data), 8)
        self.assertEqual(config["max_steps"], 10)
        self.assertEqual(config["model_revision"], "a" * 40)
        self.assertEqual(config["template"], "qwen2_vl")
        self.assertTrue(config["bf16"])
        self.assertEqual(config["flash_attn"], "sdpa")
        self.assertEqual(config["lora_rank"], 8)
        self.assertLessEqual(config["image_max_pixels"], 262144)
        self.assertEqual(config["cutoff_len"], 2048)
        self.assertFalse(json.loads((task / "provenance.json").read_text())["uses_frozen_test_data"])
        for row in data:
            self.assertEqual(len(row["images"]), 1)
            self.assertEqual(row["messages"][0]["content"].count("<image>"), 1)
            self.assertTrue(Path(row["images"][0]).is_relative_to(task / "synthetic_images"))
            self.assertTrue(Path(row["images"][0]).is_file())
        self.assertEqual(info["fingerprint"], llama_smoke.prepare(self.cfg)["fingerprint"])
        self.assertFalse(json.loads(Path(info["status"]).read_text())["training_completed"])

    def test_bad_revision_rejected(self):
        self.cfg["model_revisions"] = {"3b": "main"}
        with self.assertRaisesRegex(ValueError, "pinned"):
            llama_smoke.prepare(self.cfg)

    def test_existing_run_is_not_reconfigured(self):
        info = llama_smoke.prepare(self.cfg)
        original = Path(info["config"]).read_bytes()
        self.cfg["model_revisions"]["3b"] = "b" * 40
        with self.assertRaisesRegex(RuntimeError, "different inputs"):
            llama_smoke.prepare(self.cfg)
        self.assertEqual(original, Path(info["config"]).read_bytes())

    def make_evidence(self):
        output = Path(self.temp.name) / "evidence"
        output.mkdir()
        (output / "trainer_state.json").write_text(json.dumps({
            "global_step": 10, "log_history": [{"step": 10, "loss": .25, "grad_norm": .5}]}))
        (output / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8}))
        # Fake bytes only exercise the presence/hash gate, not weight loading.
        (output / "adapter_model.safetensors").write_bytes(b"test-only-placeholder")
        (output / "train_results.json").write_text(json.dumps({"train_loss": .25}))
        return output

    def test_validate_disk_evidence(self):
        result = llama_smoke.validate(self.make_evidence())
        self.assertEqual(result["global_step"], 10)
        self.assertEqual(len(result["adapter_sha256"]), 64)

    def test_missing_training_evidence_is_not_success(self):
        info = llama_smoke.prepare(self.cfg)
        with self.assertRaisesRegex(RuntimeError, "not complete"):
            llama_smoke.validate(info["output_dir"])

    def test_partial_training_is_not_success(self):
        output = self.make_evidence()
        (output / "trainer_state.json").write_text(json.dumps({"global_step": 9}))
        with self.assertRaisesRegex(RuntimeError, "exactly 10"):
            llama_smoke.validate(output)

    def test_nonfinite_loss_is_not_success(self):
        output = self.make_evidence()
        (output / "trainer_state.json").write_text(json.dumps({
            "global_step": 10, "log_history": [{"step": 10, "loss": float("nan")}] }))
        with self.assertRaisesRegex(RuntimeError, "Non-finite"):
            llama_smoke.validate(output)


if __name__ == "__main__":
    unittest.main()
