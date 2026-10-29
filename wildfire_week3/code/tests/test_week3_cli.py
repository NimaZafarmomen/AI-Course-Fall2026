import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from week3 import cli


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cfg = cli.normalize({"project_dir": self.temp.name})

    def test_execution_model_does_not_remove_reporting_model(self):
        cfg = cli.normalize(self.cfg, "3b")
        self.assertEqual(cfg["model"], "3b")
        self.assertEqual(cfg["models"], ["3b", "7b"])
        self.assertEqual(cfg["greedy_runs"], str(Path(cfg["week3_dir"]) / "runs_baseline_t0"))

    def test_help_cli_without_gpu_or_network(self):
        config = Path(self.temp.name) / "config.json"
        config.write_text(json.dumps(self.cfg))
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            cli.main(["--config", str(config), "--action", "help"])
        self.assertIn("frozen manifest is never rewritten", captured.getvalue())
        self.assertTrue(list((Path(self.cfg["week3_dir"]) / "actions").glob("*.json")))

    def test_setup_commands_are_separate_and_pinned(self):
        calls = []
        def fake(args, cfg, **kwargs):
            calls.append([str(a) for a in args])
            return subprocess.CompletedProcess(args, 0, stdout="torch==2.6.0\n")
        with patch.object(cli, "_command", side_effect=fake):
            result = cli.setup(self.cfg)
        self.assertTrue(result["python"].endswith(".venv-week3/bin/python"))
        self.assertTrue(any(c[-1].endswith("requirements-week3.txt") for c in calls))
        self.assertTrue(any(c[-2:] == ["pip", "check"] for c in calls))
        self.assertFalse(result["training_completed"])

    def test_offline_setup_rejected_before_network(self):
        with patch.object(cli, "_command") as command:
            with self.assertRaisesRegex(ValueError, "internet"):
                cli.setup({**self.cfg, "offline": True})
            command.assert_not_called()

    def test_slurm_only_generates_valid_scripts(self):
        result = cli.slurm(self.cfg)
        self.assertEqual(result["status"], "scripts_written_not_submitted")
        self.assertEqual(len(result["scripts"]), 7)
        for path in result["scripts"]:
            subprocess.run(["bash", "-n", path], check=True)
            content = Path(path).read_text()
            self.assertIn("#SBATCH --gpus=a100:1", content)
            self.assertIn("--config", content)
        self.assertFalse(any((Path(self.cfg["week3_dir"]) / "slurm").glob("*.log")))


if __name__ == "__main__":
    unittest.main()
