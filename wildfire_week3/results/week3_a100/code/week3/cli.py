"""Command-line actions for the reproducible Week 3 workflow.

Usage: python -m week3.cli --config /absolute/path/config.json --action help
Imports that need the inference environment are delayed until their action.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


ACTIONS = ("help", "status", "setup", "prefetch", "download", "prepare", "audit",
           "baseline_t0", "stage_a", "select", "stage_b", "report",
           "llama_setup", "llama", "test", "slurm")
MODELS = {"3b": "Qwen/Qwen2.5-VL-3B-Instruct", "7b": "Qwen/Qwen2.5-VL-7B-Instruct"}
REVISIONS = {"3b": "66285546d2b821cf421d4f5eb2576359d3770cd3",
             "7b": "cc594898137f460bfe9f0759e9844b3ce807cfb5"}
FROZEN_SHA = "f6195b9519721cfc4aca5b11adb5797bd78ada63bb29ab277eab7ebd21c19ef6"
HELP = """Week 3 actions (change ACTION in the single notebook cell and rerun it):

1. setup         Create project/.venv-week3 with pinned inference dependencies.
2. audit         Re-score saved Week 2 outputs, coordinate-error hypotheses,
                 non-wildfire sidecar tags and local Part 1 artifact checks.
3. download      Download/extract all 315 original FIgLib sequences (online).
4. prefetch      Download pinned model snapshots before an offline GPU job.
5. prepare       Inventory data and create metadata/event_map_full315.csv.
                 Review every new sequence's fire/event identity, mark
                 reviewed=1, then rerun prepare. Existing groups stay locked.
6. llama_setup   Create the separate LLaMA-Factory 0.9.3 environment (online).
7. llama         On a BF16 CUDA GPU: actual 10-step synthetic-only LoRA check.
8. baseline_t0   On a GPU: both original box prompts + classification, greedy.
9. stage_a       On a GPU: three temporal formats at k=3 plus two controls.
10. select       After both models finish A: freeze exploratory best formats.
11. stage_b      On a GPU: selected format at k=1,3,5,10 (reuse completed k=3).
12. report       Tables, event-bootstrap CIs, ten examples, draft conclusion.

status: inspect local evidence and remaining manual work. test: CPU tests.
slurm: write job scripts only; inspect and submit them yourself with sbatch.
GPU actions accept MODEL='3b', '7b', or 'both'. Reports and selection use both.
The official frozen manifest is never rewritten. All new output is in WEEK3_DIR.
No GPU experiment, full-release download, GitHub upload, or invitation is
claimed complete just because code/configuration was generated.
"""


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temp.replace(path)


def _read(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize(cfg, model=None):
    cfg = dict(cfg)
    project = Path(cfg.get("project_dir", ".")).expanduser().resolve()
    cfg["project_dir"] = str(project)
    defaults = {
        "week3_dir": "week3", "manifest": "manifests/figlib500.jsonl",
        "old_splits": "manifests/figlib500.all_splits.jsonl",
        "original_event_map": "manifests/figlib.event_map.reviewed.csv",
        "original_runs": "runs/baseline_native", "prompts": "data/prompts/prompts.json",
        "full_figlib_dir": "data/figlib_full",
    }
    for name, value in defaults.items():
        path = Path(cfg.get(name, value)).expanduser()
        cfg[name] = str(path.resolve() if path.is_absolute() else (project / path).resolve())
    greedy = Path(cfg.get("greedy_runs", Path(cfg["week3_dir"]) / "runs_baseline_t0")).expanduser()
    cfg["greedy_runs"] = str(greedy.resolve() if greedy.is_absolute() else (project / greedy).resolve())
    cfg.setdefault("model_revisions", REVISIONS.copy())
    for key in MODELS:
        revision = cfg["model_revisions"].get(key)
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"Set the exact pinned model_revisions[{key!r}] commit.")
    cfg.setdefault("expected_manifest_sha256", FROZEN_SHA)
    cfg.setdefault("offline", False)
    cfg.setdefault("ks", [1, 3, 5, 10])
    cfg.setdefault("bootstrap_draws", 2000)
    cfg.setdefault("seed", 42)
    chosen = model or cfg.get("model", "both")
    if chosen not in ("3b", "7b", "both"):
        raise ValueError("model must be '3b', '7b', or 'both'.")
    cfg["model"] = chosen
    # Execution is selected by cfg.model; selection/reporting must include both
    # models even when a job launches only one model.
    cfg["models"] = list(MODELS)
    return cfg


def _env(cfg):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env.setdefault("HF_HOME", str(Path(cfg["project_dir"]) / ".cache/huggingface"))
    env["TOKENIZERS_PARALLELISM"] = "false"
    if cfg.get("offline"):
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    return env


def _command(argv, cfg, **kwargs):
    print("$ " + shlex.join([str(x) for x in argv]), flush=True)
    return subprocess.run([str(x) for x in argv], cwd=cfg["project_dir"],
                          env=_env(cfg), check=True, **kwargs)


def setup(cfg, llama=False):
    if cfg.get("offline"):
        raise ValueError("Environment setup needs internet; set OFFLINE=False on a network-enabled node.")
    base_python = str(cfg.get("base_python") or sys.executable)
    _command([base_python, "-c", "import sys; assert sys.version_info[:2]==(3,11), 'Set BASE_PYTHON to Python 3.11'"], cfg)
    envdir = Path(cfg["project_dir"]) / (".venv-llamafactory" if llama else ".venv-week3")
    python = envdir / "bin/python"
    _command([base_python, "-m", "venv", envdir], cfg)
    _command([python, "-m", "pip", "install", "--upgrade", "pip"], cfg)
    if llama:
        _command([python, "-m", "pip", "install", "torch==2.6.0", "torchvision==0.21.0", "llamafactory==0.9.3"], cfg)
    else:
        requirements = Path(__file__).resolve().parents[1] / "requirements-week3.txt"
        _command([python, "-m", "pip", "install", "-r", requirements], cfg)
    _command([python, "-m", "pip", "check"], cfg)
    frozen = _command([python, "-m", "pip", "freeze"], cfg, text=True, stdout=subprocess.PIPE).stdout
    out = Path(cfg["week3_dir"]) / "environment"
    out.mkdir(parents=True, exist_ok=True)
    (out / ("llamafactory-installed.txt" if llama else "inference-installed.txt")).write_text(frozen)
    if llama:
        _command([python, "-m", "llamafactory.cli", "version"], cfg)
    else:
        _command([python, "-c", "from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor; import torch; print(torch.__version__)"], cfg)
    return {"status": "environment_prepared", "python": str(python), "training_completed": False}


def prefetch(cfg):
    if cfg.get("offline"):
        raise ValueError("prefetch needs internet; set OFFLINE=False on a network-enabled node.")
    from huggingface_hub import snapshot_download
    paths = {}
    for name in (cfg["models"] if cfg["model"] == "both" else [cfg["model"]]):
        paths[name] = snapshot_download(MODELS[name], revision=cfg["model_revisions"][name],
                                       allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        print(f"Cached pinned {name}: {paths[name]}", flush=True)
    _write(Path(cfg["week3_dir"]) / "environment/model_snapshots.json", paths)
    return {"status": "models_cached", "snapshots": paths}


def download(cfg):
    if cfg.get("offline"):
        raise ValueError("Full FIgLib download needs internet; set OFFLINE=False.")
    from wildfire.download import figlib
    # The archived downloader is serial; it does not implement a workers flag.
    figlib(argparse.Namespace(out=cfg["full_figlib_dir"], scope="paper315",
                             catalog_only=False, annotated_only=False,
                             auxiliary_csv=False, max_sequences=0))
    return {"status": "download_action_finished", "output": cfg["full_figlib_dir"],
            "next": "Run prepare to verify the full 315-sequence inventory and review event identities."}


def status(cfg):
    work = Path(cfg["week3_dir"])
    result = {"project_dir": cfg["project_dir"], "week3_dir": str(work), "files": {},
              "manual_pending": ["Verify private GitHub repository and collaborator access.",
                                 "Copy original raw predictions/configs/frozen manifest and reports to the private repository.",
                                 "Review event identities of all new sequences; never move existing test groups.",
                                 "Review qualitative examples and conclusion before submission."]}
    for name in ("manifest", "old_splits", "original_event_map", "prompts"):
        path = Path(cfg[name]); result["files"][name] = {"path": str(path), "exists": path.is_file()}
    if Path(cfg["manifest"]).is_file():
        actual = _sha(cfg["manifest"])
        result["official_manifest"] = {"sha256": actual, "matches_original": actual == cfg["expected_manifest_sha256"]}
    for name, relative in (("data", "metadata/preparation_status.json"),
                           ("temporal_evaluation", "reports/evaluation_status.json"),
                           ("format_selection", "selection.json")):
        path = work / relative
        result[name] = _read(path) if path.is_file() else {"status": "pending"}
    task = work / "llamafactory_dummy" / cfg.get("llama_run_name", "qwen25vl3b_lora10")
    result["llama"] = {"status": "pending"}
    if (task / "status.json").is_file():
        state = _read(task / "status.json")
        result["llama"] = state
        if state.get("status") == "complete" and state.get("exit_code") == 0:
            try:
                from .llama_smoke import validate
                result["llama"]["revalidated_evidence"] = validate(task / "adapter")
            except (ValueError, OSError, RuntimeError) as exc:
                result["llama"] = {"status": "invalid_saved_evidence", "error": str(exc)}
    from . import metrics
    try:
        result["part1"] = metrics.part1_status({**cfg, "models": list(MODELS)})
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        result["part1"] = {"status": "incomplete", "error": str(exc)}
    _write(work / "status.json", result)
    return result


def slurm(cfg):
    """Generate jobs, but do not submit them or spend an allocation."""
    work = Path(cfg["week3_dir"]); out = work / "slurm"; out.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).resolve().parents[1]
    python = Path(cfg["project_dir"]) / ".venv-week3/bin/python"
    if any("\n" in str(path) or "\r" in str(path) for path in (out, code, python)):
        raise ValueError("Newlines are not allowed in paths used in Slurm directives.")
    jobs = []
    options = {"gpus": cfg.get("slurm_gpus", "a100:1"), "mem": cfg.get("slurm_mem", "64G"),
               "cpus-per-task": cfg.get("slurm_cpus", 4), "time": cfg.get("slurm_time", "12:00:00")}
    for key in ("partition", "account", "qos"):
        if cfg.get("slurm_" + key):
            options[key] = cfg["slurm_" + key]
    for key, value in options.items():
        if not re.fullmatch(r"[A-Za-z0-9_.:+,-]+", str(value)):
            raise ValueError(f"Invalid Slurm option {key}: {value!r}")
    for action in ("baseline_t0", "stage_a", "stage_b", "llama"):
        requested = cfg["models"] if cfg["model"] == "both" else [cfg["model"]]
        for model in (["3b"] if action == "llama" else requested):
            name = f"w3_{action}_{model}"
            jobcfg = out / (name + ".json")
            _write(jobcfg, {**cfg, "model": model, "models": list(MODELS)})
            lines = ["#!/bin/bash", f"#SBATCH --job-name={name}"]
            lines += [f"#SBATCH --{key}={value}" for key, value in options.items()]
            lines += [f"#SBATCH --output={shlex.quote(str(out / (name + '_%j.log')))}", "",
                      "set -euo pipefail", "cd " + shlex.quote(cfg["project_dir"]),
                      "export PYTHONPATH=" + shlex.quote(str(code)),
                      "exec " + shlex.join([str(python), "-m", "week3.cli", "--config", str(jobcfg),
                                             "--action", action, "--model", model]), ""]
            script = out / (name + ".sbatch")
            script.write_text("\n".join(lines)); jobs.append(str(script))
    note = ("Generated only; no jobs submitted.\n"
            "Inspect allocation flags for your Palmetto account. Submit baseline_t0 and llama independently.\n"
            "Run prepare through its review gate before stage_a. After BOTH stage_a jobs finish, run select.\n"
            "Only then submit stage_b jobs; after BOTH finish run report.\n")
    (out / "SUBMISSION_ORDER.txt").write_text(note)
    return {"status": "scripts_written_not_submitted", "scripts": jobs, "order": note}


def dispatch(cfg, action):
    if action == "help":
        print(HELP); return {"status": "help_displayed"}
    if action == "setup": return setup(cfg)
    if action == "llama_setup": return setup(cfg, llama=True)
    if action == "download": return download(cfg)
    if action == "prefetch": return prefetch(cfg)
    if action == "status": return status(cfg)
    if action == "slurm": return slurm(cfg)
    if action == "test":
        root = Path(__file__).resolve().parents[1]
        _command([sys.executable, "-m", "unittest", "discover", "-s", root / "tests", "-v"], cfg)
        return {"status": "cpu_tests_passed", "gpu_experiments_run": False}
    if action == "prepare":
        from .data import prepare
        return prepare(cfg)
    if action == "llama":
        from .llama_smoke import run
        return run(cfg)
    if action in ("stage_a", "stage_b", "baseline_t0"):
        from . import infer
        if action == "baseline_t0": return infer.run_baselines(cfg)
        return infer.run_stage(cfg, "a" if action == "stage_a" else "b")
    from . import metrics
    full = {**cfg, "model": "both", "models": list(MODELS)}
    if action == "audit":
        metrics.coordinate_gap(full)
        metrics.baseline_report(full, cfg["original_runs"], label="baseline_original")
        metrics.part1_status(full)
        return {"status": "saved_run_audit_complete", "reports": str(Path(cfg["week3_dir"]) / "reports"),
                "note": "No GPU rerun or full-release preparation is claimed by this saved-output audit."}
    if action == "select": return metrics.select_best(full)
    if action == "report":
        evaluation = metrics.evaluate(full)
        work = Path(cfg["week3_dir"])
        baseline_outputs = {}
        for label, source in (("baseline_original", Path(cfg["original_runs"])),
                              ("baseline_t0", Path(cfg["greedy_runs"]))):
            try:
                report = metrics.baseline_report(full, source, label=label)
                baseline_outputs[label] = {"status": "complete", "output": report["output"]}
            except (OSError, ValueError, KeyError) as exc:
                baseline_outputs[label] = {"status": "pending_or_invalid", "reason": str(exc)}
        qualitative = {"status": "pending", "reason": "Complete Step A and run select first."}
        if evaluation["step_a_complete"] and (work / "selection.json").is_file():
            qualitative = metrics.qualitative_examples(full)
            metrics.conclusion(full)
        metrics.part1_status(full)
        generated = (evaluation["status"] == "complete" and qualitative.get("status") == "complete"
                     and all(x["status"] == "complete" for x in baseline_outputs.values()))
        result = {"status": "generated_review_required" if generated else "incomplete",
                  "temporal_evaluation_status": evaluation["status"], "step_a_complete": evaluation["step_a_complete"],
                  "step_b_complete": evaluation["step_b_complete"], "output": evaluation["output"],
                  "baselines": baseline_outputs, "qualitative": qualitative,
                  "human_review_required": True,
                  "note": "Inspect run_status.csv, examples and draft conclusion; repository access/upload remain manual."}
        _write(work / "reports/deliverable_status.json", result)
        return result
    raise ValueError(action)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--action", choices=ACTIONS, default="help")
    parser.add_argument("--model", choices=("both", "3b", "7b"))
    args = parser.parse_args(argv)
    cfg = normalize(_read(args.config), args.model)
    Path(cfg["project_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["week3_dir"]).mkdir(parents=True, exist_ok=True)
    os.environ.update(_env(cfg))
    print(f"Action: {args.action}; model: {cfg['model']}; output: {cfg['week3_dir']}", flush=True)
    log = Path(cfg["week3_dir"]) / "actions" / (time.strftime("%Y%m%dT%H%M%S") + f"_{args.action}_{os.getpid()}.json")
    entry = {"action": args.action, "model": cfg["model"], "started_unix": time.time(),
             "config_file": str(Path(args.config).resolve())}
    try:
        result = dispatch(cfg, args.action)
        _write(log, {**entry, "execution_status": "returned", "finished_unix": time.time(), "result": result})
        brief = {k: v for k, v in (result or {}).items() if k not in ("summary_rows", "paired_rows", "source_rows", "rows")}
        print(json.dumps(brief, indent=2, default=str), flush=True)
    except BaseException as exc:
        _write(log, {**entry, "execution_status": "failed", "finished_unix": time.time(), "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
