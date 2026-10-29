#!/usr/bin/env python3
"""Portable entry point for the unchanged, archived Week 3 experiment.

New paths/configurations go in a new output directory. Original results,
frozen manifests, scientific modules and raw run configurations are untouched.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO / "results/week3_a100"
CODE = REPO / "code"
HISTORICAL = ARCHIVE / "launch/20261028T131410Z_3df04d/wildfire_week3_exclude17_a100.py"
sys.path.insert(0, str(CODE))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def adapter():
    spec = importlib.util.spec_from_file_location("archived_a100", HISTORICAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def safe_output(value):
    path = Path(value).expanduser().resolve()
    for protected in (REPO / "results", REPO / "code", REPO / "scripts", REPO / "reports", REPO / "docs"):
        if path == protected or protected in path.parents or path in protected.parents:
            raise ValueError(f"Choose a separate new output directory, such as {REPO / 'run_outputs/rerun'}")
    return path


def initialize(args):
    if not args.output or not args.data_root:
        raise ValueError("init requires --output and --data-root")
    work = safe_output(args.output)
    # Refuse to reuse any existing directory: original outputs cannot be mixed.
    work.mkdir(parents=True, exist_ok=False)
    for name in ("metadata", "jobs", "provenance", "reports", "logs"):
        (work / name).mkdir()
    shutil.copytree(CODE, work / "code", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    cfg = read(ARCHIVE / "config.json")
    for key in ("kit_dir", "launcher_path", "source_week3_dir"):
        cfg.pop(key, None)
    data_root = Path(args.data_root).expanduser().resolve()
    cfg.update(
        project_dir=str(REPO), week3_dir=str(work), code_dir=str(CODE),
        base_python=sys.executable, full_figlib_dir=str(data_root),
        original_image_root=str(data_root / "images"),
        manifest=str(ARCHIVE / "evidence/figlib500.jsonl"),
        old_splits=str(ARCHIVE / "evidence/figlib500.all_splits.jsonl"),
        original_event_map=str(ARCHIVE / "evidence/original_reviewed_event_map.csv"),
        original_runs=str(ARCHIVE / "evidence/week2_runs"),
        greedy_runs=str(ARCHIVE / "evidence/greedy_runs"),
        prompts=str(ARCHIVE / "evidence/prompts.json"),
        llama_evidence_dir=str(ARCHIVE / "evidence/lora"),
        hf_home=str(Path(os.environ.get("HF_HOME", str(REPO / ".cache/huggingface"))).expanduser().resolve()),
        offline=True, model="both", models=["3b", "7b"],
    )
    shutil.copyfile(ARCHIVE / "metadata/event_map_full315.csv", work / "metadata/event_map_full315.csv")
    write(work / "config.json", cfg)
    write(work / "provenance/repository_launcher.json", {
        "source_archive": "results/week3_a100", "scientific_code": "unchanged archived modules",
        "scope": "298 included sequences; 17 unresolved excluded; all 500 targets retained",
        "source_photographs_required": True, "new_inference_completed": False,
    })
    print(f"Created: {work / 'config.json'}")
    print("Provide the full FIgLib release, then run prepare. No model was run or submitted.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "init", "download", "prefetch", "prepare", "stage_a", "select", "stage_b", "report", "baseline_t0", "status"))
    parser.add_argument("--config")
    parser.add_argument("--output", help="New output directory, required for init")
    parser.add_argument("--data-root", help="Full release root with metadata.json and images/, required for init")
    parser.add_argument("--model", choices=("3b", "7b", "both"), default="both")
    args = parser.parse_args()
    if args.action == "verify":
        # This audit uses saved labels/responses and needs no GPU or photographs.
        subprocess.run([sys.executable, str(ARCHIVE / "audit_results.py")], check=True)
        return
    if args.action == "init":
        initialize(args)
        return
    if not args.config:
        parser.error("--config is required for this action")
    config_path = Path(args.config).expanduser().resolve()
    if config_path == ARCHIVE or ARCHIVE in config_path.parents:
        raise ValueError("Use init to create a new configuration; archived configurations are provenance only.")
    cfg = read(config_path)
    work = safe_output(cfg["week3_dir"])
    if config_path != work / "config.json":
        raise ValueError("Use the config.json generated inside the new output directory.")
    if Path(cfg["project_dir"]).resolve() != REPO or Path(cfg["code_dir"]).resolve() != CODE:
        raise ValueError("The checkout moved. Initialize another output directory before a new run.")
    cfg["model"] = args.model
    os.environ.update(PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false", HF_HOME=cfg["hf_home"])
    online = args.action in ("download", "prefetch")
    cfg["offline"] = not online
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[key] = "0" if online else "1"
    from week3 import cli
    engine = adapter()
    if args.action in ("download", "prefetch"):
        result = cli.dispatch(cfg, args.action)
    elif args.action == "prepare":
        engine.prepare(work, cfg)
        engine.freeze_data(work)
        result = {"status": "prepared", "results": str(work)}
    elif args.action in ("stage_a", "stage_b"):
        if args.model == "both":
            raise ValueError("Run each GPU job with --model 3b or --model 7b")
        engine.check_data(work, cfg)
        engine.cache_check(cfg)
        engine.freeze_data(work)
        result = engine.run_gpu(work, cfg, args.action, args.model)
    elif args.action == "select":
        from week3 import metrics
        engine.check_data(work, cfg)
        with engine.lock(work / "jobs/select.lock"):
            result = metrics.select_best(cfg)
    elif args.action == "report":
        engine.check_data(work, cfg)
        result = engine.report(work, cfg)
    elif args.action == "baseline_t0":
        # Optional repeat writes into the NEW output folder, never saved evidence.
        engine.cache_check(cfg)
        from week3 import infer
        result = infer.run_baselines({**cfg, "greedy_runs": str(work / "runs_baseline_t0")})
    else:
        for name in ("metadata/preparation_status.json", "selection.json", "reports/remaining_deliverables.json"):
            path = work / name
            print(name, json.dumps(read(path), indent=2) if path.is_file() else "not yet available")
        return
    if result is not None:
        brief = {k: v for k, v in result.items() if k not in ("summary_rows", "paired_rows", "source_rows", "rows")}
        print(json.dumps(brief, indent=2, default=str))


if __name__ == "__main__":
    main()
