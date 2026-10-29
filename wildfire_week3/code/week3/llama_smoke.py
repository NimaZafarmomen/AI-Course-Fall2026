"""Ten-step, synthetic-only LLaMA-Factory 0.9.3 engineering check.

This adapter is disposable. It is never loaded by the wildfire experiment.
No manifest, wildfire image, annotation, or evaluation output is read here.

Verified against the v0.9.3 official sources:
https://github.com/hiyouga/LlamaFactory/blob/v0.9.3/examples/train_lora/qwen2_5vl_lora_sft.yaml
https://github.com/hiyouga/LlamaFactory/blob/v0.9.3/data/README.md
https://github.com/hiyouga/LlamaFactory/blob/v0.9.3/src/llamafactory/cli.py
https://github.com/hiyouga/LlamaFactory/blob/v0.9.3/src/llamafactory/hparams/parser.py
https://github.com/hiyouga/LlamaFactory/blob/v0.9.3/src/llamafactory/train/sft/workflow.py
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time


MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
VERSION = "0.9.3"
STEPS = 10


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _paths(cfg):
    project = Path(cfg.get("project_dir", cfg.get("project", "."))).expanduser().resolve()
    week3 = Path(cfg.get("week3_dir", project / "week3")).expanduser()
    if not week3.is_absolute():
        week3 = project / week3
    base = week3.resolve() / "llamafactory_dummy"
    name = cfg.get("llama_run_name", "qwen25vl3b_lora10")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("llama_run_name must contain only letters, digits, underscores or hyphens.")
    return project, base, base / name


def prepare(cfg):
    """Create a pinned configuration and eight artificial image/text examples.

    CPU-only; no model loading or training. cfg['model_revisions']['3b'] must be
    the same exact Hugging Face commit used by the main experiment. An optional
    cfg['llama_model_path'] may point at its local cached snapshot.
    """
    from PIL import Image, ImageDraw

    project, base, task = _paths(cfg)
    revision = cfg.get("model_revisions", {}).get("3b")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Set model_revisions['3b'] to the pinned 40-character Hugging Face commit.")
    model = str(cfg.get("llama_model_path") or MODEL)
    if model != MODEL:
        model_path = Path(model).expanduser().resolve()
        if not model_path.is_dir() or not (model_path / "config.json").is_file():
            raise FileNotFoundError(f"Invalid cached model snapshot: {model_path}")
        # An unversioned copy is not sufficient evidence of model provenance.
        if model_path.name != revision:
            raise ValueError("llama_model_path must be a Hugging Face snapshots/<pinned-commit> directory.")
        model = str(model_path)
    task.mkdir(parents=True, exist_ok=True)
    image_dir = task / "synthetic_images"
    image_dir.mkdir(exist_ok=True)
    palette = [("red", (220, 30, 30)), ("green", (30, 170, 50)),
               ("blue", (30, 60, 220)), ("yellow", (230, 210, 30))]
    records = []
    image_hashes = {}
    generated_images = {}
    for i in range(8):
        color, rgb = palette[i % len(palette)]
        picture = Image.new("RGB", (224, 224), (245, 245, 245))
        draw = ImageDraw.Draw(picture)
        shape = "rectangle" if i < 4 else "ellipse"
        getattr(draw, shape)((45, 45, 179, 179), fill=rgb)
        path = image_dir / f"synthetic_{i:02d}.png"
        image_bytes = io.BytesIO()
        picture.save(image_bytes, format="PNG")
        generated_images[path] = image_bytes.getvalue()
        image_hashes[path.name] = hashlib.sha256(generated_images[path]).hexdigest()
        records.append({
            "messages": [
                {"role": "user", "content": "<image>What color is the shape? Answer with the color only."},
                {"role": "assistant", "content": color},
            ],
            "images": [str(path)],
        })
    dataset_path = task / "synthetic_color_shapes.json"
    dataset_bytes = (json.dumps(records, indent=2, sort_keys=True) + "\n").encode()
    dataset_info = {
        "synthetic_color_shapes": {
            "file_name": dataset_path.name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {"role_tag": "role", "content_tag": "content",
                     "user_tag": "user", "assistant_tag": "assistant"},
        }
    }
    output = task / "adapter"
    train_cfg = {
        "model_name_or_path": model, "model_revision": revision,
        "trust_remote_code": False, "flash_attn": "sdpa",
        "image_min_pixels": 56 * 56, "image_max_pixels": 262144,
        "stage": "sft", "do_train": True, "do_eval": False,
        "finetuning_type": "lora", "lora_rank": 8,
        "lora_alpha": 16, "lora_target": "all",
        "freeze_vision_tower": True, "freeze_multi_modal_projector": True,
        "dataset": "synthetic_color_shapes", "dataset_dir": str(task),
        "template": "qwen2_vl", "cutoff_len": 2048,
        "max_samples": len(records), "overwrite_cache": True,
        "preprocessing_num_workers": 1, "dataloader_num_workers": 0,
        "output_dir": str(output), "logging_steps": 1,
        "save_strategy": "steps", "save_steps": STEPS,
        "save_total_limit": 1, "save_only_model": False,
        "plot_loss": False, "overwrite_output_dir": False,
        "report_to": "none", "push_to_hub": False,
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 1,
        "gradient_checkpointing": True, "learning_rate": 1e-4,
        "max_steps": STEPS, "lr_scheduler_type": "linear",
        "warmup_ratio": 0.0, "bf16": True, "fp16": False,
        "optim": "adamw_torch", "seed": 42, "data_seed": 42,
        "resume_from_checkpoint": None,
    }
    provenance = {
        "purpose": "Engineering smoke check only; never use this adapter for project evaluation.",
        "data_origin": "Eight 224x224 images generated from blank RGB canvases and geometric shapes.",
        "uses_frozen_test_data": False, "model_id": MODEL,
        "model_revision": revision, "llamafactory_version": VERSION,
        "resolution_note": "262144 maximum pixels / 2048 tokens is a dummy-training setting, not the main experiment resolution policy.",
        "image_sha256": image_hashes, "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "train_config": train_cfg,
    }
    digest = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    status_path = task / "status.json"
    if status_path.exists():
        previous = json.loads(status_path.read_text())
        if previous.get("fingerprint") != digest:
            raise RuntimeError("Existing dummy run has different inputs. Choose a new llama_run_name; old artifacts are preserved.")
    for path, data in generated_images.items():
        path.write_bytes(data)
    _write(dataset_path, records)
    _write(task / "dataset_info.json", dataset_info)
    _write(task / "train.json", train_cfg)
    _write(task / "provenance.json", provenance)
    if not status_path.exists():
        _write(status_path, {"status": "prepared_only", "fingerprint": digest,
                             "training_completed": False})
    return {"task_dir": str(task), "config": str(task / "train.json"),
            "output_dir": str(output), "status": str(status_path),
            "fingerprint": digest, "project_dir": str(project)}


def validate(output_dir):
    """Validate evidence of exactly ten optimizer steps and a saved LoRA adapter.

    This validates disk evidence only. run() additionally requires a successful
    process exit (or previously recorded verified completion).
    """
    output = Path(output_dir)
    state_path = output / "trainer_state.json"
    adapter_config = output / "adapter_config.json"
    weights = next((output / name for name in ("adapter_model.safetensors", "adapter_model.bin")
                    if (output / name).is_file() and (output / name).stat().st_size > 0), None)
    if not state_path.is_file() or not adapter_config.is_file() or weights is None:
        raise RuntimeError("Dummy LoRA is not complete: trainer_state.json and a nonempty saved adapter are required.")
    state = json.loads(state_path.read_text())
    if state.get("global_step") != STEPS:
        raise RuntimeError(f"Expected exactly {STEPS} optimizer steps; found {state.get('global_step')!r}.")
    ac = json.loads(adapter_config.read_text())
    if ac.get("peft_type") != "LORA" or ac.get("r") != 8:
        raise RuntimeError("Saved adapter is not the requested rank-8 LoRA adapter.")
    loss_rows = [r for r in state.get("log_history", []) if "loss" in r]
    if not loss_rows or not any(r.get("step") == STEPS for r in loss_rows):
        raise RuntimeError("Missing logged training loss at step 10.")
    for row in loss_rows:
        if not isinstance(row["loss"], (int, float)) or not math.isfinite(row["loss"]):
            raise RuntimeError("Non-finite loss in the dummy training log.")
        if "grad_norm" in row and not math.isfinite(row["grad_norm"]):
            raise RuntimeError("Non-finite gradient norm in the dummy training log.")
    metrics_path = output / "train_results.json"
    if not metrics_path.is_file():
        raise RuntimeError("Missing final train_results.json; final training save did not complete.")
    metrics = json.loads(metrics_path.read_text())
    train_loss = metrics.get("train_loss")
    if not isinstance(train_loss, (int, float)) or not math.isfinite(train_loss):
        raise RuntimeError("Missing or non-finite final train_loss.")
    return {"global_step": STEPS, "lora_rank": 8, "train_loss": train_loss,
            "adapter_weights": str(weights), "adapter_sha256": _hash(weights),
            "trainer_state_sha256": _hash(state_path)}


def run(cfg):
    """Run in the separate LLaMA-Factory environment, then verify completion.

    A successful previous identical run is reused. LLaMA-Factory resumes an
    existing checkpoint automatically; an incomplete run with no checkpoint
    requires a new llama_run_name and is never silently erased.
    """
    info = prepare(cfg)
    task, output = Path(info["task_dir"]), Path(info["output_dir"])
    state = json.loads(Path(info["status"]).read_text())
    if state.get("status") == "complete" and state.get("exit_code") == 0:
        evidence = validate(output)
        print(f"Verified existing LLaMA-Factory 10-step check: {task}", flush=True)
        return {**info, **state, "evidence": evidence}
    python = Path(cfg.get("llama_python") or Path(info["project_dir"]) / ".venv-llamafactory/bin/python").expanduser()
    if not python.is_absolute():
        python = Path(info["project_dir"]) / python
    if not python.is_file():
        raise FileNotFoundError(f"Missing LLaMA-Factory environment: {python}. Run setup_llamafactory first.")
    if output.exists() and any(output.iterdir()):
        checkpoints = list(output.glob("checkpoint-*/trainer_state.json"))
        if not checkpoints:
            raise RuntimeError("Incomplete dummy output has no resumable checkpoint. Choose another llama_run_name; do not delete evidence.")
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(Path(info["project_dir"]) / ".cache" / "huggingface"))
    # Restrict this small engineering check to the first GPU already assigned to
    # the process. No extra GPUs are requested or selected outside that set.
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[0]
    else:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    env["FORCE_TORCHRUN"] = "0"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if cfg.get("offline", False):
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    preflight_code = (
        "import json,sys,torch; from importlib.metadata import version; "
        "v=version('llamafactory'); "
        "d={'python':sys.version,'llamafactory':v,'torch':torch.__version__,"
        "'transformers':version('transformers'),'peft':version('peft'),"
        "'cuda_available':torch.cuda.is_available(),"
        "'bf16_supported':torch.cuda.is_available() and torch.cuda.is_bf16_supported()}; "
        "print(json.dumps(d)); "
        "assert v=='0.9.3', 'Expected LLaMA-Factory 0.9.3'; "
        "assert d['cuda_available'], 'Run on an allocated CUDA GPU node'; "
        "assert d['bf16_supported'], 'This configured check requires a BF16-capable GPU'"
    )
    check = subprocess.run([str(python), "-c", preflight_code], cwd=task, env=env,
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (task / "preflight.log").write_text(check.stdout)
    if check.returncode:
        _write(info["status"], {"status": "preflight_failed", "training_completed": False,
                               "fingerprint": info["fingerprint"], "exit_code": check.returncode})
        raise RuntimeError(f"LLaMA-Factory environment/GPU preflight failed. See {task / 'preflight.log'}\n{check.stdout}")
    command = [str(python), "-m", "llamafactory.cli", "train", info["config"]]
    started = time.time()
    running = {"status": "running", "training_completed": False, "started_unix": started,
               "fingerprint": info["fingerprint"], "command": command}
    _write(info["status"], running)
    try:
        with (task / "train.log").open("a", buffering=1) as log:
            log.write(f"\nStarted {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}: {json.dumps(command)}\n")
            proc = subprocess.Popen(command, cwd=task, env=env, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
            try:
                for line in proc.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
                code = proc.wait()
            except BaseException:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
        if code:
            raise RuntimeError(f"LLaMA-Factory exited {code}; inspect {task / 'train.log'}")
        evidence = validate(output)
    except BaseException as exc:
        _write(info["status"], {**running, "status": "failed", "error": str(exc),
                               "finished_unix": time.time(), "exit_code": locals().get("code")})
        raise
    complete = {**running, "status": "complete", "training_completed": True,
                "finished_unix": time.time(), "exit_code": 0, "evidence": evidence}
    _write(info["status"], complete)
    print(f"Verified: ten LoRA optimizer steps plus saved adapter. Evidence: {task}", flush=True)
    return {**info, **complete}
