"""Greedy temporal inference with locked provenance and per-image resume."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

from wildfire.common import digest, read_jsonl, sha256_file, validate_manifest, write_json
from wildfire.infer import (MODELS, append_response, recover_jsonl, run_lock,
                            task_generation_config)
from . import data, vision

TEMPORAL = ('two_image', 'composite', 'overlay')
CONTROLS = ('single', 'same_twice')


def models_requested(cfg):
    value = cfg.get('model', 'both')
    if value == 'both':
        return ['3b', '7b']
    if value not in MODELS:
        raise ValueError('model must be 3b, 7b, or both')
    return [value]


def model_revision(cfg, model):
    revision = cfg['model_revisions'][model]
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Use the immutable model commit from the original run.json')
    path = Path(cfg['original_runs']) / model / 'run.json'
    if path.exists():
        original = json.loads(path.read_text())['config']
        if original.get('resolved_revision') != revision:
            raise ValueError(f'Model revision differs from original {model} baseline')
        for key in ('min_pixels', 'max_pixels', 'repetition_penalty', 'dtype'):
            if key in cfg and key in original and cfg[key] != original[key]:
                raise ValueError(f'{key} must match original Week 2 for this comparison')
    return revision


def assert_experiment_policy(cfg):
    # The course experiment fixes these settings. A different protocol belongs
    # in a new, explicitly described experiment, not this output directory.
    if cfg.get('temperature', 0) != 0:
        raise ValueError('Week 3 comparisons require greedy decoding')
    if int(cfg.get('max_new_tokens', 512)) != 512:
        raise ValueError('Use the declared 512-token reasoning budget for every condition')
    if sorted(cfg.get('ks', [1, 3, 5, 10])) != [1, 3, 5, 10]:
        raise ValueError('The required k sweep is 1,3,5,10 minutes')
    rows = data._frozen(cfg)
    if len(rows) != 500 or sum(bool(r['smoke']) for r in rows) != 250:
        raise ValueError('Official experiment requires the original 250 positives + 250 negatives')
    return rows


def resolved_frozen_rows(cfg):
    """Resolve runtime paths without writing to the official manifest."""
    rows = assert_experiment_policy(cfg)
    output = []
    for row in rows:
        relative = Path(row['sequence_id']) / Path(row['image_path']).name
        candidates = [Path(row['image_path']).expanduser(),
                      Path(cfg['full_figlib_dir']) / 'images' / relative]
        if cfg.get('original_image_root'):
            candidates.append(Path(cfg['original_image_root']) / relative)
        present = [p.resolve() for p in candidates if p.is_file()]
        if not present:
            raise FileNotFoundError(f'Missing original frozen pixels: {row["image_id"]}; '
                                    'set original_image_root or download the full release')
        path = present[0]
        if sha256_file(path) != row['sha256']:
            raise ValueError(f'Original frozen image changed: {row["image_id"]}')
        output.append(dict(row, image_path=str(path)))
    validate_manifest(output)
    return output


def run_baselines(cfg):
    """Run the unmodified Week 2 engine at temperature 0 into a new directory."""
    from wildfire.infer import run
    rows = resolved_frozen_rows(cfg)
    prompts = json.loads(Path(cfg['prompts']).read_text())
    for key in ('classification', 'smokebench', 'native'):
        if not isinstance(prompts.get(key), str) or not prompts[key].strip():
            raise ValueError(f'Missing original prompt {key}')
    for model in models_requested(cfg):
        # Confirm we use exactly the original prompt texts, not a hand-copied variant.
        original_path = Path(cfg['original_runs']) / model / 'run.json'
        if original_path.exists():
            original = json.loads(original_path.read_text())['config']
            if original['prompts'] != {k: prompts[k] for k in ('classification', 'smokebench', 'native')}:
                raise ValueError('Prompt texts differ from saved Week 2 run configuration')
        out = Path(cfg.get('greedy_runs', Path(cfg['week3_dir']) / 'runs_baseline_t0')) / model
        out.mkdir(parents=True, exist_ok=True)
        args = argparse.Namespace(manifest=cfg['manifest'], model=model,
            revision=model_revision(cfg, model), offline=bool(cfg.get('offline', False)),
            seed=int(cfg.get('seed', 42)), temperature=0.0,
            repetition_penalty=float(cfg.get('repetition_penalty', 1.05)),
            min_pixels=int(cfg.get('min_pixels', 3136)),
            max_pixels=int(cfg.get('max_pixels', 12845056)),
            max_new_tokens=384, dtype=cfg.get('dtype', 'bfloat16'))
        with run_lock(out):
            run(args, rows, prompts, out)
        gc.collect()
        import torch
        torch.cuda.empty_cache()


def make_plan(current, pairs, condition, k):
    """Keep all 500 controls; temporal eligibility is explicit for each k."""
    current_by_id = {r['image_id']: r for r in current}
    if len(current_by_id) != len(current):
        raise ValueError('Duplicate current image IDs')
    if condition in CONTROLS:
        if k != 0:
            raise ValueError('Controls use k=0; reports match them to each temporal cohort')
        return [dict(row=r, pair=None) for r in current]
    if condition not in TEMPORAL or k not in (1, 3, 5, 10):
        raise ValueError('Unknown condition/k')
    matching = [p for p in pairs if p['k'] == k]
    by_id = {p['image_id']: p for p in matching}
    if len(by_id) != len(matching) or set(by_id) != set(current_by_id):
        raise ValueError('Temporal pairing log must include exactly one request per frozen image and k')
    output = []
    for row in current:
        pair = by_id[row['image_id']]
        if pair['status'] not in ('exact', 'substitute', 'skip'):
            raise ValueError('Unknown temporal pairing status')
        if pair['status'] == 'skip':
            continue
        if not pair.get('before_path'):
            raise ValueError('Eligible pair has no BEFORE path')
        output.append(dict(row=row, pair=pair))
    return output


def base_config(cfg, model, condition, k, plan):
    source_dir = Path(__file__).parent
    metadata = Path(cfg['week3_dir'])/'metadata'
    provenance = {name: sha256_file(metadata/name) for name in
                  ('current_frames.jsonl', 'pairs.jsonl', 'event_map_full315.csv')}
    settings = {key: cfg.get(key, default) for key, default in (
        ('seed', 42), ('min_pixels', 3136), ('max_pixels', 12845056),
        ('repetition_penalty', 1.05), ('dtype', 'bfloat16'),
        ('max_new_tokens', 512), ('overlay_threshold', 20.),
        ('overlay_percentile', 95.), ('overlay_alpha', .55),
        ('composite_header_pixels', 56))}
    return dict(settings, manifest_sha256=sha256_file(cfg['manifest']),
        data_provenance=provenance,
        selected_ids=[p['row']['image_id'] for p in plan], model=model,
        model_id=MODELS[model], requested_revision=model_revision(cfg, model),
        condition=condition, k=k, temperature=0.0, do_sample=False,
        coordinate_frame='processor_resized_absolute_pixels', attention='sdpa',
        prompt=vision.prompt(condition, {}),
        pair_plan_sha256=digest([{'image_id':p['row']['image_id'],
            'now_sha256':p['row']['sha256'], 'pair':p['pair']} for p in plan]),
        code_sha256=digest({p.name:sha256_file(p) for p in source_dir.glob('*.py')}),
        baseline_common_sha256=sha256_file(source_dir.parent/'wildfire'/'common.py'),
        cohort_policy='Controls: all frozen images. Temporal: eligible pairs. Reports: matched common cohorts.',
        test_based_format_selection='Exploratory; no new held-out confirmation set used')


def validate_resume(records, selected_ids, config_id):
    ids = [r['image_id'] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate image prediction in checkpoint')
    if set(ids) - set(selected_ids):
        raise ValueError('Checkpoint includes images outside this run cohort')
    if any(r.get('config_id') != config_id for r in records):
        raise ValueError('Mixed configuration IDs in checkpoint')
    return set(ids)


def _already_complete(out, requested):
    meta_path, complete_path = out/'run.json', out/'completion.json'
    if not meta_path.exists():
        if (out/'predictions.jsonl').exists():
            raise ValueError(f'Predictions without provenance in {out}')
        return False
    meta = json.loads(meta_path.read_text())
    if meta.get('requested_config') != requested:
        raise ValueError(f'Run configuration changed: {out}. Keep original code/config to resume; '
                         'choose a new week3_dir for a separately declared experiment.')
    if not complete_path.exists():
        return False
    complete = json.loads(complete_path.read_text())
    records = read_jsonl(out/'predictions.jsonl')
    done = validate_resume(records, requested['selected_ids'], meta['config_id'])
    if complete.get('config_id') != meta['config_id'] or done != set(requested['selected_ids']):
        raise ValueError(f'Completion marker disagrees with saved predictions in {out}')
    return True


def _backend(cfg, model):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError('Run inference inside an allocated CUDA GPU job; no CPU fallback.')
    dtype = cfg.get('dtype', 'bfloat16')
    if dtype != 'bfloat16' or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This protocol uses BF16 on a supported GPU, matching the saved baseline.')
    revision = model_revision(cfg, model)
    processor = AutoProcessor.from_pretrained(MODELS[model], revision=revision,
        local_files_only=bool(cfg.get('offline', False)),
        min_pixels=int(cfg.get('min_pixels', 3136)),
        max_pixels=int(cfg.get('max_pixels', 12845056)))
    network = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODELS[model],
        revision=revision, local_files_only=bool(cfg.get('offline', False)),
        torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa')
    network.eval()
    if getattr(network.config, '_commit_hash', None) not in (revision, None):
        raise ValueError('Loaded model commit does not match the pinned original revision')
    generation, _ = task_generation_config(network.generation_config, 0.,
        float(cfg.get('repetition_penalty', 1.05)), int(cfg.get('max_new_tokens', 512)))
    return processor, network, generation


def _run_condition(cfg, model, condition, k, plan, out, requested, backend):
    import torch
    from transformers import set_seed
    processor, network, generation = backend
    packages = {key: importlib.metadata.version(key) for key in ('torch', 'transformers', 'accelerate', 'pillow', 'numpy')}
    config = dict(requested, packages=packages,
        effective_generation_config=generation.to_dict(),
        resolved_revision=getattr(network.config, '_commit_hash', None),
        processor_revision=getattr(processor.tokenizer, 'init_kwargs', {}).get('_commit_hash'))
    config_id = digest(config)
    meta_path = out/'run.json'
    if meta_path.exists():
        if json.loads(meta_path.read_text())['config_id'] != config_id:
            raise ValueError('Effective decoding settings or package versions changed; cannot mix runs')
    else:
        write_json(meta_path, dict(config_id=config_id, config=config, requested_config=requested,
            python=sys.version, platform=platform.platform(), created_at=time.time(),
            gpu=torch.cuda.get_device_name(0), gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory))
    predictions = out/'predictions.jsonl'
    records = recover_jsonl(predictions)
    done = validate_resume(records, config['selected_ids'], config_id)
    print(f'{model}/{condition}/k{k}: {len(done)}/{len(plan)} saved', flush=True)
    hash_cache = {}
    def checked_hash(path, expected=None):
        path = str(path)
        if path not in hash_cache:
            hash_cache[path] = sha256_file(path)
        if expected and hash_cache[path] != expected:
            raise ValueError(f'Input image changed after preparation: {path}')
        return hash_cache[path]
    for item in plan:
        row, pair = item['row'], item['pair']
        if row['image_id'] in done:
            continue
        now_path = row['resolved_image_path']
        before_path = pair['before_path'] if pair else now_path if condition == 'same_twice' else None
        now_sha = checked_hash(now_path, row['sha256'])
        before_sha = checked_hash(before_path, pair['before_sha256'] if pair else row['sha256']) if before_path else None
        images, geometry, aux = vision.render_inputs(now_path, before_path, condition, cfg)
        if geometry['original_now_size'] != [row['width'], row['height']]:
            raise ValueError('Runtime NOW dimensions differ from the frozen annotations')
        prompt = vision.prompt(condition, geometry)
        content = []
        if len(images) == 2:
            content = [{'type':'text','text':'BEFORE:'}, {'type':'image'},
                       {'type':'text','text':'NOW:'}, {'type':'image'}]
        else:
            content = [{'type':'image'}]
        content.append({'type':'text', 'text':prompt})
        text = processor.apply_chat_template([{'role':'user', 'content':content}], tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=images, padding=True, return_tensors='pt')
        grids = inputs['image_grid_thw'].tolist()
        patch = int(getattr(processor.image_processor, 'patch_size', 14))
        processed_sizes = [[int(g[2]*patch), int(g[1]*patch)] for g in grids]
        if len(processed_sizes) != len(images):
            raise ValueError('Processor changed supplied image count')
        inputs = inputs.to('cuda:0')
        # Conditions share a seed for each current image; decoding remains greedy.
        generation_seed = int(digest([cfg.get('seed', 42), row['image_id'], 'temporal'])[:8], 16)
        set_seed(generation_seed)
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                output = network.generate(**inputs, generation_config=generation)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            print('GPU memory exhausted. Saved records are intact. Resume on a larger GPU; '
                  'the script does not silently resize images or skip failures.', file=sys.stderr, flush=True)
            raise
        tokens = output[:, inputs.input_ids.shape[1]:]
        raw = processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        parsed = vision.parse_response(raw)
        projected, flags = vision.project_boxes(parsed['boxes'], geometry, processed_sizes)
        record = dict(config_id=config_id, image_id=row['image_id'], event_id=row['event_id'],
            sequence_id=row['sequence_id'], model=model, condition=condition, k=k,
            minutes_since_visible_plume=row['minutes_since_visible_plume'],
            nonwildfire=row['nonwildfire'], now_path=now_path, before_path=before_path,
            now_sha256=now_sha, before_sha256=before_sha, pair=pair,
            raw_response=raw, reasoning_text=parsed['reasoning_text'],
            smoke_prediction=parsed['class_prediction'], classification_status=parsed['classification_status'],
            parse_status=parsed['parse_status'], schema_compliant=parsed['schema_compliant'],
            decision_box_consistent=parsed['decision_box_consistent'],
            boxes_input_pixels=parsed['boxes'], boxes_original_pixels=projected,
            geometry=geometry, presentation=aux, coordinate_flags=flags,
            processed_sizes=processed_sizes, generation_seed=generation_seed,
            generated_tokens=int(tokens.shape[1]), input_tokens=int(inputs.input_ids.shape[1]),
            visual_tokens=sum(int(g[0]*g[1]*g[2])//int(getattr(processor.image_processor,'merge_size',2))**2 for g in grids),
            at_token_limit=int(tokens.shape[1]) >= generation.max_new_tokens,
            seconds=time.perf_counter()-started)
        append_response(predictions, record)
        done.add(row['image_id'])
        print(f'{model}/{condition}/k{k} {len(done)}/{len(plan)} {record["parse_status"]} {record["seconds"]:.1f}s', flush=True)
        for image in images:
            image.close()
        del inputs, output, tokens
    if not predictions.exists():
        predictions.touch()  # Explicitly represent an empty eligible cohort.
    write_json(out/'completion.json', dict(config_id=config_id, responses=len(done), images=len(plan), finished_at=time.time()))


def run_stage(cfg, stage):
    assert_experiment_policy(cfg)
    current, pairs = data.load_current(cfg), data.load_pairs(cfg)
    if stage not in ('a', 'b'):
        raise ValueError('stage must be a or b')
    selection = None
    if stage == 'b':
        from .metrics import select_best
        selection = select_best(cfg)
    for model in models_requested(cfg):
        if stage == 'a':
            conditions = [(c, 0) for c in CONTROLS] + [(c, 3) for c in TEMPORAL]
        else:
            # The selection object is written by metrics after complete matched
            # Step A evaluation. It must not silently select unfinished runs.
            selected = selection.get('best_formats', {}).get(model)
            if isinstance(selected, dict):
                selected = selected.get('condition', selected.get('format'))
            if selected not in TEMPORAL:
                raise ValueError(f'No valid Step A format selection for {model}: {selection}')
            conditions = [(selected, k) for k in cfg.get('ks', [1, 3, 5, 10])]
        backend = None
        for condition, k in conditions:
            plan = make_plan(current, pairs, condition, k)
            out = Path(cfg['week3_dir'])/'runs'/model/condition/f'k{k}'
            out.mkdir(parents=True, exist_ok=True)
            requested = base_config(cfg, model, condition, k, plan)
            with run_lock(out):
                if _already_complete(out, requested):
                    print(f'Reusing complete {model}/{condition}/k{k}', flush=True)
                    continue
                if backend is None:
                    backend = _backend(cfg, model)
                _run_condition(cfg, model, condition, k, plan, out, requested, backend)
        if backend is not None:
            del backend
            gc.collect()
            import torch
            torch.cuda.empty_cache()
