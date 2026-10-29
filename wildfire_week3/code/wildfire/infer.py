"""One GPU, one image at a time; checkpoint every response and resume safely."""
from __future__ import annotations
import argparse
import contextlib
import copy
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from .common import (classification, digest, parse_boxes, read_jsonl, rescale_boxes,
                     sha256_file, validate_manifest, write_json)

MODELS = {"3b": "Qwen/Qwen2.5-VL-3B-Instruct", "7b": "Qwen/Qwen2.5-VL-7B-Instruct"}


def task_generation_config(base_config, temperature, repetition_penalty, max_new_tokens):
    """Return the complete config actually passed to generate, plus its overrides."""
    overrides = {
        'max_new_tokens':max_new_tokens, 'do_sample':temperature>0,
        'num_beams':1, 'num_return_sequences':1, 'use_cache':True,
        'repetition_penalty':repetition_penalty,
        # Neutral values in greedy mode; temperature=0 is represented by do_sample=False.
        'temperature':temperature if temperature>0 else 1.0,
        'top_p':1.0, 'top_k':0 if temperature>0 else 50,
    }
    effective = copy.deepcopy(base_config)
    unused = effective.update(**overrides)
    if unused:
        raise ValueError(f'Unrecognized generation settings: {unused}')
    effective.validate()
    return effective, overrides


def decoding_signature(config):
    """Ignore serialization metadata, preserving all decoding controls and token IDs."""
    return {k:v for k,v in config.to_dict().items()
            if not k.startswith('_') and k != 'transformers_version'}


def append_response(path, value):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush(); os.fsync(f.fileno())


def recover_jsonl(path):
    """Only an interrupted final line is repairable; earlier corruption is fatal."""
    if not path.exists():
        return []
    data = path.read_bytes(); lines = data.splitlines(keepends=True)
    rows, offset = [], 0
    for i,line in enumerate(lines):
        try:
            row = json.loads(line)
        except ValueError:
            if i != len(lines)-1:
                raise ValueError(f"Corrupt prediction line {i+1}: {path}")
            path.with_suffix('.interrupted_tail.txt').write_bytes(line)
            with path.open('r+b') as f: f.truncate(offset)
            print("Recovered incomplete final response line.")
            break
        rows.append(row); offset += len(line)
    if rows and path.stat().st_size and not path.read_bytes().endswith(b'\n'):
        with path.open('ab') as f: f.write(b'\n')
    return rows


@contextlib.contextmanager
def run_lock(folder):
    # Advisory flock releases automatically on process exit, even after a crash.
    import fcntl
    with (folder / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is already writing {folder}")
        yield


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True); p.add_argument('--prompts',default='data/prompts/prompts.json')
    p.add_argument('--model',choices=list(MODELS),required=True); p.add_argument('--revision',default='main')
    p.add_argument('--output',required=True); p.add_argument('--limit',type=int,default=0)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--temperature',type=float,default=0.5)
    p.add_argument('--repetition-penalty',type=float,default=1.05)
    p.add_argument('--max-pixels',type=int,default=16384*28*28)
    p.add_argument('--min-pixels',type=int,default=4*28*28)
    p.add_argument('--max-new-tokens',type=int,default=384)
    p.add_argument('--dtype',choices=['bfloat16','float16'],default='bfloat16')
    p.add_argument('--offline',action='store_true'); p.add_argument('--allow-provisional',action='store_true')
    a=p.parse_args()
    if not math.isfinite(a.temperature) or a.temperature < 0 or not math.isfinite(a.repetition_penalty) or a.repetition_penalty <= 0 or a.min_pixels <= 0 or a.max_pixels < a.min_pixels:
        p.error('Invalid temperature, repetition penalty, or pixel limits')
    rows=read_jsonl(a.manifest); validate_manifest(rows)
    if a.limit:
        rows=rows[:a.limit]
    if not a.allow_provisional and any(not r.get('group_verified') or r.get('provisional_grouping') for r in rows):
        raise ValueError('Event grouping is not reviewed. Review/freeze it, or use --allow-provisional only for a debug run.')
    if any(r.get('split') != 'test' for r in rows):
        raise ValueError('Inference expects a frozen held-out test manifest')
    for r in rows:
        if r.get('sha256') != sha256_file(r['image_path']):
            raise ValueError(f"Image changed after freezing: {r['image_id']}")
    prompts=json.loads(Path(a.prompts).read_text())
    for name in ('classification','smokebench','native'):
        if not isinstance(prompts.get(name),str) or not prompts[name]:
            raise ValueError(f'Missing prompt {name}; run download prompts first')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    with run_lock(out):
        run(a,rows,prompts,out)


def run(a,rows,prompts,out):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU not available. Run on a GPU node; this script will not silently use CPU.')
    if a.dtype=='bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('This GPU does not support bfloat16; pass --dtype float16 for BOTH models.')
    model_id=MODELS[a.model]
    processor=AutoProcessor.from_pretrained(model_id,revision=a.revision,local_files_only=a.offline,
                                           min_pixels=a.min_pixels,max_pixels=a.max_pixels)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,revision=a.revision,local_files_only=a.offline,
        torch_dtype=getattr(torch,a.dtype),device_map={'':'cuda:0'},attn_implementation='sdpa')
    model.eval()
    original_generation_config = model.generation_config.to_dict()
    generation_configs, generation_overrides = {}, {}
    for task in ('classification','smokebench','native'):
        generation_configs[task], generation_overrides[task] = task_generation_config(
            model.generation_config, a.temperature, a.repetition_penalty,
            8 if task=='classification' else a.max_new_tokens)
    patch_size=getattr(processor.image_processor,'patch_size',14)
    packages={k:importlib.metadata.version(k) for k in ('torch','transformers','accelerate','pillow')}
    config={
        'model_id':model_id,'requested_revision':a.revision,'resolved_revision':getattr(model.config,'_commit_hash',None),
        'processor_revision':getattr(processor.tokenizer,'init_kwargs',{}).get('_commit_hash'),
        'manifest_sha256':sha256_file(a.manifest),'selected_ids':[r['image_id'] for r in rows],
        'prompts':{k:prompts[k] for k in ('classification','smokebench','native')},
        'seed':a.seed,'temperature':a.temperature,'top_p':1.0,'top_k':0 if a.temperature>0 else 50,
        'sampling_active':a.temperature>0,'repetition_penalty':a.repetition_penalty,
        'model_generation_config':original_generation_config,
        'generation_overrides':generation_overrides,
        'effective_generation_config':{k:v.to_dict() for k,v in generation_configs.items()},
        'effective_decoding_signature':{k:decoding_signature(v) for k,v in generation_configs.items()},
        'classification_parser':'boolean_optional_single_period_v1',
        'min_pixels':a.min_pixels,'max_pixels':a.max_pixels,'dtype':a.dtype,
        'max_new_tokens':a.max_new_tokens,'attention':'sdpa','coordinate_frame':'resized_processor_pixels',
        'packages':packages,'code_sha256':digest({p.name:sha256_file(p) for p in Path(__file__).parent.glob('*.py')}),
        'provisional':any(not r.get('group_verified') or r.get('provisional_grouping') for r in rows)}
    config_id=digest(config)
    meta_path=out/'run.json'
    if meta_path.exists():
        old=json.loads(meta_path.read_text())
        if old['config_id']!=config_id:
            raise ValueError('This output directory belongs to a different model/data/prompt/config/code version. Use a new --output directory.')
    else:
        write_json(meta_path,{'config_id':config_id,'config':config,'python':sys.version,
                    'platform':platform.platform(),'gpu':torch.cuda.get_device_name(0),
                    'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,'created_at':time.time()})
    predictions=out/'predictions.jsonl'
    completed=recover_jsonl(predictions)
    done={(r['image_id'],r['task']) for r in completed}
    if len(done)!=len(completed) or any(r['config_id']!=config_id for r in completed):
        raise ValueError('Duplicate or mixed-configuration prediction log')
    total=len(rows)*3
    print(f'{model_id}: {len(done)}/{total} responses already saved; GPU={torch.cuda.get_device_name(0)}',flush=True)
    for row in rows:
        if all((row['image_id'],task) in done for task in config['prompts']):
            continue
        with Image.open(row['image_path']) as src:
            im=src.convert('RGB')
        for task,prompt in config['prompts'].items():
            if (row['image_id'],task) in done:
                continue
            # Same stochastic seed for the two box formats of the same image.
            seed_task='classification' if task=='classification' else 'grounding'
            generation_seed=int(digest([a.seed,row['image_id'],seed_task])[:8],16)
            set_seed(generation_seed)
            messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
            text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[text],images=[im],padding=True,return_tensors='pt')
            grid=inputs['image_grid_thw'][0].tolist()
            ih,iw=int(grid[1]*patch_size),int(grid[2]*patch_size)
            inputs=inputs.to('cuda:0')
            effective_generation = generation_configs[task]
            started=time.perf_counter()
            try:
                with torch.inference_mode():
                    output=model.generate(**inputs,generation_config=effective_generation)
                torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError:
                print('GPU OOM. Saved responses are intact. Do not change resolution mid-run; use a larger GPU or start BOTH models in new output directories at a declared lower max-pixels.',file=sys.stderr)
                raise
            tokens=output[:,inputs.input_ids.shape[1]:]
            raw=processor.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
            record={'config_id':config_id,'image_id':row['image_id'],'task':task,'raw_response':raw,
                    'input_width':iw,'input_height':ih,'original_width':row['width'],'original_height':row['height'],
                    'generation_seed':generation_seed,'generated_tokens':tokens.shape[1],
                    'input_tokens':inputs.input_ids.shape[1],
                    'visual_tokens':int(grid[0]*grid[1]*grid[2])//getattr(processor.image_processor,'merge_size',2)**2,
                    'effective_generation_config_sha256':digest(config['effective_generation_config'][task]),
                    'at_token_limit':tokens.shape[1]>=effective_generation.max_new_tokens,
                    'seconds':time.perf_counter()-started}
            if task=='classification':
                relaxed, strict = classification(raw), classification(raw, strict=True)
                record.update(class_prediction=relaxed,class_prediction_strict=strict,
                              classification_period_recovered=relaxed is not None and strict is None,
                              strict_parse_status='ok' if strict is not None else 'invalid_boolean',
                              parse_status='ok' if relaxed is not None else 'invalid_boolean')
            else:
                boxes,status,compliant=parse_boxes(raw,task)
                scaled,clipped=rescale_boxes(boxes,iw,ih,row['width'],row['height'])
                record.update(boxes_input_pixels=boxes,boxes_original_pixels=scaled,parse_status=status,
                              schema_compliant=compliant,coordinates_clipped=clipped)
            append_response(predictions,record); done.add((row['image_id'],task))
            print(f'{len(done)}/{total} | {a.model} | {task} | {record["parse_status"]} | {record["seconds"]:.1f}s',flush=True)
            del inputs,output,tokens
        im.close()
    write_json(out/'completion.json',{'responses':len(done),'images':len(rows),'finished_at':time.time(),'config_id':config_id})
    print(f'Complete: {predictions}')


if __name__=='__main__':
    main()
