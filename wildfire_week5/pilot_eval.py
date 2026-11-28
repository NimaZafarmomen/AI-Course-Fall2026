#!/usr/bin/env python3
"""Freeze a stratified 40-target dev subset and evaluate a NOW-only adapter."""
import argparse, collections, hashlib, json, random, sys, time
from pathlib import Path
R=Path(__file__).resolve().parent.parent; W=R/'wildfire_week4-1'; sys.path.insert(0,str(W/'arm_d')); import eval_dev as d
sys.path.insert(0,str(R/'wildfire_week3/code')); from week3.metrics import score_record, summarize
P=Path(__file__).resolve().parent; MAN=W/'manifests/figlib_dev400.jsonl'; IM=Path('/scratch/csusant/wildfire/data/figlib_full315/images'); MODEL=Path('/scratch/csusant/wildfire/models/Qwen2.5-VL-3B-Instruct')
p=argparse.ArgumentParser(); p.add_argument('--prepare',action='store_true'); p.add_argument('--adapter'); p.add_argument('--out'); a=p.parse_args()
if a.prepare:
    dev=d.read_jsonl(MAN); rows=[x for x in dev if d.select_reference(x,IM)['status'] in ('exact','substitute')]; rng=random.Random(42); groups=collections.defaultdict(list)
    for x in rows: groups[x['smoke_bin'] if x['smoke'] else 'negative'].append(x)
    print('strata', {k:len(v) for k,v in groups.items()})
    selected=[]
    for k,v in sorted(groups.items()):
        count=20 if k=='negative' else 4
        selected.extend(rng.sample(sorted(v,key=lambda x:x['image_id']),count))
    if len(selected)!=40: raise ValueError('expected five positive strata and negatives')
    path=P/'pilot40.jsonl'; path.write_text(''.join(json.dumps(x)+'\n' for x in selected)); print('wrote',path,hashlib.sha256(path.read_bytes()).hexdigest()); raise SystemExit
if not a.adapter or not a.out: p.error('--adapter and --out required')
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration,set_seed
out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
rows=d.read_jsonl(P/'pilot40.jsonl'); training=json.loads((P/'dataset/week5_train_B.json').read_text()); prompt=training[0]['messages'][0]['content'].replace('<image>\n','',1)
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(str(MODEL),torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval(); model=PeftModel.from_pretrained(model,a.adapter).eval(); proc=AutoProcessor.from_pretrained(str(MODEL),min_pixels=3136,max_pixels=2007040,use_fast=False,local_files_only=True)
scores=[]
with (out/'predictions.jsonl').open('w') as pred,(out/'scores.jsonl').open('w') as sf:
    for r in rows:
        with Image.open(IM/r['sequence_id']/Path(r['image_id']).name) as im: im=im.convert('RGB')
        text=proc.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}],tokenize=False,add_generation_prompt=True); inputs=proc(text=[text],images=[im],return_tensors='pt',padding=True); grid=inputs['image_grid_thw'].tolist()[0]; patch=proc.image_processor.patch_size; iw,ih=grid[2]*patch,grid[1]*patch; inputs=inputs.to('cuda:0'); set_seed(42); start=time.time()
        with torch.inference_mode(): tokens=model.generate(**inputs,do_sample=False,repetition_penalty=1.05,max_new_tokens=384)
        raw=proc.batch_decode(tokens[:,inputs.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]; parsed=d.parse_response(raw,iw,ih,r); prediction={'image_id':r['image_id'],'raw_response':raw,'input_width':iw,'input_height':ih,'seconds':time.time()-start,**parsed}; score=score_record(r,prediction); scores.append(score); pred.write(json.dumps(prediction)+'\n'); pred.flush(); sf.write(json.dumps(score)+'\n'); sf.flush(); print(len(scores),'/40',flush=True)
(out/'summary.json').write_text(json.dumps({'adapter':a.adapter,'pilot_sha256':hashlib.sha256((P/'pilot40.jsonl').read_bytes()).hexdigest(),'overall':summarize(scores,draws=0)},indent=2)+'\n')
