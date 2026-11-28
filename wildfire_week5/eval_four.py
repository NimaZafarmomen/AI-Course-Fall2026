#!/usr/bin/env python3
import argparse, collections, hashlib, json, sys, time
from pathlib import Path
P=Path(__file__).resolve().parent; ROOT=P.parent; W=ROOT/'wildfire_week4-1'; sys.path[:0]=[str(W/'arm_d'),str(W/'arm_e'),str(ROOT/'wildfire_week3/code')]
import eval_dev as d, change_hint
from week3.metrics import score_record,summarize
from PIL import Image
import torch
from peft import PeftModel
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration,set_seed
ap=argparse.ArgumentParser(); ap.add_argument('--arm',choices=list('ABDE'),required=True); ap.add_argument('--adapter',required=True); ap.add_argument('--out',required=True); a=ap.parse_args()
manifest=W/'manifests/figlib_dev400.jsonl'; image_root=Path('/scratch/csusant/wildfire/data/figlib_full315/images'); model_path='/scratch/csusant/wildfire/models/Qwen2.5-VL-3B-Instruct'; rows=d.read_jsonl(manifest); plan=[d.select_reference(r,image_root) for r in rows]; out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
run={'arm':a.arm,'adapter':a.adapter,'manifest':str(manifest),'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'reference_status':dict(collections.Counter(p['status'] for p in plan)),'max_pixels':2007040,'reference_policy':'k=3 minutes, at most one minute earlier','cohort':'all targets with eligible k=3 reference'}
(out/'run.json').write_text(json.dumps(run,indent=2)+'\n'); (out/'reference_plan.jsonl').write_text(''.join(json.dumps({'image_id':r['image_id'],**p})+'\n' for r,p in zip(rows,plan)))
sample=json.loads((P/'dataset'/f'week5_train_{a.arm}.json').read_text())[0]['messages'][0]['content']; base=sample.split('\n')[1] if a.arm in 'ABE' else sample.split('\n',2)[2]
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval(); model=PeftModel.from_pretrained(model,a.adapter).eval(); proc=AutoProcessor.from_pretrained(model_path,min_pixels=3136,max_pixels=2007040,use_fast=False,local_files_only=True); scores=[]
with (out/'predictions.jsonl').open('w') as pf, (out/'scores.jsonl').open('w') as sf:
 for row,pair in zip(rows,plan):
  if pair['status'] not in ('exact','substitute'): continue
  with Image.open(pair['now_path']) as im: now=im.convert('RGB')
  if a.arm in 'DE':
   with Image.open(pair['before_path']) as im: before=im.convert('RGB')
  content=([{'type':'text','text':'BEFORE: '},{'type':'image'},{'type':'text','text':'\nNOW: '},{'type':'image'},{'type':'text','text':'\n'+base}] if a.arm=='D' else [{'type':'image'},{'type':'text','text':base}]); images=[before,now] if a.arm=='D' else [now]
  def prepare(c): return proc(text=[proc.apply_chat_template([{'role':'user','content':c}],tokenize=False,add_generation_prompt=True)],images=images,return_tensors='pt',padding=True)
  inputs=prepare(content); grid=inputs['image_grid_thw'].tolist()[-1]; patch=proc.image_processor.patch_size; iw,ih=grid[2]*patch,grid[1]*patch
  if a.arm=='E':
   boxes,hint=change_hint.make_hint(before,now,(iw,ih)); content[-1]['text']=base+'\n'+hint; inputs=prepare(content)
  inputs=inputs.to('cuda:0'); set_seed(42); started=time.time()
  with torch.inference_mode(): tokens=model.generate(**inputs,do_sample=False,repetition_penalty=1.05,max_new_tokens=384)
  raw=proc.batch_decode(tokens[:,inputs.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]; pred={'image_id':row['image_id'],'raw_response':raw,'input_width':iw,'input_height':ih,'seconds':time.time()-started,'reference':pair,**d.parse_response(raw,iw,ih,row)}; score=score_record(row,pred); scores.append(score); pf.write(json.dumps(pred)+'\n'); pf.flush(); sf.write(json.dumps(score)+'\n'); sf.flush(); print(a.arm,len(scores),flush=True)
(out/'summary.json').write_text(json.dumps({'run':run,'overall':summarize(scores,draws=2000,seed=42)},indent=2)+'\n')
