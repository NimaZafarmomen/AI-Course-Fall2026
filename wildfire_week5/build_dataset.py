#!/usr/bin/env python3
"""Build train-only aligned arms from human boxes, individually reviewed SAM2 boxes and change-hard negatives."""
import collections, hashlib, json, random, sys
from pathlib import Path
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
ROOT=Path(__file__).resolve().parent.parent; W=ROOT/'wildfire_week4-1'; OUT=ROOT/'wildfire_week5'/'dataset'; IM=Path('/scratch/csusant/wildfire/data/figlib_full315/images')
sys.path.insert(0,str(W/'arm_e')); import change_hint
MAX=2007040

def read(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]
def path(i): return IM / i.removeprefix('figlib:')
frames=read(ROOT/'wildfire_week3/week3_a100/metadata/all_frames.jsonl'); idx={r['image_id']:r for r in frames}; byseq=collections.defaultdict(list)
for r in frames:
    if r['split']=='train': byseq[r['sequence_id']].append(r)
reviews={r['image_id']:r for r in read(W/'outputs/sam2-reviews.jsonl') if r['review']=='correct'}
sam={}
for p in (W/'outputs/sam2_backward').glob('*/frames.jsonl'):
    for r in read(p):
        if r['image_id'] in reviews and r['split']=='train' and r['accepted'] and r['label_source']=='sam2_backward_propagation' and r['seed_image_id']==reviews[r['image_id']]['seed_image_id']:
            sam[r['image_id']]=r
pairs=read(W/'hardneg/pairs_train.jsonl'); selected=[]; seen=set()
for p in pairs:
    r=idx.get(p['image_id']); ref=idx.get(p['ref_image_id'])
    if not r or not ref or r['split']!='train' or ref['split']!='train' or p['k'] not in (1,3,5,10) or r['quality_flags'] or not path(r['image_id']).is_file() or not path(ref['image_id']).is_file(): continue
    if r['smoke'] and not r['boxes']: continue
    if r['image_id'] in seen: continue
    seen.add(r['image_id']); selected.append((r,ref,'human' if r['smoke'] else ('change_hard_negative' if p['category']=='clean_changed' else 'ordinary_negative'), r['boxes']))
for image_id,s in sorted(sam.items()):
    r=idx.get(image_id)
    if not r or r['split']!='train' or r['quality_flags'] or image_id in seen or not path(image_id).is_file(): continue
    candidates=[x for x in byseq[r['sequence_id']] if x['timestamp_utc'] < r['timestamp_utc'] and (r['timestamp_utc']-x['timestamp_utc']) in (60,180,300,600) and path(x['image_id']).is_file()]
    if candidates:
        ref=min(candidates,key=lambda x:(abs(r['timestamp_utc']-x['timestamp_utc']-180),x['image_id']))
        seen.add(image_id); selected.append((r,ref,'reviewed_hindsight',s['boxes']))
random.Random(42).shuffle(selected)
OUT.mkdir(exist_ok=False); outputs={k:[] for k in ('A','B','D','E')}; metadata=[]
base='Look for smoke in the NOW image. Answer in three steps, keeping the description brief. Step 1: Describe visible smoke-like regions or say none are visible. Step 2: Decide whether each is smoke or a confuser. Step 3: End with a JSON array of smoke boxes, each with "bbox_2d": [x1, y1, x2, y2] and "label": "smoke", in absolute pixels of the supplied NOW image. If there is no smoke, end with [].'
for r,ref,source,boxes in selected:
    h,w=smart_resize(r['height'],r['width'],factor=28,min_pixels=3136,max_pixels=MAX)
    scaled=[[round(b[0]*w/r['width']),round(b[1]*h/r['height']),round(b[2]*w/r['width']),round(b[3]*h/r['height'])] for b in boxes]
    target=('Step 1: A smoke-like region is visible. Step 2: It is smoke. Step 3: ' if scaled else 'Step 1: No smoke-like region is visible. Step 2: There is no smoke. Step 3: ')+json.dumps([{'bbox_2d':b,'label':'smoke'} for b in scaled])
    now=str(path(r['image_id'])); before=str(path(ref['image_id']))
    with Image.open(before) as bi, Image.open(now) as ni: _,hint=change_hint.make_hint(bi.convert('RGB'),ni.convert('RGB'),(w,h))
    def row(prompt,images): return {'messages':[{'role':'user','content':prompt},{'role':'assistant','content':target}],'images':images}
    outputs['B'].append(row('<image>\n'+base,[now])); outputs['D'].append(row('BEFORE: <image>\nNOW: <image>\n'+base,[before,now])); outputs['E'].append(row('<image>\n'+base+'\n'+hint,[now]))
    if source in ('human','ordinary_negative'): outputs['A'].append(outputs['B'][-1])
    metadata.append({'image_id':r['image_id'],'before_image_id':ref['image_id'],'event_id':r['event_id'],'source':source,'target':target,'model_input_wh':[w,h]})
info={}
for arm,rows in outputs.items():
    name='week5_train_'+arm; data=json.dumps(rows,ensure_ascii=False)+'\n'; (OUT/(name+'.json')).write_text(data); info[name]={'file_name':name+'.json','formatting':'sharegpt','columns':{'messages':'messages','images':'images'},'tags':{'role_tag':'role','content_tag':'content','user_tag':'user','assistant_tag':'assistant'}}
(OUT/'dataset_info.json').write_text(json.dumps(info,indent=2)+'\n'); (OUT/'metadata.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in metadata))
report={'counts':{k:len(v) for k,v in outputs.items()},'sources':dict(collections.Counter(x['source'] for x in metadata)),'max_pixels':MAX,'reviewed_sam_joined':len(sam),'hard_negative_definition':'change-selected negative from prior export; not single-image model-mined','sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.json*')}}
(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
