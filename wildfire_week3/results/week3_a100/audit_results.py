"""CPU-only audit of the exported Week 3 archive. Original outputs are read-only.

Run from the extracted archive: python audit_results.py
Writes audit/ with strict-score checks and a separate post hoc parsing sensitivity.
"""
from pathlib import Path
import csv, hashlib, json, math, re, sys
from collections import Counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from wildfire.common import digest
from week3.vision import parse_response, project_boxes
from week3.metrics import score_record, summarize

def jl(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]

def csvrows(p):
    return list(csv.DictReader(p.open(newline='')))

def writecsv(p, rows):
    with p.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def union_area(boxes):
    xs=sorted({b[i] for b in boxes for i in (0,2)})
    total=0.
    for x0,x1 in zip(xs,xs[1:]):
        ys=sorted((b[1],b[3]) for b in boxes if b[0]<x1 and b[2]>x0)
        high=None;length=0.
        for lo,hi in ys:
            if high is None or lo>high: length+=hi-lo;high=hi
            elif hi>high: length+=hi-high;high=hi
        total+=(x1-x0)*length
    return total

def independent_iou(a,b):
    intersections=[]
    for x in a:
        for y in b:
            z=[max(x[0],y[0]),max(x[1],y[1]),min(x[2],y[2]),min(x[3],y[3])]
            if z[2]>z[0] and z[3]>z[1]:intersections.append(z)
    inter=union_area(intersections);union=union_area(a)+union_area(b)-inter
    return inter/union if union else 0.

def explicit_label_sensitivity(text):
    # A post hoc diagnostic only: remove Markdown emphasis and list prefixes.
    # Require exactly one explicit boolean SMOKE_PRESENT field. Never infer
    # labels from prose or boxes. No predictions or original scores are changed.
    lines=[]
    for line in text.splitlines():
        line=line.replace('**','').replace('`','').strip()
        line=re.sub(r'^(?:[-*+]\s+|#{1,6}\s+)','',line)
        lines.append(line)
    matches=re.findall(r'^SMOKE_PRESENT\s*:\s*(true|false)\s*$', '\n'.join(lines), re.M|re.I)
    markers=re.findall(r'^SMOKE_PRESENT\s*:', '\n'.join(lines),re.M|re.I)
    return matches[0].lower()=='true' if len(matches)==1 and len(markers)==1 else None

def main():
    out=ROOT/'audit';out.mkdir(exist_ok=True)
    sums=(ROOT/'SHA256SUMS.txt').read_text().splitlines()
    for line in sums:
        h,n=line.split(maxsplit=1)
        assert hashlib.sha256((ROOT/n.lstrip('*')).read_bytes()).hexdigest()==h,n
    manifest=ROOT/'evidence/figlib500.jsonl'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='f6195b9519721cfc4aca5b11adb5797bd78ada63bb29ab277eab7ebd21c19ef6'
    official=jl(manifest);gt={r['image_id']:r for r in jl(ROOT/'metadata/current_frames.jsonl')}
    assert len(gt)==500
    for r in official:
        for key in ('image_id','event_id','sequence_id','smoke','boxes','sha256','width','height'):
            assert r[key]==gt[r['image_id']][key],(r['image_id'],key)
    pairs=jl(ROOT/'metadata/pairs.jsonl')
    eligible={k:{r['image_id'] for r in pairs if r['k']==k and r['status']!='skip'} for k in (1,3,5,10)}
    assert len(pairs)==2000 and len({(r['image_id'],r['k']) for r in pairs})==2000
    for pair in pairs:
        if pair['status']=='skip':continue
        delta=pair['requested_reference_minutes']-pair['before_minutes']
        assert -1e-8<=delta<=1+1e-8
        assert pair['actual_lag_minutes']>=pair['k']-1e-8
        assert (abs(delta)<1e-8)==(pair['status']=='exact')
    per={(r['model'],r['condition'],int(r['k']),r['image_id']):r for r in csvrows(ROOT/'reports/temporal_per_image.csv')}
    scored={}; raw={}; checks=[]; sensitivity=[]
    for predfile in sorted((ROOT/'runs').glob('*/*/k*/predictions.jsonl')):
        a=jl(predfile);meta=json.loads((predfile.parent/'run.json').read_text());config=meta['config']
        completion=json.loads((predfile.parent/'completion.json').read_text())
        key=(config['model'],config['condition'],config['k']);model,condition,k=key
        expected=set(gt) if condition in ('single','same_twice') else eligible[k]
        assert len(a)==len(expected)==len({r['image_id'] for r in a})
        assert set(config['selected_ids'])==expected=={r['image_id'] for r in a}
        assert digest(config)==meta['config_id']==completion['config_id']
        assert completion['responses']==len(a)==completion['images']
        assert config['do_sample'] is False and config['temperature']==0 and config['max_new_tokens']==512
        results=[]
        for r in a:
            assert r['config_id']==meta['config_id']
            parsed=parse_response(r['raw_response'])
            for old,new in [('smoke_prediction','class_prediction'),('classification_status','classification_status'),('parse_status','parse_status'),('boxes_input_pixels','boxes'),('reasoning_text','reasoning_text')]:
                assert r[old]==parsed[new],(key,r['image_id'],old)
            boxes,flags=project_boxes(parsed['boxes'],r['geometry'],r['processed_sizes'])
            assert boxes==r['boxes_original_pixels'] and flags==r['coordinate_flags']
            g=gt[r['image_id']];s=score_record(g,r);saved=per[key+(r['image_id'],)]
            for f in ['classification_correct','true_positive','false_alarm','negative_invalid','classification_invalid','bbox_invalid','localization_hit']:
                assert str(s[f])==saved[f] or s[f] is None and saved[f]=='',(key,r['image_id'],f)
            if g['smoke']:
                value=independent_iou(boxes if r['parse_status']=='ok' else [],g['boxes'])
                assert math.isclose(value,s['iou'],abs_tol=1e-10)
                assert math.isclose(value,float(saved['iou']),abs_tol=1e-10)
            results.append(s)
        scored[key]=results;raw[key]=a
        checks.append(dict(model=model,condition=condition,k=k,responses=len(a),
            classification_invalid=sum(r['classification_invalid'] for r in results),
            bbox_invalid=sum(r['bbox_invalid'] for r in results),
            empty_explanation=sum(not r['reasoning_text'].strip() for r in a),
            token_limit=sum(r['at_token_limit'] for r in a),gpu=meta['gpu']))
        if k==3 or condition in ('single','same_twice'):
            a3=[r for r in a if r['image_id'] in eligible[3]]
            labels=[explicit_label_sensitivity(r['raw_response']) for r in a3]
            sensitivity.append(dict(model=model,condition=condition,n=len(a3),
                strict_accuracy=sum(r['smoke_prediction'] is not None and r['smoke_prediction']==gt[r['image_id']]['smoke'] for r in a3)/len(a3),
                diagnostic_accuracy=sum(v is not None and v==gt[r['image_id']]['smoke'] for r,v in zip(a3,labels))/len(a3),
                strict_invalid=sum(r['smoke_prediction'] is None for r in a3),
                diagnostic_invalid=sum(v is None for v in labels),
                diagnostic_recall=sum(v is True and gt[r['image_id']]['smoke'] for r,v in zip(a3,labels))/250,
                diagnostic_false_alarms=sum(v is True and not gt[r['image_id']]['smoke'] for r,v in zip(a3,labels))))
    tables=csvrows(ROOT/'reports/step_a_accuracy_and_localization.csv')+csvrows(ROOT/'reports/step_b_lag_sweep.csv')
    for r in tables:
        k=int(r['k']);key=(r['model'],r['condition'],0 if r['condition'] in ('single','same_twice') else k)
        ids=set.intersection(*eligible.values()) if r['cohort']=='matched_all_k' else eligible[k]
        a=[s for s in scored[key] if s['image_id'] in ids and (r['population']=='all' or not s['nonwildfire'])]
        s=summarize(a)
        for f in ['accuracy','smoke_recall','false_alarm_rate','miou','localization_hit_rate']:
            for suffix in ('','_ci_low','_ci_high'):
                assert math.isclose(s[f+suffix],float(r[f+suffix]),abs_tol=1e-10),(key,f+suffix)
    base=[]
    for model in ('3b','7b'):
        a=jl(ROOT/f'evidence/greedy_runs/{model}/predictions.jsonl')
        labels=[r for r in a if r.get('task')=='classification']
        if not labels:
            print('Baseline field keys',a[0].keys())
        for cohort,ids in [('full500',set(gt)),('matched_k3',eligible[3]),('matched_all_k',set.intersection(*eligible.values()))]:
            b=[r for r in labels if r['image_id'] in ids]
            vals=[r.get('class_prediction',r.get('prediction')) for r in b]
            assert len(b)==len(ids) and all(type(v) is bool for v in vals)
            base.append(dict(model=model,cohort=cohort,n=len(b),accuracy=sum(v==gt[r['image_id']]['smoke'] for r,v in zip(b,vals))/len(b),
                false_alarms=sum(v and not gt[r['image_id']]['smoke'] for r,v in zip(b,vals))))
    writecsv(out/'run_audit.csv',checks)
    writecsv(out/'classification_parsing_sensitivity.csv',sensitivity)
    writecsv(out/'baseline_matched_accuracy.csv',base)
    result=dict(checksums_passed=len(sums),temporal_runs=len(checks),temporal_responses=sum(r['responses'] for r in checks),
        frozen_manifest_unchanged=True,all_raw_parses_and_projections_reproduced=True,
        all_per_image_scores_verified=True,independent_union_iou_verified=True,
        headline_rows_and_CIs_reproduced=len(tables),source_photographs_rechecked=False,
        sensitivity='Post hoc explicit-label Markdown/order normalization; separate from locked primary results')
    (out/'audit_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2));print('Parsing sensitivity:',json.dumps(sensitivity,indent=2));print('Baseline:',base)

if __name__=='__main__':main()
