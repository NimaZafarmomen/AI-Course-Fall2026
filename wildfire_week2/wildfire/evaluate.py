"""Paired prompt comparison; strict-schema and recoverable-schema metrics."""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
from .common import (BIN_NAMES, read_jsonl, region_iou, sha256_file, smoke_bin,
                     validate_manifest, write_csv, write_json)


def mean(values):
    values=[x for x in values if x is not None]
    return sum(values)/len(values) if values else None


def score_image(gt, classification_record, box_record):
    cls=classification_record.get('class_prediction')
    strict_cls=classification_record.get('class_prediction_strict',cls)
    valid=box_record['parse_status']=='ok'
    pred=box_record.get('boxes_original_pixels',[]) if valid else []
    # Detecting boxes implies smoke presence; this is separate from direct True/False.
    presence=bool(pred) if valid else None
    positive=gt['smoke'] and gt['bbox_status']=='annotated'
    iou=region_iou(pred,gt['boxes']) if positive else None
    strict_iou=iou if valid and box_record.get('schema_compliant') else 0.0 if positive else None
    return {'image_id':gt['image_id'],'event_id':gt['event_id'],'bin':smoke_bin(gt),
        'smoke':gt['smoke'],'classification_correct':cls is not None and cls==gt['smoke'],
        'classification_strict_correct':strict_cls is not None and strict_cls==gt['smoke'],
        'classification_strict_invalid':strict_cls is None,
        'classification_period_recovered':cls is not None and strict_cls is None,
        'classification_invalid':cls is None,'box_presence_correct':presence is not None and presence==gt['smoke'],
        'negative_false_positive':int(bool(pred)) if not gt['smoke'] and valid else None,
        'iou':iou,'strict_schema_iou':strict_iou,'bbox_parse_invalid':not valid,
        'bbox_schema_noncompliant':not box_record.get('schema_compliant',False),
        'clipped':box_record.get('coordinates_clipped',False)}


def summarize(records,model,prompt,bin_name,provisional):
    return {'model':model,'prompt':prompt,'bin':bin_name,'n':len(records),
        'n_smoke':sum(r['smoke'] for r in records),'n_bbox_scored':sum(r['iou'] is not None for r in records),
        'classification_accuracy':mean([int(r['classification_correct']) for r in records]),
        'classification_strict_accuracy':mean([int(r['classification_strict_correct']) for r in records]),
        'classification_strict_invalid_rate':mean([int(r['classification_strict_invalid']) for r in records]),
        'classification_period_recovered_rate':mean([int(r['classification_period_recovered']) for r in records]),
        'bbox_presence_accuracy':mean([int(r['box_presence_correct']) for r in records]),
        'miou_positive':mean([r['iou'] for r in records]),
        'miou_positive_strict_schema':mean([r['strict_schema_iou'] for r in records]),
        'negative_false_positive_rate_valid_outputs':mean([r['negative_false_positive'] for r in records]),
        'classification_invalid_rate':mean([int(r['classification_invalid']) for r in records]),
        'bbox_parse_invalid_rate':mean([int(r['bbox_parse_invalid']) for r in records]),
        'bbox_schema_noncompliant_rate':mean([int(r['bbox_schema_noncompliant']) for r in records]),
        'coordinate_clipped_rate':mean([int(r['clipped']) for r in records]),'provisional':provisional}


def evaluate(manifest,runs,out,metadata_only=False):
    rows=read_jsonl(manifest); validate_manifest(rows,check_files=not metadata_only)
    if metadata_only:
        print('Metadata-only evaluation: original image files are not checked; '
              'scoring uses the frozen annotations and saved parsed predictions. '
              'Manifest hashes, selected IDs, response completeness and run settings remain checked.')
    summary,per_image,delta=[],[],[]
    configs=[]
    for run in runs:
        run=Path(run); meta=json.loads((run/'run.json').read_text()); cfg=meta['config']
        if cfg['manifest_sha256']!=sha256_file(manifest):
            raise ValueError(f'Manifest mismatch for {run}')
        if cfg['selected_ids']!=[r['image_id'] for r in rows]:
            raise ValueError('Partial --limit run cannot be reported as a complete 500-image run')
        outputs=read_jsonl(run/'predictions.jsonl')
        pred={(r['image_id'],r['task']):r for r in outputs}
        expected={(r['image_id'],t) for r in rows for t in ('classification','smokebench','native')}
        if set(pred)!=expected or len(pred)!=len(outputs):
            raise ValueError(f'{run}: missing, extra, or duplicate predictions; finish/resume inference first')
        if any(r['config_id']!=meta['config_id'] for r in outputs):
            raise ValueError(f'Mixed configuration in {run}')
        configs.append(cfg)
        model=cfg['model_id']; provisional=cfg['provisional']; scored={}
        for prompt in ('smokebench','native'):
            scored[prompt]=[score_image(gt,pred[(gt['image_id'],'classification')],pred[(gt['image_id'],prompt)]) for gt in rows]
            for record in scored[prompt]:
                per_image.append(dict(record,model=model,prompt=prompt))
            for bin_name in ['Overall']+BIN_NAMES+['No smoke','Outside paper range','Unannotated smoke']:
                records=scored[prompt] if bin_name=='Overall' else [r for r in scored[prompt] if r['bin']==bin_name]
                if records:
                    summary.append(summarize(records,model,prompt,bin_name,provisional))
        for bin_name in ['Overall']+BIN_NAMES:
            pairs=[(a,b) for a,b in zip(scored['smokebench'],scored['native']) if a['iou'] is not None and (bin_name=='Overall' or a['bin']==bin_name)]
            delta.append({'model':model,'bin':bin_name,'n':len(pairs),
                          'native_minus_smokebench_miou':mean([b['iou']-a['iou'] for a,b in pairs])})
    # Same data and inference settings are required across model-size comparisons.
    compare_keys=['manifest_sha256','prompts','seed','temperature','top_p','top_k','repetition_penalty',
                  'effective_decoding_signature','classification_parser','min_pixels','max_pixels','dtype','max_new_tokens','coordinate_frame']
    if configs and any(any(c[k]!=configs[0][k] for k in compare_keys) for c in configs[1:]):
        raise ValueError('Runs differ in controlled settings; evaluate separately or rerun with identical settings')
    out=Path(out); write_csv(out/'results_by_size.csv',summary); write_csv(out/'per_image_metrics.csv',per_image)
    write_csv(out/'paired_prompt_differences.csv',delta)
    write_json(out/'metric_definitions.json',{
        'classification_accuracy':'Same separate SmokeBench True/False task for both localization-prompt rows; a single trailing period is accepted, other invalid outputs count as incorrect.',
        'classification_strict_accuracy':'Original exact-boolean parser, with existing whitespace/fence normalization; True. is invalid. Kept for formatting diagnostics.',
        'classification_strict_invalid_rate':'Invalid rate under the original parser. The relaxed classification_invalid_rate is reported separately.',
        'bbox_presence_accuracy':'Smoke/no-smoke derived from nonempty/empty parsed box output; invalid outputs incorrect.',
        'miou_positive':'Mean box-union IoU over annotated smoke-positive images; missing detections and invalid responses score zero. Smoke-free images excluded.',
        'miou_positive_strict_schema':'As above, also zero if JSON is not in the requested schema.',
        'negative_metrics':'Smoke-free performance reported separately; never score empty-vs-empty as perfect IoU.',
        'size_bins':'Fixed SmokeBench original-pixel area thresholds; union area for multiple boxes; outside paper endpoints separate.',
        'scope':'Subset replication with documented choices. SmokeBench does not fully specify all parsing/multi-box/negative-IoU details.',
        'provisional':any(c['provisional'] for c in configs)})
    lines=['# Baseline results','','Generated from completed model outputs. Values are fractions (0–1).',
           'Classification accuracy is shared across the two box-prompt rows; box-presence accuracy is a separate measure.','',
           '| Model | Prompt | Bin | n | Classification accuracy | Box-presence accuracy | mIoU (smoke positives) | Strict-schema mIoU |',
           '|---|---|---|---:|---:|---:|---:|---:|']
    fmt=lambda v:'—' if v is None else f'{v:.4f}'
    for r in summary:
        lines.append(f"| {r['model'].split('/')[-1]} | {r['prompt']} | {r['bin']} | {r['n']} | {fmt(r['classification_accuracy'])} | {fmt(r['bbox_presence_accuracy'])} | {fmt(r['miou_positive'])} | {fmt(r['miou_positive_strict_schema'])} |")
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    print(f'Results saved in {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--manifest',required=True)
    p.add_argument('--runs',nargs='+',required=True); p.add_argument('--out',default='reports/baseline')
    p.add_argument('--metadata-only',action='store_true',
                   help='Score saved predictions without requiring original image paths to exist. '
                        'Preserves manifest hash, selected-ID, response and configuration checks; '
                        'does not validate image pixels or rerun inference.')
    a=p.parse_args(); evaluate(a.manifest,a.runs,a.out,metadata_only=a.metadata_only)


if __name__=='__main__': main()
