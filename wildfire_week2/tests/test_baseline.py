import argparse
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from wildfire.common import (classification, parse_boxes, rescale_boxes, region_iou, union_area,
                             smoke_bin, validate_manifest, write_jsonl, write_json, sha256_file)
from wildfire.data import (split_rows, balanced_take, import_figlib, import_pyro, freeze,
                           figlib_boxes_in_bounds, report)
from wildfire.evaluate import score_image, evaluate, summarize
from wildfire.infer import recover_jsonl, task_generation_config, decoding_signature
from wildfire.download import safe_extract


def row(i, event=None):
    return {'image_id':str(i),'image_path':f'{i}.jpg','dataset':'fixture','sequence_id':f'camera{i}',
            'event_id':event or f'fire{i}','group_verified':True,'width':200,'height':100,
            'smoke':True,'boxes':[[10.,10.,30.,30.]],'bbox_status':'annotated',
            'source':'synthetic_test','annotation_source':'test only','timestamp_utc':i*60,
            'minutes_since_visible_plume':None,'quality_flags':[]}


class MetricsTests(unittest.TestCase):
    def test_boolean_period_recovery_preserves_strict_diagnostic(self):
        for text, expected in [('True.',True),('false.',False),('  TRUE.  ',True),('```json\nFalse.\n```',False)]:
            self.assertIs(classification(text),expected)
            self.assertIsNone(classification(text,strict=True))
        for text in ['True..','True. False.','True because smoke','False!','not true','"True"']:
            self.assertIsNone(classification(text))
        result=score_image(row(1),{'class_prediction':True,'class_prediction_strict':None},
                           {'parse_status':'ok','schema_compliant':True,'boxes_original_pixels':[[10,10,30,30]]})
        report=summarize([result],'fixture','native','Overall',False)
        self.assertEqual(report['classification_accuracy'],1)
        self.assertEqual(report['classification_invalid_rate'],0)
        self.assertEqual(report['classification_strict_accuracy'],0)
        self.assertEqual(report['classification_strict_invalid_rate'],1)
        self.assertEqual(report['classification_period_recovered_rate'],1)

    def test_coordinate_mapping(self):
        boxes,clipped=rescale_boxes([[20,20,60,60]],400,200,200,100)
        self.assertEqual(boxes,[[10,10,30,30]])
        self.assertFalse(clipped);self.assertEqual(region_iou(boxes,[[10,10,30,30]]),1)

    def test_iou_handles_extra_and_overlapping_boxes(self):
        self.assertAlmostEqual(region_iou([[0,0,10,10],[20,0,30,10]],[[0,0,10,10]]),0.5)
        self.assertEqual(union_area([[0,0,10,10],[5,0,15,10]]),150)
        self.assertIsNone(region_iou([],[]));self.assertEqual(region_iou([],[[0,0,1,1]]),0)

    def test_parsing_does_not_fabricate_detections(self):
        self.assertIsNone(classification('There is no smoke'))
        self.assertIs(classification('False'),False)
        b,status,ok=parse_boxes('[{"bbox_2d":[1,2,3,4]}]','smokebench')
        self.assertEqual(status,'ok');self.assertFalse(ok);self.assertEqual(b,[[1,2,3,4]])
        for text in ['not smoke','[[1,2,NaN,4]]','[[5,5,1,1]]','{"x": []}']:
            self.assertNotEqual(parse_boxes(text,'native')[1],'ok')
        self.assertEqual(parse_boxes('[]','native'),([], 'ok',True))

    def test_failure_denominators(self):
        gt=row(1)
        r=score_image(gt,{'class_prediction':None},{'parse_status':'invalid_json','schema_compliant':False})
        self.assertEqual(r['iou'],0);self.assertFalse(r['classification_correct'])
        gt['smoke']=False;gt['boxes']=[];gt['bbox_status']='negative'
        r=score_image(gt,{'class_prediction':False},{'parse_status':'ok','schema_compliant':True,'boxes_original_pixels':[]})
        self.assertIsNone(r['iou']);self.assertTrue(r['classification_correct'])

    def test_bin_boundaries(self):
        gt=row(1);gt['boxes']=[[0,0,66,66]]
        self.assertEqual(smoke_bin(gt),'Very Small')
        gt['boxes']=[[0,0,67,66]];self.assertEqual(smoke_bin(gt),'Small')
        gt['boxes']=[[0,0,1,1]];self.assertEqual(smoke_bin(gt),'Outside paper range')


class DataTests(unittest.TestCase):
    def test_figlib_one_pixel_overflow_has_audit_and_raw_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); seq=root/'20180605_FIRE_rm-w-mobo-c'; seq.mkdir()
            stem='1528232946_+01740'
            Image.new('RGB',(2048,1536)).save(seq/(stem+'.jpg'))
            key=seq.name+'/'+stem; raw=[[1326.0,583.0,2049.0,928.0]]
            metadata=root/'metadata.json'
            write_json(metadata,{'bbox_labels':{key:raw},'fire_to_images':{seq.name:[key]}})
            original_bytes=metadata.read_bytes(); out=root/'manifest.jsonl'
            args=argparse.Namespace(root=str(root),metadata=str(metadata),annotations=None,
                                    voc_one_based=False,out=str(out),annotation_source='fixture')
            import_figlib(args)
            record=json.loads(out.read_text()); validate_manifest([record])
            self.assertEqual(record['boxes'],[[1326.,583.,2048.,928.]])
            self.assertEqual(record['boxes_raw'],raw)
            self.assertTrue(record['smoke']); self.assertEqual(record['bbox_status'],'annotated')
            self.assertEqual(record['bbox_boundary_corrections'][0]['max_overflow_px'],1.)
            self.assertEqual(metadata.read_bytes(),original_bytes)
            audit=json.loads(out.with_suffix('.bbox_audit.json').read_text())
            self.assertEqual((audit['corrected_images'],audit['corrected_boxes'],audit['rejected_images']),(1,1,0))
            report(argparse.Namespace(manifest=str(out),out=str(root/'report')))
            summary=json.loads((root/'report/data_report.json').read_text())
            self.assertEqual(summary['bbox_boundary_corrected_images'],1)

    def test_figlib_boundary_policy_rejects_invalid_boxes(self):
        for box in [[0,0,2050,900],[20,10,5,15],[5,5,5,6],
                    [float('nan'),0,10,10],[0,0,float('inf'),10],
                    [2048,10,2049,20],[0,0,1]]:
            with self.subTest(box=box):
                with self.assertRaises(ValueError):
                    figlib_boxes_in_bounds([box],2048,1536,'fixture')
        raw=[[-1,-1,2049,1537],[0,0,2048,1536],[10,10,20,20]]
        corrected,changes=figlib_boxes_in_bounds(raw,2048,1536,'fixture')
        self.assertEqual(corrected,[[0,0,2048,1536],[0,0,2048,1536],[10,10,20,20]])
        self.assertEqual(len(changes),1); self.assertEqual(raw[0],[-1,-1,2049,1537])

    def test_figlib_large_overflow_blocks_manifest_and_keeps_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); seq=root/'20260101_FIRE_camera'; seq.mkdir()
            key=seq.name+'/1767225600_+00000'
            Image.new('RGB',(200,100)).save(seq/'1767225600_+00000.jpg')
            meta=root/'metadata.json'
            write_json(meta,{'bbox_labels':{key:[[10,10,202,80]]},'fire_to_images':{seq.name:[key]}})
            out=root/'manifest.jsonl'
            args=argparse.Namespace(root=str(root),metadata=str(meta),annotations=None,
                                    voc_one_based=False,out=str(out),annotation_source='fixture')
            with self.assertRaisesRegex(ValueError,'annotation errors require review'):
                import_figlib(args)
            self.assertFalse(out.exists()); self.assertFalse(out.with_suffix('.event_map.csv').exists())
            audit=json.loads(out.with_suffix('.bbox_audit.json').read_text())
            self.assertEqual(audit['rejected_images'],1)
            self.assertIn('image=200x100',audit['errors'][0]['reason'])

    def test_event_disjoint_split_across_cameras(self):
        rows=[row(i,f'fire{i//3}') for i in range(60)]
        split=split_rows(rows);events={s:{r['event_id'] for r in split if r['split']==s} for s in ['train','val','test']}
        self.assertFalse(events['train']&events['test']);self.assertFalse(events['val']&events['test'])
        self.assertEqual(split,split_rows(rows))

    def test_no_silent_negative_from_missing_annotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); seq=root/'20260101_FIRE_camera'
            seq.mkdir();Image.new('RGB',(200,100)).save(seq/'1767225600_+00000.jpg')
            out=root/'manifest.jsonl'
            args=argparse.Namespace(root=str(root),metadata=None,annotations=None,voc_one_based=False,out=str(out),annotation_source='fixture')
            import_figlib(args)
            r=json.loads(out.read_text());self.assertTrue(r['smoke']);self.assertEqual(r['bbox_status'],'unannotated')

    def test_pyro_excludes_figlib_and_parses_yolo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,source in [('20260101_FIRE_camera','hpwren'),('20260201_france','pyronear')]:
                seq=root/'test'/name;(seq/'labels').mkdir(parents=True)
                Image.new('RGB',(200,100)).save(seq/'2026_02_01T12_00_00.jpg')
                (seq/'metadata.json').write_text(json.dumps({'video':name,'source':source,'event_id':name}))
                (seq/'labels'/'2026_02_01T12_00_00.txt').write_text('0 0.5 0.5 0.5 0.5\n')
            out=root/'out.jsonl'
            import_pyro(argparse.Namespace(root=str(root),subset='cross',missing_label_is_negative=False,smoke_class_id=0,out=str(out)))
            records=[json.loads(x) for x in out.read_text().splitlines()]
            self.assertEqual(len(records),1);self.assertEqual(records[0]['boxes'],[[50,25,150,75]])

    def test_archive_rejects_traversal(self):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.zip'
            with zipfile.ZipFile(p,'w') as z:z.writestr('../escape.txt','bad')
            with self.assertRaises(ValueError):safe_extract(p,Path(tmp)/'out')

    def test_resume_repairs_only_partial_final_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'predictions.jsonl';p.write_text('{"image_id":"one"}\n{"broken":')
            self.assertEqual(recover_jsonl(p),[{'image_id':'one'}])
            self.assertEqual(p.read_text(),'{"image_id":"one"}\n')
            p.write_text('not json\n{"valid":1}\n')
            with self.assertRaises(ValueError):recover_jsonl(p)

    def test_frozen_subset_and_evaluation_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); rows=[]
            for i in range(120):
                r=row(i,f'event{i//6}');p=root/f'{i}.png'
                Image.new('RGB',(200,100),(i,100,100)).save(p);r['image_path']=str(p)
                if i%2:r.update(smoke=False,boxes=[],bbox_status='negative')
                rows.append(r)
            manifest=root/'all.jsonl';write_jsonl(manifest,rows)
            subset=root/'sample.jsonl'
            freeze(argparse.Namespace(manifest=str(manifest),event_map=None,provisional=False,seed=42,
                       test_fraction=0.3,val_fraction=0.1,n=20,positives=10,stratify_size=False,out=str(subset)))
            gt=[json.loads(x) for x in subset.read_text().splitlines()]
            run=root/'run';run.mkdir()
            write_json(run/'run.json',{'config_id':'fixture','config':{
                'manifest_sha256':sha256_file(subset),'selected_ids':[r['image_id'] for r in gt],
                'model_id':'TEST/FIXTURE_ONLY','provisional':False}})
            outputs=[]
            for r in gt:
                outputs.append({'config_id':'fixture','image_id':r['image_id'],'task':'classification','class_prediction':r['smoke'],'parse_status':'ok'})
                for task in ['smokebench','native']:
                    outputs.append({'config_id':'fixture','image_id':r['image_id'],'task':task,
                                    'parse_status':'ok','schema_compliant':True,'boxes_original_pixels':r['boxes']})
            write_jsonl(run/'predictions.jsonl',outputs)
            evaluate(subset,[run],root/'report')
            import csv
            with (root/'report/results_by_size.csv').open() as stream:
                results=list(csv.DictReader(stream))
            overall=[r for r in results if r['bin']=='Overall']
            self.assertEqual(len(overall),2)
            self.assertTrue(all(float(r['miou_positive'])==1 for r in overall))
            self.assertTrue(all(float(r['classification_accuracy'])==1 for r in overall))
            self.assertTrue(all(int(r['n_bbox_scored'])==10 for r in overall))


class GenerationTests(unittest.TestCase):
    def test_explicit_sampling_settings_and_serialization(self):
        from transformers import GenerationConfig
        base=GenerationConfig(do_sample=True,temperature=1e-6,repetition_penalty=1.05,
                              bos_token_id=151643,pad_token_id=151643,eos_token_id=[151645,151643])
        before=base.to_dict()
        effective,overrides=task_generation_config(base,0.5,1.05,384)
        self.assertEqual(base.to_dict(),before)
        self.assertEqual(base.top_k,50)
        for key,value in {'temperature':0.5,'top_k':0,'top_p':1.0,'repetition_penalty':1.05,
                          'max_new_tokens':384,'do_sample':True}.items():
            self.assertEqual(getattr(effective,key),value)
            self.assertEqual(effective.to_dict()[key],value)
            self.assertEqual(overrides[key],value)
        restored=GenerationConfig.from_dict(json.loads(json.dumps(effective.to_dict())))
        self.assertEqual(decoding_signature(restored),decoding_signature(effective))
        other,_=task_generation_config(base,0.5,1.0,384)
        self.assertNotEqual(decoding_signature(other),decoding_signature(effective))

    def test_greedy_mode_keeps_penalty_and_disables_sampling(self):
        from transformers import GenerationConfig
        base=GenerationConfig(do_sample=True,temperature=1e-6,repetition_penalty=1.05)
        effective,overrides=task_generation_config(base,0,1.05,8)
        self.assertFalse(effective.do_sample)
        self.assertEqual(effective.temperature,1.0)
        self.assertEqual(effective.top_k,50)
        self.assertEqual(effective.repetition_penalty,1.05)
        self.assertEqual(effective.max_new_tokens,8)


if __name__=='__main__':unittest.main()
