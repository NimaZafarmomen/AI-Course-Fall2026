"""Protocol and checkpoint checks that require neither CUDA nor model packages."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from wildfire.common import write_json, write_jsonl
from week3.infer import (make_plan, validate_resume, recover_jsonl,
                         _already_complete, base_config, model_revision)


class InferenceProtocolTests(unittest.TestCase):
    def records(self, number=500):
        current=[{'image_id':f'image-{i}', 'sha256':f'sha-{i}'} for i in range(number)]
        pairs=[{'image_id':row['image_id'], 'k':3,
                'status':'exact' if i%2==0 else 'skip',
                'before_path':f'/data/before-{i}.jpg' if i%2==0 else None,
                'before_sha256':f'before-sha-{i}' if i%2==0 else None}
               for i,row in enumerate(current)]
        return current,pairs

    def test_import_does_not_load_model_packages(self):
        root=Path(__file__).resolve().parents[1]
        code=('import sys; import week3.infer; '
              'assert "torch" not in sys.modules; '
              'assert "transformers" not in sys.modules')
        subprocess.run([sys.executable,'-c',code],cwd=root,check=True,capture_output=True,text=True)

    def test_controls_keep_all_500_and_require_k_zero(self):
        current,pairs=self.records()
        for condition in ('single','same_twice'):
            plan=make_plan(current,pairs,condition,0)
            self.assertEqual(len(plan),500)
            self.assertTrue(all(item['pair'] is None for item in plan))
            self.assertEqual([item['row']['image_id'] for item in plan],
                             [row['image_id'] for row in current])
            with self.assertRaises(ValueError): make_plan(current,pairs,condition,3)

    def test_temporal_formats_share_exactly_the_eligible_cohort(self):
        current,pairs=self.records()
        pairs[2]['status']='substitute'
        expected=[row['image_id'] for i,row in enumerate(current) if i%2==0]
        for condition in ('two_image','composite','overlay'):
            plan=make_plan(current,pairs,condition,3)
            self.assertEqual([item['row']['image_id'] for item in plan],expected)
            self.assertEqual(len(plan),250)
            self.assertEqual(plan[1]['pair']['status'],'substitute')

    def test_duplicate_missing_or_extra_pair_requests_are_fatal(self):
        current,pairs=self.records(3)
        invalid=[pairs[:-1], pairs+[copy.deepcopy(pairs[0])],
                 pairs+[dict(pairs[0],image_id='not-in-frozen-sample')]]
        for bad in invalid:
            with self.subTest(pairs=bad),self.assertRaises(ValueError):
                make_plan(current,bad,'two_image',3)
        with self.assertRaises(ValueError):
            make_plan(current+[current[0]],pairs,'single',0)

    def test_eligible_reference_and_status_are_checked(self):
        current,pairs=self.records(2)
        pairs[0]['before_path']=None
        with self.assertRaises(ValueError): make_plan(current,pairs,'two_image',3)
        pairs[0]['before_path']='before.jpg'; pairs[0]['status']='unknown'
        with self.assertRaises(ValueError): make_plan(current,pairs,'two_image',3)
        with self.assertRaises(ValueError): make_plan(current,pairs,'two_image',2)

    def test_resume_rejects_duplicate_foreign_and_mixed_config_rows(self):
        record={'image_id':'a','config_id':'config1'}
        self.assertEqual(validate_resume([record],['a','b'],'config1'),{'a'})
        invalid=[[record,record], [dict(record,image_id='c')],
                 [dict(record,config_id='config2')], [dict(image_id='a')]]
        for bad in invalid:
            with self.subTest(records=bad),self.assertRaises(ValueError):
                validate_resume(bad,['a','b'],'config1')

    def test_only_a_broken_final_jsonl_line_is_recoverable(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'predictions.jsonl'
            first={'image_id':'a','config_id':'run'}
            good=json.dumps(first)+'\n'
            path.write_text(good+'{"image_id":')
            self.assertEqual(recover_jsonl(path),[first])
            self.assertEqual(path.read_text(),good)
            self.assertEqual(path.with_suffix('.interrupted_tail.txt').read_text(),'{"image_id":')
            path.write_text('{broken}\n'+good)
            with self.assertRaises(ValueError): recover_jsonl(path)

    def test_complete_marker_requires_exact_cohort_and_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory); requested={'selected_ids':['a','b'],'condition':'single','k':0}
            self.assertFalse(_already_complete(out,requested))
            write_json(out/'run.json',{'requested_config':requested,'config_id':'run'})
            self.assertFalse(_already_complete(out,requested))
            write_jsonl(out/'predictions.jsonl',[{'image_id':'a','config_id':'run'}])
            write_json(out/'completion.json',{'config_id':'run'})
            with self.assertRaises(ValueError): _already_complete(out,requested)
            write_jsonl(out/'predictions.jsonl',[{'image_id':i,'config_id':'run'} for i in ('a','b')])
            self.assertTrue(_already_complete(out,requested))
            with self.assertRaises(ValueError): _already_complete(out,dict(requested,k=3))
            write_json(out/'completion.json',{'config_id':'wrong'})
            with self.assertRaises(ValueError): _already_complete(out,requested)

    def test_predictions_without_run_provenance_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            write_jsonl(out/'predictions.jsonl',[{'image_id':'a','config_id':'run'}])
            with self.assertRaises(ValueError): _already_complete(out,{'selected_ids':['a']})

    def test_config_tracks_pair_contents_and_original_resolution_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); manifest=root/'manifest.jsonl'; manifest.write_text('{}\n')
            cfg={'manifest':str(manifest),'model_revisions':{'3b':'a'*40},
                 'original_runs':str(root/'original_runs'),'max_pixels':12845056,
                 'week3_dir':str(root/'week3')}
            current,pairs=self.records(2)
            metadata=root/'week3/metadata'; metadata.mkdir(parents=True)
            write_jsonl(metadata/'current_frames.jsonl',current)
            write_jsonl(metadata/'pairs.jsonl',pairs)
            (metadata/'event_map_full315.csv').write_text('sequence_id,event_id,split,reviewed\nseq,event,test,1\n')
            plan=make_plan(current,pairs,'two_image',3)
            config=base_config(cfg,'3b','two_image',3,plan)
            self.assertFalse(config['do_sample'])
            self.assertEqual(config['temperature'],0.)
            self.assertEqual(config['max_new_tokens'],512)
            self.assertEqual(config['selected_ids'],['image-0'])
            self.assertEqual(set(config['data_provenance']),
                             {'current_frames.jsonl','pairs.jsonl','event_map_full315.csv'})
            self.assertEqual(config,base_config(cfg,'3b','two_image',3,plan))
            changed=copy.deepcopy(plan); changed[0]['pair']['before_sha256']='changed'
            self.assertNotEqual(config['pair_plan_sha256'],
                                base_config(cfg,'3b','two_image',3,changed)['pair_plan_sha256'])
            original=root/'original_runs/3b/run.json'
            write_json(original,{'config':{'resolved_revision':'a'*40,'max_pixels':12845056}})
            self.assertEqual(model_revision(cfg,'3b'),'a'*40)
            with self.assertRaises(ValueError): model_revision(dict(cfg,max_pixels=12345),'3b')
            with self.assertRaises(ValueError): model_revision(dict(cfg,model_revisions={'3b':'main'}),'3b')


if __name__ == '__main__':
    unittest.main()
