import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

from week3.data import (parse_offset, choose_reference, make_pairs, is_nonwildfire,
                       resolve_reviewed_groups, locked_assignments, leakage_audit,
                       create_review_template, prepare, load_current, load_pairs, index_release)
from wildfire.common import write_jsonl, write_csv, sha256_file


class TemporalDataTests(unittest.TestCase):
    def test_seconds_are_converted_to_visible_plume_minutes(self):
        self.assertEqual(parse_offset('1537395122_-00360.jpg'), (1537395122, -6.0))
        self.assertEqual(parse_offset('1537395122_+00090.jpg')[1], 1.5)
        with self.assertRaises(ValueError):
            parse_offset('unlabeled.jpg')

    def test_reference_never_uses_later_than_target(self):
        records = [{'minutes_since_visible_plume': x, 'id': x} for x in (-1., 0., 1.5, 3.)]
        ref, status, reason = choose_reference(records, now_minutes=4., k=3.)
        self.assertEqual(ref['id'], 0.)  # 1.5 is closer, but after the target 1.0.
        self.assertEqual(status, 'substitute')
        ref, status, reason = choose_reference(records, now_minutes=3., k=3.)
        self.assertEqual(ref['id'], 0.)
        self.assertEqual(status, 'exact')
        ref, status, reason = choose_reference(records, now_minutes=0., k=3.)
        self.assertIsNone(ref)
        self.assertEqual(status, 'skip')

    def test_reference_window_rejects_more_than_one_minute(self):
        records = [{'minutes_since_visible_plume': -.01}, {'minutes_since_visible_plume': 1.9}]
        ref, status, reason = choose_reference(records, now_minutes=4., k=3.)
        self.assertIsNone(ref)
        self.assertEqual(status, 'skip')

    def test_pairs_keep_camera_sequence_and_log_every_request(self):
        current = [{'image_id':'now', 'event_id':'event', 'sequence_id':'a',
                    'minutes_since_visible_plume':3.,'resolved_image_path':'now.jpg','sha256':'n'}]
        frames = [{'image_id':'othercamera','sequence_id':'b','minutes_since_visible_plume':0.,
                   'resolved_image_path':'other.jpg','sha256':'x'},
                  {'image_id':'rightcamera','sequence_id':'a','minutes_since_visible_plume':-1.,
                   'resolved_image_path':'before.jpg','sha256':'b'}]
        pairs = make_pairs(current, frames, [3,10])
        self.assertEqual(len(pairs),2)
        self.assertEqual(pairs[0]['before_image_id'],'rightcamera')
        self.assertEqual(pairs[0]['actual_lag_minutes'],4.)
        self.assertEqual(pairs[1]['status'],'skip')

    def test_nonwildfire_tokens_do_not_tag_greenhouse(self):
        self.assertTrue(is_nonwildfire('20181112_house_wc-n-mobo-c'))
        self.assertTrue(is_nonwildfire('20200521_VEGMGMT_bm-s-mobo-c'))
        self.assertFalse(is_nonwildfire('20200521_greenhouse_bm-s-mobo-c'))

    def test_new_camera_of_test_event_inherits_test(self):
        entries = [{'sequence_id':'old','event_id':'fire','split':'test','reviewed':'1'},
                   {'sequence_id':'new','event_id':'fire','split':'','reviewed':'1'}]
        resolved, pending = resolve_reviewed_groups(entries, ['old','new'], {'old':('fire','test')}, {'fire':'test'})
        self.assertFalse(pending)
        self.assertEqual(resolved['new']['split'],'test')
        wrong = copy.deepcopy(entries); wrong[1]['split']='train'
        with self.assertRaises(ValueError):
            resolve_reviewed_groups(wrong,['old','new'],{'old':('fire','test')},{'fire':'test'})

    def test_old_group_identity_cannot_be_changed(self):
        entries = [{'sequence_id':'old','event_id':'renamed','split':'test','reviewed':'1'}]
        with self.assertRaises(ValueError):
            resolve_reviewed_groups(entries,['old'],{'old':('fire','test')},{'fire':'test'})

    def test_new_date_suggestions_are_not_automatic_review(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'review.csv'
            create_review_template(path,['20200101_FIRE_camera'],{},{'date:2020-01-01':'test'})
            text = path.read_text()
            self.assertIn('date:2020-01-01',text)
            path.write_text('human edits')
            self.assertFalse(create_review_template(path,['20200101_FIRE_camera'],{},{}))
            self.assertEqual(path.read_text(),'human edits')
        entries=[{'sequence_id':'new','event_id':'fire','reviewed':'0','split':''}]
        resolved,pending=resolve_reviewed_groups(entries,['new'],{},{'fire':'test'})
        self.assertEqual(pending,['new'])
        self.assertFalse(resolved)

    def test_identical_bytes_across_splits_fail_leakage(self):
        rows=[{'image_id':'a','sequence_id':'a','event_id':'a','split':'train','sha256':'same'},
              {'image_id':'b','sequence_id':'b','event_id':'b','split':'test','sha256':'same'}]
        audit=leakage_audit(rows,{})
        self.assertFalse(audit['passed'])
        self.assertIn('same',audit['identical_image_bytes_crossing_splits'])

    def test_partial_sequence_does_not_count_as_full_release(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); full=root/'full'; seq='20200101_FIRE_camera'
            folder=full/'images'/seq; folder.mkdir(parents=True)
            Image.new('RGB',(8,8)).save(folder/'1537395062_-00060.jpg')
            (full/'metadata.json').write_text(json.dumps({'fire_to_images':{
                seq:[seq+'/1537395062_-00060',seq+'/1537395122_+00000']}}))
            cfg={'full_figlib_dir':str(full),'week3_dir':str(root/'week3'),'expected_sequences':1}
            with self.assertRaisesRegex(ValueError,'author-listed frames absent'):
                index_release(cfg)
            inventory=json.loads((root/'week3/metadata/full315_inventory.json').read_text())
            self.assertEqual(inventory['observed_sequences'],1)
            self.assertFalse(inventory['full_release_complete'])
            self.assertEqual(len(inventory['missing_author_frames']),1)

    def test_prepare_review_gate_and_immutable_frozen_relocation(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            full=root/'full'
            old='20200101_FIRE_old-camera'
            new='20200102_FIRE_new-camera'
            names={old:['1537395062_-00060','1537395122_+00000'],
                   new:['1537395062_-00060','1537395122_+00000']}
            for index,(seq,stems) in enumerate(names.items()):
                folder=full/'images'/seq; folder.mkdir(parents=True)
                for offset,stem in enumerate(stems):
                    Image.new('RGB',(16,16),(index*80,offset*80,30)).save(folder/(stem+'.jpg'))
            current_image=full/'images'/old/(names[old][1]+'.jpg')
            row={'image_id':f'figlib:{old}/{current_image.name}',
                 'image_path':str(root/'missing_original_location'/old/current_image.name),
                 'dataset':'figlib','sequence_id':old,'event_id':'date:2020-01-01',
                 'split':'test','group_verified':True,'width':16,'height':16,
                 'smoke':True,'boxes':[[1.,1.,10.,10.]],'bbox_status':'annotated',
                 'minutes_since_visible_plume':0.,'sha256':sha256_file(current_image)}
            manifest=root/'frozen.jsonl'; old_splits=root/'old_splits.jsonl'
            write_jsonl(manifest,[row]); write_jsonl(old_splits,[row])
            old_map=root/'original_map.csv'
            write_csv(old_map,[{'sequence_id':old,'event_id':row['event_id'],'reviewed':'1'}])
            (full/'metadata.json').write_text(json.dumps({
                'fire_to_images':{seq:[seq+'/'+stem for stem in stems] for seq,stems in names.items()},
                'bbox_labels':{old+'/'+names[old][1]:row['boxes']}}))
            cfg={'week3_dir':str(root/'week3'),'full_figlib_dir':str(full),
                 'manifest':str(manifest),'old_splits':str(old_splits),
                 'original_event_map':str(old_map),'expected_sequences':2,
                 'expected_test_images':1,'expected_nonwildfire':0,
                 'expected_manifest_sha256':sha256_file(manifest)}
            frozen_bytes=manifest.read_bytes()
            blocked=prepare(cfg)
            self.assertEqual(blocked['status'],'needs_review')
            self.assertEqual(blocked['unreviewed_sequences'],[new])
            with self.assertRaises(ValueError): load_current(cfg)
            review=Path(blocked['review_csv'])
            with review.open(newline='') as stream: edits=list(csv.DictReader(stream))
            for item in edits:
                if item['sequence_id']==new:
                    item.update(event_id='new_reviewed_physical_fire',split='train',reviewed='1')
            write_csv(review,edits)
            ready=prepare(cfg)
            self.assertTrue(ready['ready'])
            self.assertEqual(ready['split_counts']['test']['sequences'],1)
            self.assertEqual(manifest.read_bytes(),frozen_bytes)
            rows=load_current(cfg)
            self.assertEqual(rows[0]['image_path'],row['image_path'])
            self.assertEqual(rows[0]['resolved_image_path'],str(current_image))
            self.assertEqual([p['status'] for p in load_pairs(cfg)],['exact','skip','skip','skip'])
            # A later failed re-audit must not leave the old ready marker usable.
            current_image.write_bytes(b'corrupt replacement')
            with self.assertRaises(Exception): prepare(cfg)
            with self.assertRaises(ValueError): load_current(cfg)


if __name__ == '__main__':
    unittest.main()
