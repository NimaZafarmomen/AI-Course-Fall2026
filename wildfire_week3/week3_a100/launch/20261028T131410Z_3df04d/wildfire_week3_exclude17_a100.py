#!/usr/bin/env python3
"""Run Week 3 with 17 explicitly excluded, unresolved NEW sequences.

All 500 official test images and the 145 original sequence assignments remain.
The full release is inventoried, but event/byte leakage is audited on the 298
included sequences only. This does not complete the full315 event review.
No baseline or LoRA retraining. See --help and README_RUN.txt.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import fcntl
import gc
import getpass
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import uuid
import zipfile

VERSION = '2026-10-27.exclude17.a100.1'
EXPECTED_BUNDLE = '6eed29a5f7d1ff33'
OFFICIAL_SHA = 'f6195b9519721cfc4aca5b11adb5797bd78ada63bb29ab277eab7ebd21c19ef6'
POINTER = 'week3_temporal_exclude17_a100_latest.txt'
FORMATS = ('two_image', 'composite', 'overlay')
CONTROLS = ('single', 'same_twice')
GRAPH = (
    ('stage_a_3b', 'stage_a', '3b', ()),
    ('stage_a_7b', 'stage_a', '7b', ()),
    ('select', 'select', 'both', ('stage_a_3b', 'stage_a_7b')),
    ('stage_b_3b', 'stage_b', '3b', ('select',)),
    ('stage_b_7b', 'stage_b', '7b', ('select',)),
    ('report', 'report', 'both', ('stage_b_3b', 'stage_b_7b')),
)

EXCLUSION_POLICY = 'exclude17_unresolved_new_sequences_v1'
EXCLUDED_SEQUENCES = (
    '20171016_FIRE_sdsc-e-mobo-c',
    '20190826_FIRE_rm-w-mobo-c',
    '20190826_FIRE_smer-tcs9-mobo-c',
    '20190827_FIRE_so-w-mobo-c',
    '20190829_FIRE_rm-w-mobo-c',
    '20190829_FIRE_smer-tcs8-mobo-c',
    '20190930_FIRE_om-s-mobo-c',
    '20191001_FIRE_om-s-mobo-c',
    '20191005_FIRE_hp-s-mobo-c',
    '20200202_FIRE_hp-w-mobo-c',
    '20200226_FIRE_rm-e-mobo-c',
    '20200304_FIRE_rm-w-mobo-c',
    '20200529_StructFire_wc-e-mobo-c',
    '20200608_FIRE_rm-w-mobo-c',
    '20200806_BorderFire_lp-s-mobo-c',
    '20200806_BorderFire_om-e-mobo-c',
    '20200831_FIRE_wc-n-mobo-c',
)
SCOPE_NOTE = (
    'Seventeen unresolved NEW sequences were excluded at Nima Zafarmomen\'s '
    'request. Their event identities remain unresolved; no approval, background '
    'label, or independent event identity was inferred. The original frozen '
    '500-image manifest and all 145 original sequence assignments are retained. '
    'Full315 download/inventory and the included298 event/byte leakage audit '
    'are separate checks. Full315 event grouping and leakage review remain incomplete.'
)


def rows_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def rows_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def csv_file(path, rows):
    if not rows:
        raise ValueError('Cannot write an empty cohort table')
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exclusion_inputs(cfg):
    """Check the explicit policy before filtering; never infer review decisions."""
    from week3 import data
    if cfg.get('exclusion_policy') != EXCLUSION_POLICY or \
            cfg.get('excluded_sequences') != list(EXCLUDED_SEQUENCES):
        raise ValueError('Saved exclusion policy differs from this launcher.')
    if sha(cfg['manifest']) != OFFICIAL_SHA:
        raise ValueError('Official frozen manifest changed.')
    frozen = data._frozen(cfg)
    if len(frozen) != 500:
        raise ValueError('This run must retain all 500 official test images.')
    excluded = set(EXCLUDED_SEQUENCES)
    overlap = sorted(excluded.intersection(r['sequence_id'] for r in frozen))
    if overlap:
        raise ValueError('Excluded sequences overlap the frozen benchmark: ' + ', '.join(overlap))
    old_rows = rows_jsonl(cfg['old_splits'])
    locked, events = data.locked_assignments(old_rows, rows_csv(cfg['original_event_map']))
    if len(locked) != 145 or excluded.intersection(locked):
        raise ValueError('Exclusions must preserve all 145 original sequences.')
    path = Path(cfg['week3_dir']) / 'metadata/event_map_full315.csv'
    entries = rows_csv(path)
    seqs = [r['sequence_id'] for r in entries]
    if len(seqs) != 315 or len(set(seqs)) != 315 or not excluded <= set(seqs):
        raise ValueError('Source map must contain exactly 315 unique release sequences, including the 17 exclusions.')
    included = [r for r in entries if r['sequence_id'] not in excluded]
    resolved, pending = data.resolve_reviewed_groups(
        included, set(seqs) - excluded, locked, events, int(cfg.get('seed', 42)))
    if pending:
        raise ValueError('Included sequences still need review: ' + ', '.join(pending))
    if len(resolved) != 298:
        raise ValueError('Expected 298 included reviewed sequences.')
    return frozen, entries, locked


def prepare_excluding17(cfg):
    """Filter inputs to the pinned engine, without changing its source files.

    The original inventory validates all 315 sequences first. Only its returned
    processing lookup and expected review set are restricted. The actual 315-row
    CSV is retained byte-for-byte, including all unresolved rows.
    """
    from week3 import data
    from wildfire.common import write_jsonl
    work = Path(cfg['week3_dir']); meta_dir = work / 'metadata'
    status_path = meta_dir / 'preparation_status.json'
    write(status_path, {'ready': False, 'status': 'preparing', 'scope': SCOPE_NOTE})
    frozen, source_entries, locked = exclusion_inputs(cfg)
    excluded = set(EXCLUDED_SEQUENCES)
    source_ids = {r['sequence_id'] for r in source_entries}
    source_path = meta_dir / 'event_map_full315.csv'
    source_hash = sha(source_path)
    policy = {'policy': EXCLUSION_POLICY, 'excluded_sequences': list(EXCLUDED_SEQUENCES),
              'requested_by': 'Nima Zafarmomen', 'scope': SCOPE_NOTE,
              'source_event_map_sha256': source_hash, 'manifest_sha256': OFFICIAL_SHA,
              'source_sequences': 315, 'included_sequences': 298,
              'excluded_sequence_count': 17, 'excluded_frozen_images': 0,
              'excluded_locked_sequences': 0, 'full315_grouping_complete': False}
    write(meta_dir / 'exclusion_policy.json', policy)
    original_index = data.index_release
    original_resolve = data.resolve_reviewed_groups
    original_leakage = data.leakage_audit
    calls = {'index': 0, 'resolve': 0, 'leakage': 0}
    details = {}

    def included_index(inner_cfg):
        author, lookup, inventory = original_index(inner_cfg)
        calls['index'] += 1
        if set(author['fire_to_images']) != source_ids:
            raise ValueError('The review map and pinned full release have different sequence IDs.')
        if not inventory.get('full_release_complete'):
            raise ValueError('Download/inventory of all 315 sequences is incomplete.')
        excluded_frames = [{'sequence_id': key.split('/')[0], 'release_frame_key': key,
                            'path': str(path), 'reason': 'unresolved_event_identity_excluded_by_user'}
                           for key, path in sorted(lookup.items()) if key.split('/')[0] in excluded]
        included_lookup = {key: path for key, path in lookup.items() if key.split('/')[0] not in excluded}
        if {k.split('/')[0] for k in included_lookup} != source_ids - excluded:
            raise ValueError('A retained sequence has no indexed images.')
        write_jsonl(meta_dir / 'excluded_frames.jsonl', excluded_frames)
        per_sequence = [{'sequence_id': seq,
                         'excluded_images': sum(r['sequence_id'] == seq for r in excluded_frames),
                         'reason': 'unresolved_event_identity_excluded_by_user',
                         'original_test_images_removed': 0, 'event_identity_resolved': False}
                        for seq in EXCLUDED_SEQUENCES]
        csv_file(meta_dir / 'excluded_sequences.csv', per_sequence)
        details.update(source_images=len(lookup), included_images=len(included_lookup),
                       excluded_images=len(excluded_frames), sequences=per_sequence)
        filtered_author = dict(author)
        filtered_author['fire_to_images'] = {
            seq: names for seq, names in author['fire_to_images'].items() if seq not in excluded}
        # Inventory remains a complete, unmodified account of the source release.
        return filtered_author, included_lookup, inventory

    def included_groups(entries, expected_sequences, locked_sequences, locked_events, seed=42):
        calls['resolve'] += 1
        if len(entries) != 315 or {r['sequence_id'] for r in entries} != source_ids:
            raise ValueError('Source review entries changed during preparation.')
        if set(expected_sequences) != source_ids - excluded or excluded.intersection(locked_sequences):
            raise ValueError('Unexpected active scope or attempted locked-sequence exclusion.')
        return original_resolve([r for r in entries if r['sequence_id'] not in excluded],
                                expected_sequences, locked_sequences, locked_events, seed)

    def included_leakage(frames, locked_sequences):
        calls['leakage'] += 1
        if {r['sequence_id'] for r in frames} != source_ids - excluded:
            raise ValueError('Leakage audit must include exactly the 298 retained sequences.')
        result = original_leakage(frames, locked_sequences)
        result.update(audited_scope='included_298_sequences_only',
                      excluded_sequence_count=17, full315_grouping_complete=False,
                      full315_leakage_review_complete=False, exclusion_policy=EXCLUSION_POLICY)
        result['scope'] = SCOPE_NOTE + ' ' + result.get('scope', '')
        return result

    data.index_release, data.resolve_reviewed_groups, data.leakage_audit = \
        included_index, included_groups, included_leakage
    try:
        print('EXPLICIT EXCLUSION RUN: 298 included sequences; 17 excluded; all 500 test images retained.', flush=True)
        state = data.prepare(cfg)
        if calls != {'index': 1, 'resolve': 1, 'leakage': 1}:
            raise RuntimeError('Installed preparation interface differs from the supported interface; no inference permitted.')
        if not state.get('ready') or state.get('status') != 'ready':
            raise RuntimeError('Preparation of the included sequences did not finish.')
        if sha(source_path) != source_hash or sha(cfg['manifest']) != OFFICIAL_SHA:
            raise RuntimeError('A protected input changed during preparation.')
        current = rows_jsonl(meta_dir / 'current_frames.jsonl')
        if [r['image_id'] for r in current] != [r['image_id'] for r in frozen]:
            raise RuntimeError('Prepared benchmark IDs/order differ from the original 500-image manifest.')
        fields = ('sequence_id', 'event_id', 'split', 'smoke', 'boxes', 'width', 'height', 'sha256')
        if any(any(a.get(k) != b.get(k) for k in fields) for a, b in zip(frozen, current)):
            raise RuntimeError('Protected benchmark annotations/group assignments changed.')
        resolved = rows_csv(meta_dir / 'event_map_full315_resolved.csv')
        if len(resolved) != 298 or {r['sequence_id'] for r in resolved} != source_ids - excluded:
            raise RuntimeError('Resolved map does not match the included cohort.')
        # The legacy filename is retained for compatibility, with an explicit
        # included298 copy and a separate full315 table that marks exclusions.
        shutil.copyfile(meta_dir / 'event_map_full315_resolved.csv', meta_dir / 'event_map_included298_resolved.csv')
        by_seq = {r['sequence_id']: r for r in resolved}
        cohort_table = []
        for row in source_entries:
            seq = row['sequence_id']; active = seq not in excluded
            final = by_seq.get(seq, {})
            cohort_table.append({'sequence_id': seq, 'processing_status': 'included' if active else 'excluded_unresolved',
                'event_id': final.get('event_id', ''), 'split': final.get('split', ''),
                'source_reviewed': row.get('reviewed', ''), 'locked_existing': row.get('locked_existing', '')})
        csv_file(meta_dir / 'cohort_status_all315.csv', cohort_table)
        audit = dict(policy, **details, kept_test_images=500,
                     before_frame_policy='Use only the same retained camera sequence as NOW; normal temporal skips still apply.',
                     all_frames_sha256=sha(meta_dir / 'all_frames.jsonl'),
                     exclusion_policy_sha256=sha(meta_dir / 'exclusion_policy.json'))
        write(meta_dir / 'exclusion_audit.json', audit)
        state.update(exclusion_policy=EXCLUSION_POLICY, included_sequences=298,
                     excluded_sequences=list(EXCLUDED_SEQUENCES), scope=SCOPE_NOTE,
                     excluded_frame_count=details['excluded_images'],
                     full315_grouping_complete=False, full315_leakage_review_complete=False,
                     exclusion_audit_sha256=sha(meta_dir / 'exclusion_audit.json'))
        write(status_path, state)
        validate_exclusion_outputs(work, cfg, state)
        write_scope_note(work)
        print(f"Excluded {details['excluded_images']} frames from 17 sequences; retained all 500 official test images.", flush=True)
        return state
    except BaseException as exc:
        write(status_path, {'ready': False, 'status': 'failed', 'scope': SCOPE_NOTE, 'message': str(exc)})
        raise
    finally:
        data.index_release, data.resolve_reviewed_groups, data.leakage_audit = \
            original_index, original_resolve, original_leakage


def validate_exclusion_outputs(work, cfg, state):
    """Fail before submission/reporting if exclusions or the benchmark drift."""
    if cfg.get('exclusion_policy') != EXCLUSION_POLICY or cfg.get('excluded_sequences') != list(EXCLUDED_SEQUENCES):
        raise ValueError('Wrong configured exclusion policy.')
    if state.get('exclusion_policy') != EXCLUSION_POLICY or state.get('full315_grouping_complete') is not False:
        raise ValueError('Prepared state is not the explicitly scoped exclusion run.')
    md = work / 'metadata'
    audit = read(md / 'exclusion_audit.json')
    if sha(md / 'exclusion_audit.json') != state.get('exclusion_audit_sha256'):
        raise ValueError('Exclusion audit changed after preparation.')
    if audit.get('excluded_sequences') != list(EXCLUDED_SEQUENCES) or audit.get('excluded_frozen_images') != 0:
        raise ValueError('Invalid exclusion audit scope.')
    for filename, key in (('all_frames.jsonl', 'all_frames_sha256'),
                           ('exclusion_policy.json', 'exclusion_policy_sha256'),
                           ('event_map_full315.csv', 'source_event_map_sha256')):
        if sha(md / filename) != audit[key]:
            raise ValueError('Exclusion input/output changed: ' + filename)
    if sha(cfg['manifest']) != OFFICIAL_SHA:
        raise ValueError('Official manifest changed.')
    frozen, current = rows_jsonl(cfg['manifest']), rows_jsonl(md / 'current_frames.jsonl')
    if len(frozen) != 500 or [r['image_id'] for r in current] != [r['image_id'] for r in frozen]:
        raise ValueError('The exclusion run must keep all 500 official test images, in order.')
    excluded = set(EXCLUDED_SEQUENCES)
    if excluded.intersection(r['sequence_id'] for r in current):
        raise ValueError('An excluded sequence reached the benchmark.')
    all_frames = rows_jsonl(md / 'all_frames.jsonl')
    seqs = {r['sequence_id'] for r in all_frames}
    if len(seqs) != 298 or seqs.intersection(excluded):
        raise ValueError('Prepared frame pool differs from the included 298-sequence cohort.')
    by_path = {str(Path(r['resolved_image_path']).resolve()): r for r in all_frames}
    by_id = {r['image_id']: r for r in current}
    pairs = rows_jsonl(md / 'pairs.jsonl')
    for k in (1, 3, 5, 10):
        one_k = [r for r in pairs if r['k'] == k]
        if len(one_k) != 500 or {r['image_id'] for r in one_k} != set(by_id):
            raise ValueError('Pair index must retain an explicit entry/skip for every frozen image at each k.')
    for pair in pairs:
        if pair.get('sequence_id') in excluded:
            raise ValueError('An excluded sequence reached a temporal pair.')
        before = pair.get('before_path')
        if before:
            row = by_path.get(str(Path(before).resolve()))
            if not row or row['sequence_id'] != by_id[pair['image_id']]['sequence_id']:
                raise ValueError('BEFORE must be a retained frame from the same sequence as NOW.')
    leakage = read(md / 'leakage_report.json')
    if not leakage.get('passed') or leakage.get('audited_scope') != 'included_298_sequences_only':
        raise ValueError('The included298 leakage audit is missing or failed.')
    if leakage.get('full315_leakage_review_complete') is not False:
        raise ValueError('Excluded sequences must not be represented as a completed full315 review.')
    return audit


def write_scope_note(work):
    audit = read(work / 'metadata/exclusion_audit.json')
    note = (SCOPE_NOTE + '\n\n'
            f"Source inventory: 315 sequences / {audit['source_images']} images.\n"
            f"Included processing/audit cohort: 298 sequences / {audit['included_images']} images.\n"
            f"Excluded: 17 sequences / {audit['excluded_images']} images.\n"
            'Removed from the official test sample: 0 of 500 images.\n'
            'Exclusions apply to complete sequences, not 17 individual photographs.\n'
            'Inspect metadata/excluded_sequences.csv and excluded_frames.jsonl.\n'
            'event_map_full315.csv is the unchanged source review CSV, with unresolved rows retained.\n'
            'event_map_full315_resolved.csv is a legacy filename for the included298 map; '
            'event_map_included298_resolved.csv names that scope explicitly.\n'
            'Normal missing-reference skips are reported separately in pairing_counts.json.\n')
    (work / 'reports').mkdir(exist_ok=True)
    (work / 'reports/EXCLUSION_SCOPE.txt').write_text(note, encoding='utf-8')
    return note


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stamp():
    return dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


@contextlib.contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another process holds {path}; wait for it to finish.')
        yield


def safe_member(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or not p.parts or '\\' in name:
        raise ValueError(f'Unsafe bundled filename: {name!r}')
    return p


def load_driver(project):
    path = project / 'Wildfire_Week3_Run_Kit/week3_pipeline.py'
    if not path.is_file():
        raise FileNotFoundError(f'Missing existing run kit: {path}')
    spec = importlib.util.spec_from_file_location('existing_week3_driver', path)
    driver = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = driver
    spec.loader.exec_module(driver)
    if driver.EXPECTED_BUNDLE_PREFIX != EXPECTED_BUNDLE:
        raise RuntimeError('This launcher requires the timing-repaired 6eed29a5f7d1ff33 kit '
                           'already used for your completed jobs. Keep that installed kit; '
                           'do not replace it with the older 0670a15996f16884 source.')
    return driver, path


def initialize(project, new=False):
    """Create one isolated experiment and reuse it on subsequent commands."""
    pointer = project / POINTER
    if pointer.exists() and not new:
        return Path(pointer.read_text().strip()).resolve()
    driver, driver_path = load_driver(project)
    cfg = driver.config(project=str(project))
    bundle, bundle_hash = driver.bundle_from(cfg['launcher_path'])
    if not bundle_hash.startswith(EXPECTED_BUNDLE):
        raise ValueError('Scientific bundle does not match the timing-repaired kit.')
    if sha(cfg['manifest']) != OFFICIAL_SHA:
        raise ValueError('The original frozen 500-image manifest has changed.')
    source_work = Path(cfg['week3_dir']).resolve()
    work = project / f'week3_temporal_exclude17_a100_{stamp()}_{uuid.uuid4().hex[:6]}'
    if work == source_work or work.is_relative_to(source_work):
        raise ValueError('New output overlaps the original results.')
    work.mkdir()
    hashes = {}
    for name, content in bundle.items():
        path = work / 'code' / safe_member(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
        hashes[name] = sha(path)
    for sub in ('metadata', 'reports', 'jobs', 'logs', 'provenance', 'launch'):
        (work / sub).mkdir(exist_ok=True)
    cfg.update(week3_dir=str(work), code_dir=str(work / 'code'), offline=True,
               source_week3_dir=str(source_work), model='both', models=['3b','7b'],
               expected_manifest_sha256=OFFICIAL_SHA,
               greedy_runs=str(source_work / 'runs_baseline_t0'),
               exclusion_policy=EXCLUSION_POLICY, excluded_sequences=list(EXCLUDED_SEQUENCES),
               processing_scope=SCOPE_NOTE)
    # LoRA and greedy outputs are referenced in their completed original folder.
    cfg['llama_evidence_dir'] = str(source_work / 'llamafactory_dummy' /
                                   cfg.get('llama_run_name', 'qwen25vl3b_lora10'))
    write(work / 'config.json', cfg)
    write(work / 'provenance/source.json', {
        'version': VERSION, 'created_utc': stamp(), 'bundle_sha256': bundle_hash,
        'source_driver': str(driver_path), 'source_driver_sha256': sha(driver_path),
        'config_sha256': sha(work / 'config.json'), 'code_sha256': hashes,
        'official_manifest_sha256': OFFICIAL_SHA,
        'notes': 'Scientific code copied unchanged. This launcher filters preparation inputs under the explicit exclusion policy. Original baselines and dummy LoRA are not rerun.',
        'exclusion_policy': EXCLUSION_POLICY, 'scope': SCOPE_NOTE})
    review = source_work / 'metadata/event_map_full315.csv'
    if review.is_file():
        shutil.copyfile(review, work / 'metadata/event_map_full315.csv')
    pointer.write_text(str(work) + '\n')
    print(f'New temporal results: {work}', flush=True)
    return work


def resolve_work(args, create=False):
    project = Path(args.project).expanduser().resolve()
    if not project.is_dir():
        raise FileNotFoundError(project)
    if args.results:
        work = Path(args.results).expanduser().resolve()
    elif create:
        with lock(project / 'week3_temporal_exclude17_a100_init.lock'):
            work = initialize(project, args.new)
    else:
        pointer = project / POINTER
        if not pointer.is_file():
            raise RuntimeError('Run: bash run_wildfire_week3_exclude17_a100.sh prepare')
        work = Path(pointer.read_text().strip()).resolve()
    cfg = read(work / 'config.json')
    if Path(cfg['project_dir']).resolve() != project or Path(cfg['week3_dir']).resolve() != work:
        raise ValueError('Project/results paths do not match the saved configuration.')
    if work.parent != project or not work.name.startswith('week3_temporal_exclude17_a100_'):
        raise ValueError('Expected an isolated week3_temporal_exclude17_a100_* folder directly under AgenticAI.')
    source = read(work / 'provenance/source.json')
    if sha(work / 'config.json') != source['config_sha256']:
        raise ValueError('Saved configuration was edited. Use prepare --new for a separate experiment.')
    for name, checksum in source['code_sha256'].items():
        if sha(work / 'code' / safe_member(name)) != checksum:
            raise ValueError(f'Snapshotted scientific code changed: {name}')
    actual_py = {str(p.relative_to(work / 'code')) for p in (work / 'code').rglob('*.py')}
    expected_py = {n for n in source['code_sha256'] if n.endswith('.py')}
    if actual_py != expected_py:
        raise ValueError('Unexpected Python files in the scientific source snapshot.')
    if sha(cfg['manifest']) != OFFICIAL_SHA:
        raise ValueError('Official manifest changed; restore its original bytes.')
    sys.path.insert(0, str(work / 'code'))
    os.environ.update(HF_HOME=cfg['hf_home'], PYTHONNOUSERSITE='1',
                      TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    if args.action == 'download':
        for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE'):
            os.environ.pop(key, None)
    else:
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    return project, work, cfg


def has_inference(work):
    return any((work / 'runs').rglob('run.json')) if (work / 'runs').exists() else False


def prepare(work, cfg, review_map=None):
    from week3 import data
    with lock(work / 'jobs/prepare.lock'):
        if (work / 'provenance/data_frozen.json').exists() or has_inference(work):
            check_data(work, cfg)
            if review_map:
                raise RuntimeError('Data already frozen for inference; create a new results folder before changing the review map.')
            print('Prepared data are already frozen and verified; no preparation files changed.')
            return
        if review_map:
            source = Path(review_map).expanduser().resolve()
            target = work / 'metadata/event_map_full315.csv'
            if source != target.resolve():
                shutil.copyfile(source, target)
        state = prepare_excluding17(cfg)
        if not state.get('ready') or state.get('status') != 'ready':
            path = work / 'metadata/event_map_full315.csv'
            pending = state.get('unreviewed_sequences', [])
            note = ('EVENT REVIEW IS STILL REQUIRED\n'
                    f'Review file: {path}\nPending sequences: {len(pending)}\n'
                    'Retain all locked assignments. Set reviewed=1 only after checking actual event identity.\n'
                    'A new view of an existing test fire must inherit that test event.\n'
                    'No GPU jobs have been submitted. After the review, rerun prepare, then submit.\n\n'
                    + json.dumps(pending, indent=2) + '\n')
            (work / 'NEEDS_EVENT_REVIEW.txt').write_text(note)
            print(note, flush=True)
            raise RuntimeError('Preparation stopped at the existing scientific event-review gate.')
        check_data(work, cfg)
        (work / 'NEEDS_EVENT_REVIEW.txt').unlink(missing_ok=True)
        print(json.dumps({k: state.get(k) for k in ('status','official_test_images','split_counts','counts_by_k')}, indent=2))
        print('Preparation complete. Next: bash run_wildfire_week3_exclude17_a100.sh submit', flush=True)


def check_data(work, cfg):
    from week3 import data, infer
    infer.assert_experiment_policy(cfg)
    state = data._assert_ready(cfg)
    validate_exclusion_outputs(work, cfg, state)
    if not read(work / 'metadata/full315_inventory.json').get('full_release_complete'):
        raise RuntimeError('The full 315-sequence release is incomplete. Run the download action, then prepare.')
    leakage = read(work / 'metadata/leakage_report.json')
    if not leakage.get('passed'):
        raise RuntimeError('Leakage checks on the included 298 sequences have not passed.')
    rows, pairs = data.load_current(cfg), data.load_pairs(cfg)
    for k in (1,3,5,10):
        plan = infer.make_plan(rows, pairs, 'two_image', k)
        if not plan or not any(x['row']['smoke'] for x in plan) or not any(not x['row']['smoke'] for x in plan):
            raise RuntimeError(f'k={k} needs eligible positives and negatives; inspect metadata/pairing_counts.json.')
    frozen = work / 'provenance/data_frozen.json'
    if frozen.is_file():
        for name, checksum in read(frozen)['sha256'].items():
            if sha(work / name) != checksum:
                raise RuntimeError(f'Prepared input changed after submission: {name}')
    return state


def check_completed_part1(work, cfg):
    """Read-only verification of previous runs; never executes baseline or LoRA."""
    from week3 import metrics, llama_smoke
    from wildfire.common import digest
    evidence = {}
    for model in ('3b','7b'):
        for label, root in (('replication', cfg['original_runs']), ('greedy', cfg['greedy_runs'])):
            _, meta, predictions = metrics._old_run(cfg, model, root)
            c = meta['config']
            if meta['config_id'] != digest(c):
                raise ValueError(f'Configuration hash mismatch: {root}/{model}')
            if label == 'greedy' and float(c['temperature']) != 0.0:
                raise ValueError(f'The saved {model} run is not the greedy baseline.')
            evidence[f'{label}_{model}'] = {'directory': str(Path(root)/model),
                'config_id': meta['config_id'], 'responses':len(predictions)}
    task = Path(cfg['llama_evidence_dir'])
    state = read(task / 'status.json')
    if state.get('status') != 'complete' or state.get('exit_code') != 0:
        raise RuntimeError('Original LoRA completion evidence is missing or invalid.')
    evidence['lora'] = llama_smoke.validate(task / 'adapter')
    write(work / 'provenance/completed_part1.json', evidence)
    return evidence


def cache_check(cfg):
    from huggingface_hub import snapshot_download
    from importlib.metadata import version
    expected = {'torch':'2.6.0', 'transformers':'4.51.3', 'accelerate':'1.6.0',
                'numpy':'1.26.4', 'pillow':'11.2.1'}
    for package, wanted in expected.items():
        actual = version(package).split('+')[0]
        if actual != wanted:
            raise RuntimeError(f'{package}={actual}, expected {wanted}; use the existing .venv-week3 environment.')
    for model, revision in cfg['model_revisions'].items():
        path = Path(snapshot_download('Qwen/Qwen2.5-VL-'+model.upper()+'-Instruct',
                    revision=revision, local_files_only=True))
        for name in ('config.json','tokenizer_config.json','preprocessor_config.json'):
            if not (path/name).is_file():
                raise FileNotFoundError(path/name)
        indexes = sorted(path.glob('*.safetensors.index.json'))
        weights = set(read(indexes[0])['weight_map'].values()) if indexes else {p.name for p in path.glob('*.safetensors')}
        if not weights or any(not (path/n).is_file() or not (path/n).stat().st_size for n in weights):
            raise RuntimeError(f'Incomplete cached {model} weights; use the existing run kit prefetch action.')
    print('Both pinned models and the existing inference environment passed preflight.', flush=True)


def freeze_data(work):
    path = work / 'provenance/data_frozen.json'
    if path.exists():
        return
    files = sorted(p for p in (work/'metadata').iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.csv'))
    write(path, {'created_utc':stamp(), 'sha256':{str(p.relative_to(work)):sha(p) for p in files}})


def active_jobs(work):
    ids = {str(j['job_id']) for p in (work/'jobs').glob('submission_*.json')
           for j in read(p).get('jobs', []) if j.get('job_id')}
    if not ids:
        return []
    result = subprocess.run(['squeue','--noheader','--user',getpass.getuser(),'--format=%A'],
                            capture_output=True, text=True, check=True)
    return sorted(ids.intersection(result.stdout.split()))


def safe_option(value, name):
    if not re.fullmatch(r'[A-Za-z0-9_.:+,-]+',str(value)):
        raise ValueError(f'Invalid {name}: {value!r}')
    return str(value)


def slurm_command(args, work, project, worker, script, key, action, model, deps):
    gpu = model != 'both'
    argv = ['sbatch','--parsable','--nodes=1','--ntasks=1','--kill-on-invalid-dep=yes',
            '--job-name=wf3_'+key, '--partition='+safe_option(args.partition,'partition'),
            '--cpus-per-task='+str(args.cpus), '--mem='+safe_option(args.memory if gpu else '16G','memory'),
            '--time='+safe_option(args.time if gpu else '02:00:00','time'),
            '--chdir='+str(project), '--output='+str(work/'logs/%x-%j.out'),
            '--error='+str(work/'logs/%x-%j.err')]
    if gpu:
        gpu_type = args.gpu_3b if model == '3b' else args.gpu_7b
        if gpu_type not in ('a100','h100','h200','l40','l40s','a40'):
            raise ValueError('Use an explicit supported BF16 NVIDIA GPU type, for example h100 or h200.')
        argv += ['--gpus='+gpu_type+':1']
    for name in ('account','qos'):
        if getattr(args,name): argv.append('--'+name+'='+safe_option(getattr(args,name),name))
    if deps: argv.append('--dependency=afterok:'+':'.join(deps))
    argv += [str(worker),'--worker',str(script),str(project),str(work),action,model]
    return argv


def submit(args, project, work, cfg):
    with lock(work/'jobs/submit.lock'):
        for previous in (work/'jobs').glob('submission_*.json'):
            if read(previous).get('unknown_submission_outcome'):
                raise RuntimeError(f'Uncertain earlier submission: {previous}. Inspect squeue and this ledger before retrying.')
        active = active_jobs(work) if shutil.which('squeue') else []
        if active:
            raise RuntimeError('Temporal jobs remain active: '+', '.join(active)+'. Use status; do not submit duplicates.')
        check_data(work,cfg)
        check_completed_part1(work,cfg)
        cache_check(cfg)
        if not args.dry_run and not shutil.which('sbatch'):
            raise RuntimeError('sbatch is unavailable. Submit from a Palmetto shell.')
        if not args.dry_run and not shutil.which('squeue'):
            raise RuntimeError('squeue is required for duplicate-job protection.')
        if args.cpus < 1: raise ValueError('cpus must be positive')
        attempt = stamp()+'_'+uuid.uuid4().hex[:6]
        launch = work/'launch'/attempt
        launch.mkdir()
        script = launch/'wildfire_week3_exclude17_a100.py'
        worker = launch/'run_wildfire_week3_exclude17_a100.sh'
        shutil.copyfile(Path(__file__).resolve(),script)
        source_sh = Path(args.shell_script or Path(__file__).with_name('run_wildfire_week3_exclude17_a100.sh')).resolve()
        shutil.copyfile(source_sh,worker)
        ledger_path = work/'jobs'/('plan_' if args.dry_run else 'submission_')
        ledger_path = ledger_path.with_name(ledger_path.name+attempt+'.json')
        ledger = {'created_utc':stamp(),'jobs':[], 'dry_run':args.dry_run,
                  'source_python_sha256':sha(script),'source_shell_sha256':sha(worker)}
        write(ledger_path,ledger)
        ids = {}
        # No changes to the reviewed input metadata are allowed once jobs queue.
        if not args.dry_run: freeze_data(work)
        for key,action,model,parents in GRAPH:
            command = slurm_command(args,work,project,worker,script,key,action,model,[ids[p] for p in parents])
            if args.dry_run:
                import shlex
                print(shlex.join(command),flush=True)
                ids[key] = str(900000+len(ids))
                ledger['jobs'].append({'key':key,'action':action,'model':model,'command':command,'job_id':None})
                write(ledger_path,ledger)
                continue
            ledger.update(unknown_submission_outcome=True,current_attempt={'key':key,'command':command})
            write(ledger_path,ledger)
            result = subprocess.run(command,capture_output=True,text=True)
            if result.stderr: print(result.stderr,end='',file=sys.stderr,flush=True)
            if result.returncode:
                ledger.update(unknown_submission_outcome=False, submission_error={
                    'key':key,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
                write(ledger_path,ledger)
                raise RuntimeError(f'Submission failed for {key}; earlier jobs remain active. Ledger: {ledger_path}')
            match = re.fullmatch(r'(\d+)(?:;[A-Za-z0-9_.-]+)?',result.stdout.strip())
            if not match:
                ledger['unparsed_response'] = result.stdout
                write(ledger_path,ledger)
                raise RuntimeError('Cannot confirm the submitted job ID; inspect squeue before any retry.')
            ids[key] = match[1]
            ledger['jobs'].append({'key':key,'action':action,'model':model,'job_id':ids[key],'command':command})
            ledger.update(unknown_submission_outcome=False,current_attempt=None)
            write(ledger_path,ledger)
            print(f'Submitted {key}: {ids[key]}',flush=True)
        print(f'Job ledger: {ledger_path}\nResults: {work}',flush=True)


def run_gpu(work,cfg,action,model):
    from week3 import data, infer
    from wildfire.infer import run_lock
    import torch
    if model not in ('3b','7b'): raise ValueError('GPU workers need model 3b or 7b.')
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A CUDA GPU with native BF16 support is required; no CPU fallback.')
    current,pairs = data.load_current(cfg),data.load_pairs(cfg)
    if action == 'stage_a':
        conditions = [(c,0) for c in CONTROLS]+[(c,3) for c in FORMATS]
    elif action == 'stage_b':
        # Selection is read only here. Two GPU workers must not concurrently
        # regenerate shared report/selection files (the legacy run_stage does).
        selection = read(work/'selection.json')
        provenance = {n:sha(work/'metadata'/n) for n in ('current_frames.jsonl','pairs.jsonl','event_map_full315.csv')}
        if selection['manifest_sha256'] != OFFICIAL_SHA or selection['data_provenance'] != provenance:
            raise ValueError('Frozen selection no longer matches prepared data.')
        selected = selection['best_formats'][model]
        if selected not in FORMATS: raise ValueError('Invalid selected temporal format.')
        conditions = [(selected,k) for k in (1,3,5,10)]
    else: raise ValueError(action)
    info = {'job_id':os.environ.get('SLURM_JOB_ID'),'model':model,'action':action,
            'gpu':torch.cuda.get_device_name(0),'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
            'started_utc':stamp()}
    write(work/'provenance'/f'gpu_{action}_{model}_{os.environ.get("SLURM_JOB_ID","local")}.json',info)
    backend = None
    with lock(work/'jobs'/f'inference_{model}.lock'):
        try:
            for condition,k in conditions:
                plan = infer.make_plan(current,pairs,condition,k)
                out = work/'runs'/model/condition/f'k{k}'
                out.mkdir(parents=True,exist_ok=True)
                requested = infer.base_config(cfg,model,condition,k,plan)
                with run_lock(out):
                    if infer._already_complete(out,requested):
                        print(f'Reusing complete {model}/{condition}/k{k}',flush=True)
                        continue
                    if backend is None: backend = infer._backend(cfg,model)
                    infer._run_condition(cfg,model,condition,k,plan,out,requested,backend)
                    if not infer._already_complete(out,requested):
                        raise RuntimeError(f'Completion check failed: {out}')
        finally:
            if backend is not None: del backend
            gc.collect()
            torch.cuda.empty_cache()


def write_headline_tables(work):
    """Produce the concise accuracy table requested by Nima as well as full metrics."""
    with (work/'reports/temporal_comparison.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    keys = ['stage','cohort','model','condition','k','population','n','n_smoke','n_negatives',
            'accuracy','accuracy_ci_low','accuracy_ci_high','smoke_recall','smoke_recall_ci_low','smoke_recall_ci_high',
            'false_alarm_count','false_alarm_rate','false_alarm_rate_ci_low','false_alarm_rate_ci_high',
            'miou','miou_ci_low','miou_ci_high','localization_hit_rate','localization_hit_rate_ci_low','localization_hit_rate_ci_high',
            'exclusion_policy','included_release_sequences','excluded_release_sequences','official_test_images_removed']
    for stage,name in [('A','step_a_accuracy_and_localization.csv'),('B','step_b_lag_sweep.csv')]:
        selected = [r for r in rows if r['stage']==stage and r['breakdown']=='overall']
        if not selected: raise RuntimeError('Missing overall result rows for Step '+stage)
        for row in selected:
            row.update(exclusion_policy=EXCLUSION_POLICY, included_release_sequences=298,
                       excluded_release_sequences=17, official_test_images_removed=0)
        with (work/'reports'/name).open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
            writer.writeheader(); writer.writerows(selected)


def report(work,cfg):
    from week3 import metrics
    with lock(work/'jobs/report.lock'):
        result = metrics.evaluate(cfg)
        if not result['step_a_complete'] or not result['step_b_complete']:
            raise RuntimeError('Temporal inference is incomplete. Inspect reports/run_status.csv and resume the failed stages.')
        for label,root in [('baseline_original',cfg['original_runs']),('baseline_t0',cfg['greedy_runs'])]:
            metrics.baseline_report(cfg,root,label=label)
        metrics.coordinate_gap(cfg)
        qualitative = metrics.qualitative_examples(cfg)
        metrics.conclusion(cfg)
        write_scope_note(work)
        conclusion_path = work / 'reports/conclusion.txt'
        conclusion_path.write_text(conclusion_path.read_text() + '\nScope: ' + SCOPE_NOTE + '\n', encoding='utf-8')
        write_headline_tables(work)
        status = {'status':'complete' if qualitative['status']=='complete' else 'needs_qualitative_review',
                  'step_a_complete':True,'step_b_complete':True,'qualitative':qualitative,
                  'human_review_required':True, 'exclusion_policy':EXCLUSION_POLICY,
                  'included_release_sequences':298, 'excluded_release_sequences':17,
                  'full315_grouping_complete':False, 'full315_leakage_review_complete':False,
                  'note':'Review examples/conclusion before submission. Private GitHub access remains a manual task.'}
        write(work/'reports/remaining_deliverables.json',status)
        archive = export_results(work,cfg)
        print(f'Results archive to upload here: {archive}',flush=True)
        if status['status'] != 'complete':
            raise RuntimeError('Numerical reports exported, but fewer than five successes/five failures are available; inspect qualitative/selection.json.')


def export_results(work,cfg):
    evidence = work/'evidence'; evidence.mkdir(exist_ok=True)
    for key,name in [('manifest','figlib500.jsonl'),('original_event_map','original_reviewed_event_map.csv'),
                     ('old_splits','figlib500.all_splits.jsonl'),('prompts','prompts.json')]:
        shutil.copyfile(cfg[key],evidence/name)
    for label,root in [('week2_runs',cfg['original_runs']),('greedy_runs',cfg['greedy_runs'])]:
        for model in ('3b','7b'):
            dest = evidence/label/model; dest.mkdir(parents=True,exist_ok=True)
            for name in ('predictions.jsonl','run.json','completion.json'):
                shutil.copyfile(Path(root)/model/name,dest/name)
    task = Path(cfg['llama_evidence_dir'])
    for rel in ('status.json','train.json','provenance.json','adapter/trainer_state.json',
                'adapter/train_results.json','adapter/adapter_config.json'):
        if (task/rel).is_file():
            dest=evidence/'lora'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(task/rel,dest)
    (work/'EXPORT_README.txt').write_text(
        'Week 3 temporal outputs and original reference artifacts.\n'
        'EXCLUSION RUN: 298 included sequences; 17 unresolved sequences excluded; zero frozen test images removed.\n'
        'Full315 event review remains incomplete. Read reports/EXCLUSION_SCOPE.txt.\n'
        'Start with reports/step_a_accuracy_and_localization.csv and reports/step_b_lag_sweep.csv.\n'
        'Full stratified metrics/CIs: reports/temporal_comparison.csv.\n'
        'Paired control comparisons: reports/paired_differences.csv.\n'
        'Coverage: metadata/pairing_counts.json and metadata/pairs.jsonl.\n'
        'Ten visual examples and complete responses: reports/qualitative/examples.html.\n'
        'Full raw response text for every request: runs/*/*/k*/predictions.jsonl.\n'
        'The qualitative set uses selected formats at k=3; it is descriptive, not a random performance sample.\n'
        'Model weights, raw dataset photographs and LoRA adapter weights are excluded.\n'
        'Recorded absolute paths are provenance from Palmetto; images must be provisioned separately to rerun.\n'
        'No GitHub publication or collaborator invitation is performed by this code.\n')
    folders = ('code','metadata','runs','reports','provenance','launch','jobs','logs','evidence')
    files = [work/'config.json',work/'EXPORT_README.txt']
    if (work/'selection.json').is_file():
        files.append(work/'selection.json')
    for name in folders:
        files += [p for p in (work/name).rglob('*') if p.is_file() and not p.is_symlink()
                  and '__pycache__' not in p.parts and p.suffix not in ('.lock','.tmp','.pyc')]
    archive = work/f'wildfire_week3_results_{stamp()}_{uuid.uuid4().hex[:4]}.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        checks = []
        for path in sorted(set(files)):
            rel=str(path.relative_to(work))
            # Hash exactly the bytes added; active Slurm log files may still grow.
            payload=path.read_bytes()
            z.writestr(rel,payload)
            checks.append(hashlib.sha256(payload).hexdigest()+'  '+rel)
        z.writestr('SHA256SUMS.txt','\n'.join(checks)+'\n')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None: raise RuntimeError('Export ZIP integrity check failed.')
    return archive


def status(work,cfg):
    print('Results:',work)
    for relative in ('metadata/preparation_status.json','metadata/pairing_counts.json',
                     'metadata/exclusion_audit.json','selection.json','reports/remaining_deliverables.json'):
        path=work/relative
        if path.is_file():
            obj=read(path)
            keys=('status','ready','counts_by_k','best_formats','step_a_complete','step_b_complete','qualitative',
                  'source_images','included_images','excluded_images','included_sequences','excluded_sequence_count',
                  'kept_test_images','full315_grouping_complete')
            print(relative,json.dumps({k:obj[k] for k in keys if k in obj},indent=2))
        else: print(relative,': not yet available')
    for path in sorted((work/'jobs').glob('submission_*.json')):
        print(path.name,[(j['key'],j.get('job_id')) for j in read(path)['jobs']])
    if shutil.which('squeue'): print('Active temporal job IDs:',active_jobs(work))
    for path in sorted((work/'runs').glob('*/*/k*/predictions.jsonl')):
        with path.open() as f: count=sum(bool(line.strip()) for line in f)
        print(path.relative_to(work),count,'saved responses',
              '(completion marker present)' if path.with_name('completion.json').exists() else '(in progress)')
    for path in sorted(work.glob('wildfire_week3_results_*.zip')): print('Export:',path)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','download','check','submit','status','report','export','worker'))
    parser.add_argument('--project',default=os.getcwd())
    parser.add_argument('--results',help='An existing isolated results directory; default uses week3_temporal_exclude17_a100_latest.txt.')
    parser.add_argument('--new',action='store_true',help='prepare/download only: create a separate experiment.')
    parser.add_argument('--review-map',help='prepare only: copy a reviewed CSV without editing its contents.')
    parser.add_argument('--gpu-3b',default='a100')
    parser.add_argument('--gpu-7b',default='a100')
    parser.add_argument('--partition',default=os.getenv('PARTITION','work1'))
    parser.add_argument('--cpus',type=int,default=4)
    parser.add_argument('--memory',default='64G',help='Host RAM per GPU job, not GPU memory.')
    parser.add_argument('--time',default='12:00:00',help='Wall-clock limit per GPU stage.')
    parser.add_argument('--account',default=os.getenv('SLURM_ACCOUNT'))
    parser.add_argument('--qos',default=os.getenv('SLURM_QOS'))
    parser.add_argument('--dry-run',action='store_true',help='Check prerequisites and print submissions without queuing jobs.')
    parser.add_argument('--shell-script',help=argparse.SUPPRESS)
    parser.add_argument('--job-action',choices=('stage_a','stage_b','select','report'),help=argparse.SUPPRESS)
    parser.add_argument('--model',choices=('3b','7b','both'),default='both',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.new and (args.results or args.action not in ('prepare','download')):
        parser.error('--new is only for prepare/download without --results')
    if args.review_map and args.action!='prepare': parser.error('--review-map is only for prepare')
    project,work,cfg=resolve_work(args,create=args.action in ('prepare','download'))
    if args.action=='status': return status(work,cfg)
    if args.action=='prepare': return prepare(work,cfg,args.review_map)
    if args.action=='download':
        if (work/'provenance/data_frozen.json').exists():
            raise RuntimeError('This experiment is frozen. Download before submission, or create a new experiment.')
        from week3.cli import download
        return download(dict(cfg,offline=False))
    if args.action=='submit': return submit(args,project,work,cfg)
    if args.action in ('report','export') and shutil.which('squeue') and active_jobs(work):
        raise RuntimeError('Jobs are still active. Wait before manual report/export; the final dependency job exports automatically.')
    check_data(work,cfg)
    if args.action=='check':
        check_completed_part1(work,cfg);cache_check(cfg)
        print('All computational prerequisites passed. No GPU jobs submitted.');return
    if args.action=='report': return report(work,cfg)
    if args.action=='export':
        print('Results archive:',export_results(work,cfg));return
    if not os.getenv('SLURM_JOB_ID'):
        raise RuntimeError('Worker must execute inside its Slurm allocation; use the submit action.')
    if not args.job_action: parser.error('worker requires --job-action')
    ident=f'{args.job_action}_{args.model}_{os.environ["SLURM_JOB_ID"]}'
    audit=work/'jobs'/f'worker_{ident}.json'
    write(audit,{'status':'running','started_utc':stamp(),'action':args.job_action,'model':args.model})
    try:
        if args.job_action in ('stage_a','stage_b'):
            run_gpu(work,cfg,args.job_action,args.model)
        elif args.job_action=='select':
            from week3.metrics import select_best
            with lock(work/'jobs/report.lock'):
                print(json.dumps(select_best(cfg),indent=2),flush=True)
                write_scope_note(work)
        elif args.job_action=='report': report(work,cfg)
        write(audit,{'status':'complete','finished_utc':stamp(),'action':args.job_action,'model':args.model})
    except BaseException as exc:
        write(audit,{'status':'failed','finished_utc':stamp(),'error':str(exc),'action':args.job_action,'model':args.model})
        raise


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}',file=sys.stderr,flush=True)
        raise
