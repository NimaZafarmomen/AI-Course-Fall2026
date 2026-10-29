"""Full FIgLib review, immutable test-sample checks, and temporal pairing.

No model libraries are imported. Original Week 2 files are always read-only.
Offsets are seconds in FIgLib filenames, converted to minutes since visible
plume; they are never interpreted as time since physical ignition.
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from wildfire.common import read_jsonl, sha256_file, validate_manifest, write_csv, write_json, write_jsonl

OFFICIAL_MANIFEST_SHA256 = 'f6195b9519721cfc4aca5b11adb5797bd78ada63bb29ab277eab7ebd21c19ef6'
AUTHOR_METADATA_SHA256 = 'c3465c121669b0f92426451799140b0d30bc7caf7512aff9326fefa698ecb1a6'
OFFSET_RE = re.compile(r'(?P<timestamp>\d{10})_(?P<offset>[+-]\d+)$')
DATE_RE = re.compile(r'^(20\d{2})(\d{2})(\d{2})(?:_|$)')
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
SPLITS = ('train', 'val', 'test')
MAP_FIELDS = ['sequence_id', 'event_id', 'split', 'reviewed', 'locked_existing',
              'suggested_event_id', 'suggested_split', 'notes']


def _root(cfg):
    return Path(cfg['week3_dir']).expanduser().resolve()


def _metadata(cfg):
    path = _root(cfg) / 'metadata'
    path.mkdir(parents=True, exist_ok=True)
    return path


def _read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def parse_offset(path):
    """Return (Unix timestamp, minutes since visible plume) from a frame name."""
    match = OFFSET_RE.search(Path(path).stem)
    if not match:
        raise ValueError(f'Unrecognized FIgLib signed time offset: {path}')
    return int(match['timestamp']), int(match['offset']) / 60.0


def parse_frame_time(path):
    """Inventory timestamp-only author frames without inventing plume onset.

    The pinned release includes 180 unsigned frames in a sequence flagged
    mislabeled by its authors. Keep those images in the inventory and leakage
    audit. Only signed names establish minutes since visible plume. Frozen test
    images continue to use the stricter parse_offset function.
    """
    stem = Path(path).stem
    if re.fullmatch(r'\d{10}', stem):
        return int(stem), None
    return parse_offset(path)


def is_nonwildfire(sequence_id):
    """Tag only the documented house/VEGMGMT sequence-name tokens."""
    tokens = re.split(r'[^A-Za-z0-9]+', str(sequence_id).lower())
    return 'house' in tokens or 'vegmgmt' in tokens


def _sequence_key(value):
    path = Path(str(value).replace('\\', '/'))
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        path = path.with_suffix('')
    if len(path.parts) < 2:
        raise ValueError(f'Author metadata frame lacks sequence and filename: {value}')
    return '/'.join(path.parts[-2:])


def locked_assignments(old_rows, old_map):
    """Derive immutable group/split assignments from the completed experiment."""
    by_sequence, by_event = {}, {}
    map_rows = {r['sequence_id']: r for r in old_map}
    if len(map_rows) != len(old_map):
        raise ValueError('Duplicate sequence in original reviewed event map')
    for row in old_rows:
        seq, event, split = row['sequence_id'], row['event_id'], row.get('split')
        if split not in SPLITS:
            raise ValueError(f'Original split missing/invalid: {seq}')
        if seq in by_sequence and by_sequence[seq] != (event, split):
            raise ValueError(f'Original sequence crosses groups/splits: {seq}')
        if event in by_event and by_event[event] != split:
            raise ValueError(f'Original event leakage: {event}')
        mapping = map_rows.get(seq)
        if not mapping or mapping.get('reviewed', '').strip() != '1':
            raise ValueError(f'Original reviewed mapping missing: {seq}')
        if mapping.get('event_id') != event:
            raise ValueError(f'Original event map disagrees with saved splits: {seq}')
        by_sequence[seq] = (event, split)
        by_event[event] = split
    return by_sequence, by_event


def _new_group_split(event_id, seed):
    """Stable assignment for a newly reviewed group, without reshuffling old groups."""
    value = int(hashlib.sha256(f'{seed}:{event_id}'.encode()).hexdigest()[:16], 16) / 2**64
    return 'test' if value < .30 else 'val' if value < .40 else 'train'


def resolve_reviewed_groups(entries, expected_sequences, locked_sequences, locked_events, seed=42):
    """Validate review and inherit existing groups' splits, especially test groups.

    Returns (resolved mapping, unresolved sequence list). A new sequence may join
    an existing event only after reviewed=1 is set by a person. Existing event
    identities cannot be renamed, merged, or reassigned by this operation.
    """
    mapping = {r['sequence_id']: r for r in entries}
    if len(mapping) != len(entries):
        raise ValueError('Duplicate sequence in full-release event map')
    expected_sequences = set(expected_sequences)
    if set(mapping) != expected_sequences:
        raise ValueError('Full-release event map must have exactly the author release sequences; '
                         f'missing={sorted(expected_sequences-set(mapping))[:5]}, '
                         f'extra={sorted(set(mapping)-expected_sequences)[:5]}')
    resolved, pending, event_splits = {}, [], dict(locked_events)
    for seq in sorted(mapping):
        row = mapping[seq]
        event, split = str(row.get('event_id', '')).strip(), str(row.get('split', '')).strip()
        reviewed = str(row.get('reviewed', '')).strip() == '1'
        if seq in locked_sequences:
            original_event, original_split = locked_sequences[seq]
            if not reviewed or event != original_event or split != original_split:
                raise ValueError(f'Attempt to alter locked existing assignment: {seq}; '
                                 f'expected event={original_event}, split={original_split}, reviewed=1')
        if not reviewed or not event or event.startswith('REVIEW:'):
            pending.append(seq)
            continue
        if split and split not in SPLITS:
            raise ValueError(f'Invalid split for {seq}: {split}')
        if event in event_splits:
            if split and split != event_splits[event]:
                raise ValueError(f'Event {event} already belongs to {event_splits[event]}; '
                                 f'{seq} cannot be assigned to {split}')
            split = event_splits[event]
        else:
            split = split or _new_group_split(event, seed)
            event_splits[event] = split
        resolved[seq] = {'event_id': event, 'split': split, 'reviewed': True}
    return resolved, pending


def create_review_template(path, sequences, locked_sequences, locked_events):
    """Create once; subsequent calls never overwrite a person's review edits."""
    path = Path(path)
    if path.exists():
        return False
    rows = []
    for seq in sorted(sequences):
        locked = seq in locked_sequences
        event, split = locked_sequences.get(seq, ('', ''))
        match = DATE_RE.match(seq)
        suggestion = 'date:' + '-'.join(match.groups()) if match else ''
        rows.append({'sequence_id': seq, 'event_id': event, 'split': split,
                     'reviewed': '1' if locked else '0', 'locked_existing': '1' if locked else '0',
                     'suggested_event_id': event if locked else suggestion,
                     'suggested_split': split if locked else locked_events.get(suggestion, ''),
                     'notes': 'LOCKED: preserve original event and split.' if locked else
                     'MANUAL REVIEW: identify same fire across cameras/dates; suggestions are not verified. '
                     'Set event_id and reviewed=1. Joining an existing group inherits its split.'})
    write_csv(path, rows, MAP_FIELDS)
    return True


class ImageHashCache:
    """Content SHA256 cache invalidated by resolved path, size, and mtime_ns."""
    def __init__(self, path):
        self.path = Path(path)
        self.items = json.loads(self.path.read_text()) if self.path.is_file() else {}
        self.updates = 0

    def get(self, path):
        path = Path(path).resolve()
        stat = path.stat()
        key = str(path)
        previous = self.items.get(key, {})
        if previous.get('size') == stat.st_size and previous.get('mtime_ns') == stat.st_mtime_ns:
            return previous['sha256']
        digest = sha256_file(path)
        self.items[key] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'sha256': digest}
        self.updates += 1
        if self.updates % 1000 == 0:
            self.save()
        return digest

    def save(self):
        write_json(self.path, self.items)


def _image_size(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.size


def _clip_author_boxes(boxes, width, height, key):
    result = []
    for box in boxes:
        if len(box) != 4 or any(not math.isfinite(float(v)) for v in box):
            raise ValueError(f'Invalid author box for {key}')
        x1, y1, x2, y2 = map(float, box)
        if x2 <= x1 or y2 <= y1 or max(-x1, -y1, x2-width, y2-height, 0) > 1.0:
            raise ValueError(f'Invalid author box geometry for {key}: {box}')
        clipped = [max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2)]
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            raise ValueError(f'Empty clipped author box for {key}')
        result.append(clipped)
    return result


def index_release(cfg):
    """Inventory only the pinned original release; do not invent missing frames."""
    full = Path(cfg['full_figlib_dir']).expanduser().resolve()
    meta_path = full / 'metadata.json'
    if not meta_path.is_file():
        raise FileNotFoundError(f'Missing {meta_path}. Run download_full315 first.')
    meta = json.loads(meta_path.read_text())
    sequences = meta.get('fire_to_images', {})
    expected_count = int(cfg.get('expected_sequences', 315))
    if len(sequences) != expected_count:
        raise ValueError(f'Expected pinned original {expected_count} sequences, found {len(sequences)}')
    if expected_count == 315:
        if meta.get('sha256') != AUTHOR_METADATA_SHA256 or len(meta.get('bbox_labels', {})) != 5046:
            raise ValueError('Pinned FIgLib author metadata identity/count mismatch; rerun download_full315.')
        author_pickle = full / 'author_metadata.pkl'
        if author_pickle.is_file() and sha256_file(author_pickle) != AUTHOR_METADATA_SHA256:
            raise ValueError('Pinned FIgLib author metadata file checksum mismatch')
    expected = set()
    for sequence, names in sequences.items():
        if not names:
            raise ValueError(f'Author metadata contains an empty sequence: {sequence}')
        for name in names:
            key = _sequence_key(name)
            if key.split('/')[0] != sequence or key in expected:
                raise ValueError(f'Author metadata sequence/frame mismatch or duplicate: {name}')
            expected.add(key)
    image_root = full / 'images'
    if not image_root.is_dir():
        raise FileNotFoundError(f'Full-release image directory missing: {image_root}')
    lookup, unexpected, duplicate_keys, unknown_times = {}, [], [], []
    for path in sorted(image_root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        key = path.parent.name + '/' + path.stem
        if key not in expected:
            unexpected.append(str(path))
            continue
        if key in lookup:
            duplicate_keys.append(key)
            continue
        timestamp, minutes = parse_frame_time(path)
        if minutes is None:
            unknown_times.append({'image_id': 'figlib:' + path.parent.name + '/' + path.name,
                                  'sequence_id': path.parent.name, 'image_path': str(path.resolve()),
                                  'timestamp_utc': timestamp,
                                  'reason': 'Author-listed filename has no signed visible-plume offset; onset unknown.'})
        lookup[key] = path.resolve()
    if duplicate_keys:
        raise ValueError(f'Ambiguous duplicate sequence/frame paths in full release: {duplicate_keys[:5]}')
    observed_sequences = {key.split('/')[0] for key in lookup}
    missing_sequences = sorted(set(sequences) - observed_sequences)
    missing_frames = sorted(expected - set(lookup))
    inventory = {'scope': 'Pinned original FIgLib release; not the growing current archive',
                 'expected_sequences': len(sequences), 'observed_sequences': len(observed_sequences),
                 'expected_author_frames': len(expected), 'observed_author_frames': len(lookup),
                 'missing_sequences': missing_sequences, 'missing_author_frames': missing_frames,
                 'unexpected_image_count': len(unexpected), 'unexpected_image_examples': unexpected[:20],
                 'metadata_sha256': sha256_file(meta_path),
                 'author_metadata_sha256': meta.get('sha256'),
                 'unknown_visible_plume_time_frames': len(unknown_times),
                 'unknown_visible_plume_time_sequences': sorted({r['sequence_id'] for r in unknown_times}),
                 'timing_policy': 'Retain unsigned author-listed frames for completeness, event review, and leakage audit; exclude them from temporal references. Do not invent onset or negative labels.',
                 'full_release_complete': not missing_sequences and not missing_frames,
                 'missing_frame_policy': 'All author-listed frames must exist. Missing listed files block preparation; timestamps absent from author metadata remain legitimate temporal skips.'}
    write_json(_metadata(cfg) / 'full315_inventory.json', inventory)
    write_json(_metadata(cfg) / 'unknown_plume_times.json',
               {'count': len(unknown_times), 'frames': unknown_times,
                'policy': inventory['timing_policy']})
    if missing_sequences:
        raise ValueError(f'Full release incomplete: {len(missing_sequences)} sequences absent; '
                         f'first={missing_sequences[:5]}. Finish download_full315.')
    if missing_frames:
        raise ValueError(f'Full release incomplete: {len(missing_frames)} author-listed frames absent; '
                         f'first={missing_frames[:5]}. Inspect full315_inventory.json and repair/re-extract affected archives. '
                         'An archive with a few files present does not count as a complete sequence.')
    return meta, lookup, inventory


def choose_reference(frames, now_minutes, k):
    """Exact target first; otherwise nearest EARLIER frame within one minute.

    The earlier fallback is <= target, never a closer frame on its later side.
    Each record needs minutes_since_visible_plume. Duplicate timestamps fail.
    """
    if k <= 0:
        raise ValueError('Temporal lag k must be positive')
    ordered = sorted(frames, key=lambda r: r['minutes_since_visible_plume'])
    times = [float(r['minutes_since_visible_plume']) for r in ordered]
    if len(times) != len(set(times)):
        raise ValueError('Ambiguous duplicate offsets in a camera sequence')
    target = float(now_minutes) - float(k)
    index = bisect.bisect_right(times, target + 1e-9) - 1
    if index < 0:
        return None, 'skip', 'no_reference_at_or_before_target'
    candidate = ordered[index]
    difference = target - times[index]
    if difference > 1.0 + 1e-9:
        return None, 'skip', 'nearest_earlier_reference_more_than_one_minute_before_target'
    status = 'exact' if abs(difference) <= 1e-9 else 'substitute'
    return candidate, status, 'exact_target' if status == 'exact' else 'nearest_earlier_within_one_minute'


def make_pairs(current, all_frames, ks=(1, 3, 5, 10)):
    by_sequence = defaultdict(list)
    for frame in all_frames:
        if frame.get('minutes_since_visible_plume') is not None:
            by_sequence[frame['sequence_id']].append(frame)
    pairs = []
    for row in current:
        for k in ks:
            before, status, reason = choose_reference(by_sequence[row['sequence_id']], row['minutes_since_visible_plume'], k)
            pairs.append({'image_id': row['image_id'], 'event_id': row['event_id'],
                          'sequence_id': row['sequence_id'], 'k': int(k),
                          'now_path': row['resolved_image_path'],
                          'before_path': before['resolved_image_path'] if before else None,
                          'before_image_id': before['image_id'] if before else None,
                          'now_minutes': row['minutes_since_visible_plume'],
                          'before_minutes': before['minutes_since_visible_plume'] if before else None,
                          'actual_lag_minutes': row['minutes_since_visible_plume']-before['minutes_since_visible_plume'] if before else None,
                          'requested_reference_minutes': row['minutes_since_visible_plume']-k,
                          'status': status, 'reason': reason,
                          'now_sha256': row['sha256'], 'before_sha256': before['sha256'] if before else None})
    return pairs


def leakage_audit(all_frames, locked_sequences):
    events, hashes, sequence_splits = defaultdict(set), defaultdict(set), defaultdict(set)
    hash_records = defaultdict(list)
    for row in all_frames:
        events[row['event_id']].add(row['split'])
        hashes[row['sha256']].add(row['split'])
        sequence_splits[row['sequence_id']].add(row['split'])
        hash_records[row['sha256']].append(row['image_id'])
        if row['sequence_id'] in locked_sequences:
            if (row['event_id'], row['split']) != locked_sequences[row['sequence_id']]:
                raise ValueError(f'Existing assignment moved: {row["sequence_id"]}')
    event_leaks = sorted(event for event, splits in events.items() if len(splits) > 1)
    hash_leaks = {h: {'splits': sorted(hashes[h]), 'image_ids': ids}
                  for h, ids in hash_records.items() if len(hashes[h]) > 1}
    sequence_leaks = sorted(seq for seq, splits in sequence_splits.items() if len(splits) > 1)
    return {'passed': not event_leaks and not hash_leaks and not sequence_leaks,
            'event_groups_crossing_splits': event_leaks, 'identical_image_bytes_crossing_splits': hash_leaks,
            'sequences_crossing_splits': sequence_leaks,
            'existing_sequence_assignments_preserved': True,
            'counts_by_split': {split: {'sequences': sum(splits == {split} for splits in sequence_splits.values()),
                                       'event_groups': sum(splits == {split} for splits in events.values()),
                                       'images': sum(r['split'] == split for r in all_frames)} for split in SPLITS},
            'scope': 'Reviewed event assignments plus SHA256-identical image bytes; visual near-duplicates and physical incident identities still depend on human review.'}


def _frozen(cfg):
    path = Path(cfg['manifest']).expanduser().resolve()
    expected_hash = cfg.get('expected_manifest_sha256', OFFICIAL_MANIFEST_SHA256)
    if sha256_file(path) != expected_hash:
        raise ValueError('Official frozen manifest SHA256 mismatch. Do not regenerate or edit the original file.')
    rows = read_jsonl(path)
    validate_manifest(rows, check_files=False)
    if len(rows) != int(cfg.get('expected_test_images', 500)):
        raise ValueError('Official frozen test sample has an unexpected image count')
    if any(r.get('split') != 'test' or not r.get('sha256') for r in rows):
        raise ValueError('Every official test row must have split=test and its recorded image SHA256')
    return rows


def prepare(cfg):
    """Prepare full-release metadata and temporal pairs, or return a review gate."""
    output = _metadata(cfg)
    # Invalidate a previous ready marker before any check that may fail. Otherwise
    # a failed re-audit could leave a stale successful preparation usable.
    write_json(output / 'preparation_status.json',
               {'status': 'preparing', 'ready': False,
                'message': 'Preparation is incomplete or failed; rerun prepare and inspect its error.'})
    current_original = _frozen(cfg)
    old_rows = read_jsonl(cfg['old_splits'])
    locked_sequences, locked_events = locked_assignments(old_rows, _read_csv(cfg['original_event_map']))
    old_by_id = {r['image_id']: r for r in old_rows}
    for row in current_original:
        previous = old_by_id.get(row['image_id'])
        if not previous or any(previous.get(k) != row.get(k) for k in ('event_id', 'split', 'smoke', 'boxes', 'width', 'height')):
            raise ValueError(f'Original frozen sample disagrees with original all-splits records: {row["image_id"]}')
    meta, lookup, inventory = index_release(cfg)
    missing_old = sorted(set(locked_sequences) - set(meta['fire_to_images']))
    if missing_old:
        raise ValueError(f'Original sequences are absent from pinned full release: {missing_old[:5]}')
    review_path = output / 'event_map_full315.csv'
    created = create_review_template(review_path, meta['fire_to_images'], locked_sequences, locked_events)
    mapping, pending = resolve_reviewed_groups(_read_csv(review_path), meta['fire_to_images'],
                                               locked_sequences, locked_events, int(cfg.get('seed', 42)))
    common = {'manifest_sha256': sha256_file(cfg['manifest']), 'full315_inventory': inventory,
              'review_csv': str(review_path), 'new_review_template_created': created,
              'locked_existing_sequences': len(locked_sequences), 'locked_existing_groups': len(locked_events)}
    if pending:
        result = dict(common, status='needs_review', ready=False, unreviewed_sequences=pending,
                      message=f'Review {len(pending)} new sequences in {review_path}; set verified event_id and reviewed=1. '
                              'Existing assignments are locked. A new sequence of a test fire must use that existing event_id and inherit test. '
                              'Rerun prepare after review; automatic date suggestions are not incident verification.')
        write_json(output / 'preparation_status.json', result)
        print(result['message'], flush=True)
        return result
    hash_cache = ImageHashCache(output / 'image_hash_cache.json')
    frames = []
    clipping_audit = []
    sequence_anchors, sequence_offsets = {}, defaultdict(set)
    bbox_lookup = meta.get('bbox_labels', {})
    for index, (key, path) in enumerate(sorted(lookup.items()), 1):
        sequence = key.split('/')[0]
        unix_time, minutes = parse_frame_time(path)
        if minutes is not None:
            anchor = unix_time - round(minutes * 60)
            if sequence in sequence_anchors and sequence_anchors[sequence] != anchor:
                raise ValueError(f'Inconsistent timestamp/visible-plume offset anchor within sequence: {sequence}')
            if minutes in sequence_offsets[sequence]:
                raise ValueError(f'Ambiguous duplicate time offset within sequence: {sequence}, {minutes}')
            sequence_anchors[sequence] = anchor
            sequence_offsets[sequence].add(minutes)
        width, height = _image_size(path)
        raw_boxes = bbox_lookup.get(key, [])
        boxes = _clip_author_boxes(raw_boxes, width, height, key)
        corrections = [{'box_index': i, 'raw_box': raw, 'clipped_box': clipped}
                       for i, (raw, clipped) in enumerate(zip(raw_boxes, boxes)) if raw != clipped]
        clipping_audit.extend({'image_id': 'figlib:' + sequence + '/' + path.name,
                               'width': width, 'height': height, **change} for change in corrections)
        smoke = True if boxes else None if minutes is None else minutes >= 0
        frame = {'image_id': 'figlib:' + sequence + '/' + path.name,
                 'sequence_id': sequence, 'event_id': mapping[sequence]['event_id'],
                 'split': mapping[sequence]['split'], 'group_verified': True,
                 'resolved_image_path': str(path), 'image_path': str(path),
                 'timestamp_utc': unix_time, 'minutes_since_visible_plume': minutes,
                 'width': width, 'height': height, 'sha256': hash_cache.get(path),
                 'smoke': smoke, 'boxes': boxes, 'bbox_status': 'annotated' if boxes else 'unknown' if smoke is None else 'unannotated' if smoke else 'negative',
                 'boxes_raw': raw_boxes, 'bbox_boundary_corrections': corrections,
                 'bbox_boundary_policy': 'clip_at_most_1px_overflow_v1',
                 'nonwildfire': is_nonwildfire(sequence),
                 'quality_flags': [flag for flag in ('night_fires', 'mislabeled_fires', 'monochrome_fires') if sequence in meta.get(flag, [])]}
        frames.append(frame)
        if index % 1000 == 0:
            print(f'Indexed and hash-checked {index}/{len(lookup)} full-release images', flush=True)
    hash_cache.save()
    write_json(output / 'full315_bbox_clipping_audit.json',
               {'policy': 'clip_at_most_1px_overflow_v1', 'correction_count': len(clipping_audit),
                'corrections': clipping_audit})
    leakage = leakage_audit(frames, locked_sequences)
    write_json(output / 'leakage_report.json', leakage)
    if not leakage['passed']:
        raise ValueError(f'Cross-split leakage found. Inspect {output / "leakage_report.json"}; do not move old groups to conceal it.')
    frame_by_key = {r['sequence_id'] + '/' + Path(r['resolved_image_path']).stem: r for r in frames}
    current = []
    for original in current_original:
        sequence, stem = original['sequence_id'], Path(original['image_path']).stem
        frame = frame_by_key.get(sequence + '/' + stem)
        if not frame:
            raise FileNotFoundError(f'Frozen test image absent from full release: {original["image_id"]}')
        original_path = Path(original['image_path']).expanduser()
        resolved = original_path.resolve() if original_path.is_file() else Path(frame['resolved_image_path'])
        checksum = hash_cache.get(resolved)
        if checksum != original['sha256'] or frame['sha256'] != original['sha256']:
            raise ValueError(f'Frozen image bytes differ from recorded SHA256: {original["image_id"]}')
        width, height = _image_size(resolved)
        if (width, height) != (original['width'], original['height']):
            raise ValueError(f'Frozen image dimensions mismatch: {original["image_id"]}')
        unix_time, minutes = parse_offset(resolved)
        if original.get('minutes_since_visible_plume') is not None and abs(minutes-original['minutes_since_visible_plume']) > 1e-9:
            raise ValueError(f'Frozen filename time offset mismatch: {original["image_id"]}')
        if (frame['event_id'], frame['split']) != (original['event_id'], 'test'):
            raise ValueError(f'Frozen test group moved: {original["image_id"]}')
        if frame['smoke'] != original['smoke'] or frame['boxes'] != original['boxes']:
            raise ValueError(f'Frozen annotations disagree with pinned author metadata: {original["image_id"]}')
        current.append(dict(original, resolved_image_path=str(resolved),
                            minutes_since_visible_plume=minutes, nonwildfire=is_nonwildfire(sequence)))
    nonwildfire_count = sum(r['nonwildfire'] for r in current)
    expected_nonwildfire = int(cfg.get('expected_nonwildfire', 35))
    if nonwildfire_count != expected_nonwildfire:
        raise ValueError(f'Expected {expected_nonwildfire} documented house/VEGMGMT images; observed {nonwildfire_count}. Review tags before reporting.')
    pairs = make_pairs(current, frames, tuple(cfg.get('ks', (1, 3, 5, 10))))
    counts = {str(k): dict(Counter(r['status'] for r in pairs if r['k'] == k)) for k in cfg.get('ks', (1, 3, 5, 10))}
    for values in counts.values():
        for key in ('exact', 'substitute', 'skip'):
            values.setdefault(key, 0)
        values['eligible'] = values['exact'] + values['substitute']
    write_jsonl(output / 'all_frames.jsonl', frames)
    write_jsonl(output / 'current_frames.jsonl', current)
    write_jsonl(output / 'pairs.jsonl', pairs)
    write_json(output / 'pairing_counts.json', {'counts_by_k': counts, 'test_images': len(current),
                                             'unknown_time_reference_frames_excluded': inventory['unknown_visible_plume_time_frames'],
                                             'unknown_time_audit': str(output / 'unknown_plume_times.json'),
                                             'reference_rule': 'Exact t-k, else nearest strictly earlier frame within one minute; no later frame.',
                                             'time_anchor': 'minutes since visible plume'})
    write_csv(output / 'nonwildfire_tags.csv', [{'image_id': r['image_id'], 'sequence_id': r['sequence_id'],
                                               'nonwildfire': int(r['nonwildfire']),
                                               'tag_source': 'sequence name token house/VEGMGMT'} for r in current])
    write_csv(output / 'event_map_full315_resolved.csv', [{'sequence_id': seq, **mapping[seq]} for seq in sorted(mapping)])
    hash_cache.save()
    result = dict(common, status='ready', ready=True, official_test_images=len(current),
                  nonwildfire_count=nonwildfire_count, counts_by_k=counts,
                  split_counts=leakage['counts_by_split'],
                  full_frame_count=len(frames), pairs=len(pairs),
                  original_manifest_unchanged=sha256_file(cfg['manifest']) == common['manifest_sha256'],
                  event_map_sha256=sha256_file(review_path),
                  current_frames_sha256=sha256_file(output/'current_frames.jsonl'),
                  pairs_sha256=sha256_file(output/'pairs.jsonl'))
    write_json(output / 'preparation_status.json', result)
    print(f'Week 3 data ready: {len(current)} frozen images, {len(frames)} full-release frames, {len(pairs)} pair requests.', flush=True)
    return result


def _assert_ready(cfg):
    path = _metadata(cfg) / 'preparation_status.json'
    if not path.is_file():
        raise FileNotFoundError('Run prepare first to build and review Week 3 metadata.')
    status = json.loads(path.read_text())
    if status.get('status') != 'ready':
        raise ValueError(status.get('message', 'Week 3 metadata is not ready; run prepare.'))
    if sha256_file(cfg['manifest']) != status['manifest_sha256']:
        raise ValueError('Original frozen manifest changed after preparation')
    if sha256_file(status['review_csv']) != status['event_map_sha256']:
        raise ValueError('Reviewed event map changed after preparation; rerun prepare and audit before inference')
    for name, field in (('current_frames.jsonl', 'current_frames_sha256'), ('pairs.jsonl', 'pairs_sha256')):
        if sha256_file(_metadata(cfg)/name) != status[field]:
            raise ValueError(f'{name} changed after preparation; rerun prepare')
    return status


def load_current(cfg):
    _assert_ready(cfg)
    return read_jsonl(_metadata(cfg) / 'current_frames.jsonl')


def load_pairs(cfg):
    _assert_ready(cfg)
    return read_jsonl(_metadata(cfg) / 'pairs.jsonl')


# Friendly alias for callers that need only the original-release inventory.
index = index_release
