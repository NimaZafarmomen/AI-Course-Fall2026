#!/usr/bin/env python3
"""Week 3 prep: assign new FIgLib sequences to event groups without moving test groups,
tag non-wildfire images, and run a leakage check.

Usage: python -I assign_splits.py SEQ_DIR REVIEWED_MAP FROZEN_MANIFEST_JSONL OUT_DIR RELEASE_METADATA_JSON
(FROZEN_MANIFEST is the original figlib500.jsonl; RELEASE_METADATA_JSON is the verified 315-sequence
author metadata, key fire_to_images.)
"""
import csv, json, os, random, re, sys, collections
from datetime import date, timedelta

seq_dir, map_csv, man_jsonl, out, release_json = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
DATE = re.compile(r'^(\d{4})(\d{2})(\d{2})')
NONWILD = re.compile(r'(^|_)house_|VEGMGMT', re.I)   # '_house_' folder and VEGMGMT; not RockHouse/housefire

reviewed = {r['sequence_id']: r['event_id'] for r in csv.DictReader(open(map_csv, encoding='utf-8-sig'))}
ids = [json.loads(l) for l in open(man_jsonl) if l.strip()]
release_set = set(json.load(open(release_json))['fire_to_images'])
assert len(release_set) == 315
test_events = {r['event_id'] for r in ids}

# Reproduce the original seed-42 split of the 71 reviewed groups (wildfire/data.py:split_rows)
events = sorted(set(reviewed.values()))
rng = random.Random(42); rng.shuffle(events)
nt, nv = max(1, round(len(events)*0.3)), max(1, round(len(events)*0.1))
group_split = {e: 'test' if i < nt else 'val' if i < nt+nv else 'train' for i, e in enumerate(events)}
repro_test = {e for e, s in group_split.items() if s == 'test'}
assert test_events <= repro_test, f"500-image groups not all in reproduced test: {test_events-repro_test}"
print(f"reproduced split: {collections.Counter(group_split.values())}; 500-image groups={len(test_events)}, reproduced test groups={len(repro_test)}")

def ev_date(name):
    m = DATE.match(name)
    return date(*map(int, m.groups())) if m else None

all_seq = sorted(os.listdir(seq_dir))
release = [s for s in all_seq if s in release_set]       # exactly the 315 release sequences
assert len(release) == 315 and set(reviewed) <= release_set, 'local copy must contain the full release'
new = [s for s in release if s not in reviewed]
ex_dates = {}
for e, s in group_split.items():
    m = re.match(r'date:(\d{4})-(\d{2})-(\d{2})', e)
    if m: ex_dates[e] = date(*map(int, m.groups()))
rows, new_groups = [], {}
for s in new:
    d = ev_date(s); ev = f"date:{d.isoformat()}" if d else f"REVIEW:{s}"
    note = 'same-date proposal; review required'
    if ev in group_split:
        split, note = group_split[ev], 'joined existing group (same date)'
    else:
        near = [e for e, ed in ex_dates.items() if d and abs((ed-d).days) <= 1 and group_split[e] == 'test']
        if near:   # possible same fire across a day boundary -> conservative: test
            ev, split, note = near[0], 'test', f'within 1 day of test group {near[0]}; same fire possible -> test'
        else:
            new_groups.setdefault(ev, None); split = None
    rows.append([s, ev, split, note])
ng = sorted(new_groups); r2 = random.Random(42); r2.shuffle(ng)
nt2, nv2 = round(len(ng)*0.3), round(len(ng)*0.1)
for i, e in enumerate(ng): new_groups[e] = 'test' if i < nt2 else 'val' if i < nt2+nv2 else 'train'
for r in rows:
    if r[2] is None: r[2] = new_groups[r[1]]
with open(f'{out}/new_sequence_assignments.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['sequence_id', 'event_id', 'split', 'note']); w.writerows(rows)

# full table + leakage
final = {s: (reviewed[s], group_split[reviewed[s]]) for s in reviewed}
final.update({r[0]: (r[1], r[2]) for r in rows})
ev2split = collections.defaultdict(set)
for s, (e, sp) in final.items(): ev2split[e].add(sp)
leaks = {e: sp for e, sp in ev2split.items() if len(sp) > 1}
moved = [e for e in repro_test if ev2split[e] != {'test'}]
cnt = collections.Counter(sp for _, sp in final.values())
gcnt = collections.Counter(next(iter(v)) for v in ev2split.values())
nonwild_seq = [s for s in final if NONWILD.search(s)]
summary = dict(release_sequences=len(release), all_local_sequences=len(all_seq), not_in_release=len(all_seq)-len(release), not_in_release_list=sorted(set(all_seq)-release_set),
    previously_reviewed=len(reviewed), newly_assigned=len(rows), sequences_per_split=cnt, groups_per_split=gcnt,
    groups_with_multiple_splits=leaks, original_test_groups_moved=moved,
    new_seq_joined_existing_group=sum(r[3].startswith('joined') for r in rows), new_seq_forced_to_test=sum('-> test' in r[3] for r in rows),
    nonwildfire_sequences=nonwild_seq)
json.dump(summary, open(f'{out}/split_summary.json', 'w'), indent=1, default=dict)
with open(f'{out}/all_sequence_splits.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['sequence_id', 'event_id', 'split', 'nonwildfire'])
    for s in sorted(final): w.writerow([s, *final[s], int(bool(NONWILD.search(s)))])
tags = [[r['image_id'], int(bool(NONWILD.search(r['image_id'].split(':')[1].split('/')[0])))] for r in ids]
with open(f'{out}/manifest_nonwildfire_tags.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['image_id', 'nonwildfire']); w.writerows(tags)
print(json.dumps(summary, indent=1, default=dict)); print('tagged nonwildfire in 500:', sum(t[1] for t in tags))
