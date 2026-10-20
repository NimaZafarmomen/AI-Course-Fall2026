#!/usr/bin/env python3
"""Make a local FIgLib event-review page, or install a manually reviewed CSV.

Run using the existing project .venv; Pillow is its only non-standard dependency.
This helper does not download data, infer event identities, run models, or mark
rows reviewed automatically. Output: reports/event_review.html (self-contained).

Build:
  .venv/bin/python review_wildfire_events.py --project-dir "$PWD"
Install the CSV exported by the page:
  .venv/bin/python review_wildfire_events.py --project-dir "$PWD" \
      --install manifests/figlib.event_map.reviewed.csv
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from datetime import datetime, timezone
from urllib.parse import quote

FIELDS = ["sequence_id", "event_id", "reviewed", "source", "notes"]
HOLY = ["20180806_Holy_sp-s-mobo-c", "20180827_Holyflareup_sp-e-mobo-c"]
MLO = ["20190714_MLOSouth_lo-s-mobo-c", "20190715_MLOSouth1_lo-s-mobo-c"]


def read_map(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Expected CSV header {FIELDS}; got {reader.fieldnames}")
        rows = list(reader)
    if not rows or any(set(r) != set(FIELDS) or None in r.values() for r in rows):
        raise ValueError("Empty or malformed event map")
    ids = [r["sequence_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sequence IDs")
    return rows


def install(project, candidate):
    target = project / "manifests/figlib.event_map.csv"
    current = read_map(target)
    replacement = read_map(candidate)
    old = {r["sequence_id"]: r for r in current}
    new = {r["sequence_id"]: r for r in replacement}
    if set(old) != set(new):
        raise ValueError("CSV sequence IDs differ from the current project map")
    for sid, row in new.items():
        if row["source"] != old[sid]["source"]:
            raise ValueError(f"Source was changed: {sid}")
        if row["reviewed"].strip() != "1" or not row["event_id"].strip():
            raise ValueError(f"Still needs review / event ID: {sid}")
        if row["event_id"] != row["event_id"].strip():
            raise ValueError(f"Remove leading/trailing event-ID spaces: {sid}")
    if all(s in new for s in HOLY) and new[HOLY[0]]["event_id"] != new[HOLY[1]]["event_id"]:
        raise ValueError("Holy and Holyflareup must share an event group")
    groups = {r["event_id"] for r in replacement}
    if len(groups) < 3:
        raise ValueError("At least three event groups are needed for the existing splitter")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = target.with_name(target.name + ".backup-" + stamp)
    shutil.copy2(target, backup)
    fd, name = tempfile.mkstemp(prefix="event-map-", suffix=".csv", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(new[r["sequence_id"]] for r in current)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, target)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    print(f"Installed {len(new)} manually reviewed rows in {len(groups)} split groups.")
    print(f"Backup: {backup}")
    print("This validates the file structure, not the truth of incident identities.")
    print("NEXT: .venv/bin/python wildfire_one_cell.py --project-dir \"$PWD\" --action freeze")


def thumbnail(row):
    from PIL import Image, ImageDraw
    with Image.open(row["image_path"]) as source:
        image = source.convert("RGB")
    original_width, original_height = image.size
    image.thumbnail((900, 600))
    sx, sy = image.width / original_width, image.height / original_height
    draw = ImageDraw.Draw(image)
    for box in row.get("boxes", []):
        draw.rectangle([box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy], outline="#42ff62", width=2)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=83)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def selected_frames(rows):
    ordered = sorted(rows, key=lambda r: (r.get("timestamp_utc") or 0, r["image_id"]))
    negatives = [r for r in ordered if not r["smoke"]]
    positives = [r for r in ordered if r["smoke"] and r.get("boxes")]
    if not positives:
        positives = [r for r in ordered if r["smoke"]]
    choices = []
    if negatives:
        choices.append(("Last pre-plume frame", negatives[-1]))
    if positives:
        choices.append(("First annotated smoke frame", positives[0]))
        if positives[-1]["image_id"] != positives[0]["image_id"]:
            choices.append(("Last annotated smoke frame", positives[-1]))
    if not choices and ordered:
        choices.append(("Available frame", ordered[0]))
    return choices


PAGE = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FIgLib event review</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;margin:0;background:#f3f5f7;color:#17212b}
header,main{max-width:1450px;margin:auto;padding:22px}h1{margin:0;font-size:30px}h2{font-size:20px}
a{color:#175ca5}button,.file{background:#184f78;color:white;border:0;border-radius:5px;padding:9px 13px;cursor:pointer;font:inherit}
button.secondary{background:#e1e9ef;color:#17212b}button:disabled{opacity:.4;cursor:default}
.toolbar{position:sticky;top:0;z-index:2;background:#fff;padding:12px 22px;border-bottom:1px solid #cad3dc;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.toolbar input[type=search]{min-width:230px;flex:1;padding:9px}#status{font-weight:600}#message{color:#854309}
.notice{padding:15px;background:#fff4da;border-left:4px solid #bc790a;margin:14px 0}.notice p{margin:6px 0}
.card{background:white;border:1px solid #cad3dc;border-radius:8px;padding:16px;margin-bottom:20px;break-inside:avoid}
.card.checked{border-left:6px solid #218450}.card h2{overflow-wrap:anywhere;margin:0 0 6px}
.details{color:#556571;font-size:14px}.fields{display:grid;grid-template-columns:1fr 2fr;gap:12px;margin:12px 0}
.fields label{display:block;font-size:14px}.fields input,.fields textarea{font:inherit;width:100%;padding:8px;border:1px solid #9baab6;border-radius:4px}
.frames{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}figure{margin:0}img{width:100%;display:block;cursor:zoom-in}figcaption{font-size:13px;overflow-wrap:anywhere}
.check{font-weight:600;display:block;margin-top:12px}.check input{width:19px;height:19px;vertical-align:middle}.bad{color:#a22525}
@media(max-width:750px){.frames,.fields{grid-template-columns:1fr}.toolbar{position:static}}
</style>
<header><h1>FIgLib event review</h1>
<p>Keep every camera sequence from the same physical fire in the same split group. A date group is a starting proposal, not an incident ID.</p>
<div class="notice"><p><b>Review before checking a row.</b> Compare cameras and dates, use archive/incident records, and record the evidence or conservative grouping decision in Notes. Thumbnails alone cannot establish incident identity. Unknown relationships remain unchecked.</p>
<p>Keeping uncertain related sequences together is conservative. Group counts are not necessarily counts of physical fires. Do not split an existing date group without evidence that its incidents differ.</p>
<p>Green boxes are annotations. These resized thumbnails are for event review only; the model still uses the original images. Time offsets are relative to first visible plume, not confirmed ignition.</p></div>
<details open><summary><b>Known links and candidate groups</b></summary>
<p><b>Holy / Holyflareup:</b> the <a href="https://www.cityofrsm.org/CivicAlerts.aspx?AID=317&amp;ARC=582" target="_blank" rel="noopener">official August 27 notice</a> describes a flare-up within the Holy Fire burned area. The button joins the complete existing groups for these two sequences, retaining same-date connections. It resets affected review flags.</p>
<button id="holy" class="secondary">Join Holy-related groups</button>
<p><b>MLOSouth / MLOSouth1:</b> consecutive days and the same camera; physical identity is unconfirmed. You may keep their groups together conservatively and document this decision. This is not a verified incident match.</p>
<button id="mlo" class="secondary">Conservatively join MLO groups</button>
<p>Generic FIRE names still need review. Some sequences show vegetation management, drills, or a house fire; record the scope decision. Quality-flagged frames are excluded by the existing sampler.</p>
</details>
<p><b>Saving:</b> Export a CSV to save your work, including partial progress. Load that CSV to continue. Browser edits are not saved automatically. When complete, install the exported CSV with the Python helper; the original map is backed up.</p>
</header>
<div class="toolbar"><input id="search" type="search" placeholder="Find sequence, event ID, notes, or camera" aria-label="Search sequences">
<label><input id="pending" type="checkbox"> Pending only</label><span id="status"></span>
<button id="export">Export CSV</button><label class="file">Load CSV<input id="load" type="file" accept=".csv,text/csv" hidden></label>
<span id="message" role="status"></span></div>
<main id="cards"></main>
<script id="review-data" type="application/json">__DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('review-data').textContent);
let rows=data.rows; let dirty=false;
const columns=['sequence_id','event_id','reviewed','source','notes'];
const cards=document.getElementById('cards');
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function render(){
 cards.innerHTML=rows.map((r,i)=>`<article class="card ${r.reviewed==='1'?'checked':''}" data-index="${i}">
 <h2>${esc(r.sequence_id)}</h2><div class="details">${r.frame_count} frames · quality flags: ${esc(r.flags.join(', ')||'none')} · <a target="_blank" rel="noopener" href="${esc(r.archive)}">Full archive</a></div>
 <div class="fields"><label>Split group / event ID<input data-field="event_id" value="${esc(r.event_id)}"></label><label>Notes / evidence / unresolved questions<textarea data-field="notes" rows="2">${esc(r.notes)}</textarea></label></div>
 <div class="frames">${r.frames.map(f=>`<figure>${f.error?`<p class="bad">${esc(f.error)}</p>`:`<a href="${f.uri}" target="_blank" rel="noopener"><img src="${f.uri}" loading="lazy" alt="${esc(f.label)}: ${esc(r.sequence_id)}"></a>`}<figcaption>${esc(f.label)} · ${esc(f.minutes)} min from visible plume<br>${esc(f.name)}</figcaption></figure>`).join('')}</div>
 <label class="check"><input type="checkbox" data-field="reviewed" ${r.reviewed==='1'?'checked':''}> I reviewed this grouping and recorded my reasoning.</label></article>`).join('');
 applyFilters();
}
function applyFilters(){
 const q=document.getElementById('search').value.toLowerCase(),pending=document.getElementById('pending').checked;
 let shown=0;
 for(const card of cards.children){const r=rows[Number(card.dataset.index)];card.hidden=(pending&&r.reviewed==='1')||![r.sequence_id,r.event_id,r.notes].join(' ').toLowerCase().includes(q);if(!card.hidden)shown++;}
 document.getElementById('status').textContent=`${rows.filter(r=>r.reviewed==='1').length}/${rows.length} reviewed · ${shown} shown`;
}
cards.addEventListener('input',e=>{
 const field=e.target.dataset.field;if(!field)return;
 const card=e.target.closest('.card'),r=rows[Number(card.dataset.index)];
 if(field==='reviewed')r.reviewed=e.target.checked?'1':'0';
 else {r[field]=e.target.value;r.reviewed='0';card.querySelector('[data-field=reviewed]').checked=false;}
 card.classList.toggle('checked',r.reviewed==='1');dirty=true;
 document.getElementById('status').textContent=`${rows.filter(r=>r.reviewed==='1').length}/${rows.length} reviewed · unsaved edits`;
});
document.getElementById('search').addEventListener('input',applyFilters);
document.getElementById('pending').addEventListener('change',applyFilters);
function merge(ids,group,note){
 const selected=rows.filter(r=>ids.includes(r.sequence_id));
 if(selected.length!==ids.length){document.getElementById('message').textContent='Both candidate sequences are not present.';return;}
 const groups=new Set(selected.map(r=>r.event_id));
 const affected=rows.filter(r=>groups.has(r.event_id));
 if(!confirm(`Join all ${affected.length} rows in these existing groups? This keeps existing group connections and resets their review flags.`))return;
 affected.forEach(r=>{r.event_id=group;r.reviewed='0';r.notes += '\n'+note;});dirty=true;render();
 document.getElementById('message').textContent=`${affected.length} rows grouped; inspect and review them.`;
}
document.getElementById('holy').onclick=()=>merge(data.holy,'group:holy-2018-conservative','Holy/Holyflareup linked by official 2018-08-27 flare-up notice; complete prior groups retained conservatively. Other members are not asserted to be the same incident. https://www.cityofrsm.org/CivicAlerts.aspx?AID=317&ARC=582');
document.getElementById('mlo').onclick=()=>merge(data.mlo,'group:mlo-2019-07-conservative','MLOSouth/MLOSouth1 co-grouped conservatively: consecutive dates and same camera; physical incident identity unconfirmed.');
const cell=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
document.getElementById('export').onclick=()=>{
 const text=[columns.map(cell).join(','),...rows.map(r=>columns.map(k=>cell(r[k])).join(','))].join('\r\n')+'\r\n';
 const url=URL.createObjectURL(new Blob([text],{type:'text/csv;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download='figlib.event_map.reviewed.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);dirty=false;
 document.getElementById('message').textContent='CSV export requested. Keep the download to preserve your work.';
};
function parseCSV(text){
 text=text.replace(/^\uFEFF/,'');let out=[],row=[],value='',quoted=false;
 for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){value+='"';i++;}else quoted=!quoted;}
 else if(c===','&&!quoted){row.push(value);value='';}
 else if((c==='\n'||c==='\r')&&!quoted){if(c==='\r'&&text[i+1]==='\n')i++;row.push(value);out.push(row);row=[];value='';}
 else value+=c;}
 if(quoted)throw Error('Unclosed CSV quote');if(row.length||value){row.push(value);out.push(row);}return out;
}
document.getElementById('load').onchange=async e=>{
 try{const f=e.target.files[0];if(!f)return;if(dirty&&!confirm('Replace current unsaved edits with this CSV?'))return;
 const parsed=parseCSV(await f.text());if(JSON.stringify(parsed[0])!==JSON.stringify(columns))throw Error('Unexpected CSV header');
 const imported=new Map();for(const values of parsed.slice(1)){if(values.length!==5)throw Error('Malformed CSV row');const r=Object.fromEntries(columns.map((k,i)=>[k,values[i]]));if(imported.has(r.sequence_id))throw Error('Duplicate sequence');if(!['0','1'].includes(r.reviewed))throw Error('Review flag must be 0 or 1');imported.set(r.sequence_id,r);}
 if(imported.size!==rows.length||rows.some(r=>!imported.has(r.sequence_id)||imported.get(r.sequence_id).source!==r.source))throw Error('CSV does not match this event map');
 rows=rows.map(r=>({...r,...imported.get(r.sequence_id)}));dirty=false;render();document.getElementById('message').textContent='Loaded saved review CSV.';
 }catch(err){document.getElementById('message').textContent=String(err);}finally{e.target.value='';}
};
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
render();
</script></html>'''


def build(project):
    map_path = project / "manifests/figlib.event_map.csv"
    manifest = project / "manifests/figlib.jsonl"
    mapped = read_map(map_path)
    grouped = {r["sequence_id"]: [] for r in mapped}
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["sequence_id"] not in grouped:
                raise ValueError(f"Manifest sequence missing from map: {row['sequence_id']}")
            grouped[row["sequence_id"]].append(row)
    cards, errors = [], 0
    for index, row in enumerate(mapped, 1):
        sid = row["sequence_id"]
        frames = grouped[sid]
        if not frames:
            raise ValueError(f"Map sequence missing from manifest: {sid}")
        card = dict(row, frame_count=len(frames), frames=[],
                    flags=sorted({flag for r in frames for flag in r.get("quality_flags", [])}),
                    archive="https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/" + quote(sid) + "/index.html")
        for label, frame in selected_frames(frames):
            item = {"label": label, "name": Path(frame["image_path"]).name,
                    "minutes": frame.get("minutes_since_visible_plume", "unknown")}
            try:
                item["uri"] = thumbnail(frame)
            except (OSError, ValueError) as exc:
                item["error"] = f"Image could not be read: {exc}"
                errors += 1
            card["frames"].append(item)
        cards.append(card)
        if index % 10 == 0 or index == len(mapped):
            print(f"Review page: {index}/{len(mapped)} sequences", flush=True)
    data = json.dumps({"rows": cards, "holy": HOLY, "mlo": MLO,
                       "map_sha256": hashlib.sha256(map_path.read_bytes()).hexdigest()},
                      ensure_ascii=True).replace("<", "\\u003c")
    out = project / "reports/event_review.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(f"Created: {out} ({out.stat().st_size / 2**20:.1f} MiB)")
    print(f"Unreadable preview images: {errors}. Source map and manifest were not modified.")
    print("Download/open this HTML in a browser. Export CSV regularly to save review progress.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--install", type=Path, metavar="REVIEWED_CSV")
    args = parser.parse_args()
    project = args.project_dir.resolve()
    try:
        if args.install:
            install(project, args.install.resolve())
        else:
            build(project)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
