// Run with Node.js: node scripts/test_review_data.cjs
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),assert=require('node:assert/strict');
const html=fs.readFileSync(path.join(__dirname,'../viewer/index.html'),'utf8');
const scripts=[...html.matchAll(/<script>\s*([\s\S]*?)<\/script>/g)].map(match=>match[1]);
for(const code of scripts)new vm.Script(code);
const R=vm.runInNewContext(scripts[0]+'; ReviewData');
const seq={name:'camera',seed:{filename:'seed.jpg',minutes:40},frames:[
  {filename:'early.jpg',minutes:2,accepted:true},
  {filename:'boundary.jpg',minutes:5,accepted:true},
  {filename:'rejected.jpg',minutes:1,accepted:false}]};
const known=R.catalog([seq]);
const record=R.make(seq,seq.frames[0],'too small');
const jsonl=R.serialize({[record.image_id]:record});
assert.equal(JSON.stringify(R.parse(jsonl,known)[record.image_id]),JSON.stringify(record));
assert.throws(()=>R.parse('{bad}',known));
assert.throws(()=>R.parse(JSON.stringify({...record,review:'wrong'}),known));
assert.throws(()=>R.parse(JSON.stringify({...record,seed_frame_time_minutes:30}),known));
assert.throws(()=>R.parse(JSON.stringify(R.make(seq,seq.frames[2],'correct')),known));
const changed=R.make(seq,seq.frames[0],'correct');
const deduplicated=R.parse(jsonl+JSON.stringify(changed)+'\n',known);
assert.equal(Object.keys(deduplicated).length,1);
assert.equal(deduplicated[record.image_id].review,'correct');
assert.equal(R.candidates([seq],{},'all',false).length,2);
assert.equal(R.candidates([seq],{},'all',true).length,1);
assert.equal(R.candidates([seq],deduplicated,'unreviewed',true).length,0);
assert.equal(R.candidates([seq],deduplicated,'reviewed',true)[0].frame.minutes,2);
console.log('Passed: script syntax, JSONL round-trip, duplicate updates, malformed JSON and invalid label/time/frame rejection.');
