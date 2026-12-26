import test from 'node:test';
import assert from 'node:assert/strict';
import {staticFeatures,frameFeatures,mlp,modelScores,temporalFeatures,temporalMlp,captureConsensus,resample,matchTemplates,validatePersonal,Stability,LiveSegments,RecognitionSession,recognizeIsl} from '../public/recognition.js';
import fs from 'node:fs';
const model=JSON.parse(fs.readFileSync(new URL('../public/models/asl.json',import.meta.url)));
const hand=Array.from({length:21},(_,i)=>({x:.4+i*.015,y:.7-i*.02,z:i*.003}));
test('features translation and scale invariant',()=>{const a=staticFeatures(hand),b=staticFeatures(hand.map(p=>({x:p.x*2+.1,y:p.y*2-.2,z:p.z*2})));assert.equal(a.length,63);a.forEach((v,i)=>assert.ok(Math.abs(v-b[i])<1e-9));assert.equal(staticFeatures([]),null);assert.equal(staticFeatures(Array(21).fill({x:0,y:0,z:0})),null);});
test('trained ASL network dimensions and bounded confidence',()=>{assert.equal(model.labels.length,24);assert.ok(!model.labels.includes('J'));assert.ok(!model.labels.includes('Z'));const r=mlp(model,staticFeatures(hand));assert.ok(r===null||(model.labels.includes(r.label)&&r.score>=model.threshold&&r.score<=1));});
test('two-hand feature dimensions, no-hand abstention',()=>{assert.equal(frameFeatures([hand]).length,132);assert.equal(frameFeatures([hand,hand]).length,132);assert.equal(frameFeatures([]).length,132);assert.equal(matchTemplates(Array(12).fill(frameFeatures([])),[]),null);});
test('template exact match and ambiguity rejected',()=>{const f=resample(Array(12).fill(frameFeatures([hand])));assert.equal(matchTemplates(f,[{label:'hello',frames:f}]).label,'hello');assert.equal(matchTemplates(f,[{label:'hello',frames:f},{label:'water',frames:f}]),null);});
test('personal records length and finite bounds validated',()=>{const sample={lang:'ISL',label:'hello',frames:Array(12).fill(frameFeatures([hand]))};assert.ok(validatePersonal([sample]));assert.ok(!validatePersonal([{...sample,label:'x'.repeat(41)}]));assert.ok(!validatePersonal([{...sample,frames:[[Infinity]]}]));});
test('stability emits once, resets after absence',()=>{const s=new Stability(),c={label:'A'};assert.equal(s.update(c),null);assert.equal(s.update(c),null);assert.equal(s.update(c),c);assert.equal(s.update(c),null);s.update(null);s.update(null);s.update(null);s.update(c);s.update(c);assert.equal(s.update(c),c);});
test('ISL model is a distinct seven-class research model',()=>{
  const model=JSON.parse(fs.readFileSync(new URL('../public/models/isl.json',import.meta.url)));
  assert.equal(model.language,'ISL');assert.equal(model.labels.length,7);
  assert.equal(model.kind,'temporal-quantized-mlp');assert.equal(model.weights[0].length,1056);assert.equal(model.weights.length,model.scales.length);assert.ok(model.evaluation.test.forced_correct<=model.evaluation.test.count);const f=Array(12).fill(frameFeatures([hand]));const x=temporalFeatures(f);assert.equal(x.length,1056);const ranks=modelScores(model,x);assert.equal(ranks.length,7);assert.ok(Math.abs(ranks.reduce((a,b)=>a+b.score,0)-1)<1e-9);assert.equal(temporalMlp(model,Array(12).fill(frameFeatures([]))),null);
});

test('quantized dense inference applies per-layer scale and stable softmax',()=>{const m={weights:[[[4,-4],[-2,2]]],biases:[[0,0]],scales:[.5],labels:['A','B'],threshold:.5,margin:0};const r=modelScores(m,[1,0]);assert.equal(r[0].label,'A');assert.ok(Math.abs(r[0].score-1/(1+Math.exp(-4)))<1e-9);});


test('plausibility gate rejects far out-of-distribution static points',()=>{const m={weights:[[[4,-4],[0,0]]],biases:[[0,0]],scales:[.5],labels:['A','B'],threshold:.5,margin:0,plausibility:{centroids:[[[0,0]],[[0,0]]],radii:[.0001,.0001],scale:127}};assert.equal(mlp(m,[1,0]),null);});

test('capture rejects inadequate frames and no-hands rather than guessing',()=>{const m=JSON.parse(fs.readFileSync(new URL('../public/models/isl.json',import.meta.url)));assert.equal(captureConsensus(m,Array(6).fill(frameFeatures([hand]))),null);assert.equal(captureConsensus(m,Array(12).fill(frameFeatures([]))),null);});
const pose=(x=.4)=>{const frame=frameFeatures([hand]);frame[1]=x;return frame;};
const none=frameFeatures([]);
const hello={kind:'word',label:'hello'};
const move=i=>pose(.2+.06*(i%8));

test('ASL holds through uncertain classifications and brief hand loss',()=>{
  const s=new Stability(),y={label:'Y'};
  for(let i=0;i<3;i++)s.update(y,true);
  for(let i=0;i<6;i++)s.update(null,true);
  s.update(null);s.update(null);
  for(let i=0;i<8;i++)assert.equal(s.update(y,true),null);
  for(let i=0;i<3;i++)s.update(null);
  s.update(y);s.update(y);assert.equal(s.update(y),y);
});

test('no hands and fleeting detections never produce a live clip',()=>{
  const s=new LiveSegments();
  for(let i=0;i<40;i++)assert.equal(s.update(none,i*100),null);
  for(let i=0;i<6;i++)assert.equal(s.update(move(i),4000+i*100),null);
  assert.equal(s.update(none,4800),null);
  assert.equal(s.update(none,5000),null);
  assert.equal(s.frames.length,0);
});

test('brief dropout bridges, sustained absence closes once and allows a repeat',()=>{
  const s=new LiveSegments();
  for(let i=0;i<10;i++)assert.equal(s.update(i===4?none:move(i),i*100),null);
  assert.equal(s.update(none,1200),null);
  assert.equal(s.update(none,1300).length,9);
  assert.equal(s.accept(hello),hello);
  assert.equal(s.update(none,1600),null);
  for(let i=0;i<10;i++)s.update(move(i),1800+i*100);
  assert.equal(s.update(none,2800),null);
  assert.equal(s.update(none,3200).length,10);
  assert.equal(s.accept(hello),hello);
});

test('pause cuts once, jitter and a second pause cannot duplicate the same word',()=>{
  const s=new LiveSegments();
  for(let i=0;i<6;i++)s.update(move(i),i*100);
  for(let i=6;i<10;i++)assert.equal(s.update(move(5),i*100),null);
  assert.equal(s.update(move(5),1000).length,11);
  assert.equal(s.accept(hello),hello);
  for(let i=11;i<35;i++)assert.equal(s.update(pose(.5+.002*(i%2)),i*100),null);
  assert.equal(s.frames.length,0);
  for(let i=0;i<10;i++)s.update(move(i),3500+i*100);
  s.update(none,4500);
  assert.ok(s.update(none,4900));
  assert.equal(s.accept(hello),null);
  assert.equal(s.lastLabel,'');
});

test('movement resumes without a camera restart, different word may follow',()=>{
  const s=new LiveSegments();
  for(let i=0;i<=10;i++)s.update(pose(),i*100);
  assert.equal(s.accept(hello),hello);
  for(let i=11;i<=20;i++)s.update(move(i),i*100);
  assert.ok(s.update(move(20),2500));
  const next={label:'school'};
  assert.equal(s.accept(next),next);
});

test('discard stalled and overlong input, bound memory even at high rates',()=>{
  const s=new LiveSegments();
  for(let i=0;i<6;i++)s.update(move(i),100*i);
  s.update(pose(),1800);
  assert.equal(s.frames.length,1);
  for(const step of [25,100]){
    s.reset();
    for(let i=0;i<160;i++){
      assert.equal(s.update(move(i),i*step),null);
      assert.ok(s.frames.length<72);
    }
  }
});

test('recording reset isolates partial ASL, ISL and pending worker frames',()=>{
  const s=new RecognitionSession();
  s.letters.update(hello);s.letters.update(hello);
  for(let i=0;i<6;i++)s.words.update(move(i),100*i);
  s.personalAsl(pose(),500,[]);
  s.reset(600);
  assert.equal(s.allows(700,true),false);
  s.reset(1900);
  assert.equal(s.allows(1899,false),false);
  assert.equal(s.allows(1901,false),true);
  assert.equal(s.letters.update(hello),null);
  assert.equal(s.frames.length,0);
  assert.equal(s.words.update(pose(),1901),null);
  assert.equal(s.words.frames.length,1);
});

test('live classifier rejects no hands, static poses, uncertain and conflicting views',()=>{
  // Tiny deterministic classifier isolates the boundary policy from recognition accuracy.
  const mock={labels:['hello','friend'],weights:[Array.from({length:1056},()=>[0,0])],
    biases:[[6,0]],threshold:.9,margin:.5};
  const clip=Array.from({length:10},(_,i)=>move(i));
  assert.equal(recognizeIsl(mock,clip,[],true).label,'hello');
  for(const f of [none,pose()])assert.equal(recognizeIsl(mock,Array(12).fill(f),[],true),null);
  mock.biases=[[2.5,0]];
  assert.equal(recognizeIsl(mock,clip,[],true),null);
  mock.weights[0][1]=[200,0];mock.biases=[[-46,0]];
  assert.equal(recognizeIsl(mock,clip,[],true),null);
});

test('personal ISL templates remain available, with no result on ambiguous matches',()=>{
  const clip=Array.from({length:10},(_,i)=>move(i));
  const sample={label:'water',frames:resample(clip)};
  assert.equal(recognizeIsl(null,clip,[sample],true).label,'water');
  assert.equal(recognizeIsl(null,clip,[sample,{...sample,label:'school'}],true),null);
});
