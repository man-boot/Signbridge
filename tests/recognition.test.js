import test from 'node:test';
import assert from 'node:assert/strict';
import {staticFeatures,frameFeatures,mlp,modelScores,temporalFeatures,temporalMlp,captureConsensus,resample,matchTemplates,validatePersonal,Stability,TemporalConsensus} from '../public/recognition.js';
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

test('temporal consensus rejects disagreement and requires three fresh evaluations',()=>{const c=new TemporalConsensus(3),a={label:'hello',score:.95},b={label:'friend',score:.96};assert.equal(c.update([a,b]),null);assert.equal(c.update([a,a,b]),null);assert.equal(c.update([a]),null);assert.equal(c.update([a,a]),a);assert.equal(c.update([]),null);assert.equal(c.update([a]),null);});

test('plausibility gate rejects far out-of-distribution static points',()=>{const m={weights:[[[4,-4],[0,0]]],biases:[[0,0]],scales:[.5],labels:['A','B'],threshold:.5,margin:0,plausibility:{centroids:[[[0,0]],[[0,0]]],radii:[.0001,.0001],scale:127}};assert.equal(mlp(m,[1,0]),null);});

test('capture rejects inadequate frames and no-hands rather than guessing',()=>{const m=JSON.parse(fs.readFileSync(new URL('../public/models/isl.json',import.meta.url)));assert.equal(captureConsensus(m,Array(6).fill(frameFeatures([hand]))),null);assert.equal(captureConsensus(m,Array(12).fill(frameFeatures([]))),null);});
