import test from 'node:test';
import assert from 'node:assert/strict';
import {staticFeatures,frameFeatures,mlp,resample,matchTemplates,validatePersonal,Stability} from '../public/recognition.js';
import fs from 'node:fs';
const model=JSON.parse(fs.readFileSync(new URL('../public/models/asl.json',import.meta.url)));
const hand=Array.from({length:21},(_,i)=>({x:.4+i*.015,y:.7-i*.02,z:i*.003}));
test('features translation and scale invariant',()=>{const a=staticFeatures(hand),b=staticFeatures(hand.map(p=>({x:p.x*2+.1,y:p.y*2-.2,z:p.z*2})));assert.equal(a.length,63);a.forEach((v,i)=>assert.ok(Math.abs(v-b[i])<1e-9));assert.equal(staticFeatures([]),null);assert.equal(staticFeatures(Array(21).fill({x:0,y:0,z:0})),null);});
test('trained ASL network dimensions and bounded confidence',()=>{assert.equal(model.labels.length,24);assert.ok(!model.labels.includes('J'));assert.ok(!model.labels.includes('Z'));const r=mlp(model,staticFeatures(hand));assert.ok(r===null||(model.labels.includes(r.label)&&r.score>=.85&&r.score<=1));});
test('two-hand feature dimensions, no-hand abstention',()=>{assert.equal(frameFeatures([hand]).length,132);assert.equal(frameFeatures([hand,hand]).length,132);assert.equal(frameFeatures([]).length,132);assert.equal(matchTemplates(Array(12).fill(frameFeatures([])),[]),null);});
test('template exact match and ambiguity rejected',()=>{const f=resample(Array(12).fill(frameFeatures([hand])));assert.equal(matchTemplates(f,[{label:'hello',frames:f}]).label,'hello');assert.equal(matchTemplates(f,[{label:'hello',frames:f},{label:'water',frames:f}]),null);});
test('personal records length and finite bounds validated',()=>{const sample={lang:'ISL',label:'hello',frames:Array(12).fill(frameFeatures([hand]))};assert.ok(validatePersonal([sample]));assert.ok(!validatePersonal([{...sample,label:'x'.repeat(41)}]));assert.ok(!validatePersonal([{...sample,frames:[[Infinity]]}]));});
test('stability emits once, resets after absence',()=>{const s=new Stability(),c={label:'A'};assert.equal(s.update(c),null);assert.equal(s.update(c),null);assert.equal(s.update(c),c);assert.equal(s.update(c),null);s.update(null);s.update(null);s.update(null);s.update(c);s.update(c);assert.equal(s.update(c),c);});
test('ISL model is a distinct seven-class research model',()=>{
  const model=JSON.parse(fs.readFileSync(new URL('../public/models/isl.json',import.meta.url)));
  assert.equal(model.language,'ISL');assert.equal(model.labels.length,7);
  assert.ok(model.templates.every(t=>t.frames.length===12&&t.frames.every(f=>f.length===132&&f.every(Number.isFinite))));
  assert.ok(model.evaluation.correct<=model.evaluation.testClips);
  const predictions=model.templates.map(own=>({own,result:matchTemplates(own.frames,model.templates,model.threshold,model.margin)}));assert.ok(predictions.some(x=>x.result));assert.ok(predictions.every(x=>!x.result||x.result.label===x.own.label));
});
