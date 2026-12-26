// Shared feature encoding and compact inference; no network calls or DOM.
export function staticFeatures(hand) {
  if (hand?.length !== 21) return null;
  const v=hand.map(p=>[p.x-hand[0].x,p.y-hand[0].y,p.z-hand[0].z]);
  const scale=Math.max(.00001,...v.map(p=>Math.hypot(...p)));
  if(scale<.025||v.flat().some(n=>!Number.isFinite(n)))return null;
  return v.flat().map(n=>n/scale);
}
export function frameFeatures(hands) {
  const out=[]; for(const h of [...hands].sort((a,b)=>a[0].x-b[0].x).slice(0,2)){
    const rel=h.map(p=>[p.x-h[0].x,p.y-h[0].y,p.z-h[0].z]),scale=Math.max(.035,...rel.map(p=>Math.hypot(...p)));
    out.push(1,h[0].x*.8,h[0].y*.8,...rel.flat().map(x=>x/scale*.5));
  }
  while(out.length<132)out.push(0);return out;
}
export function modelScores(model,x){
  if(!x||!Array.isArray(model.weights)||x.length!==model.weights[0]?.length)return null;
  let v=x;
  for(let layer=0;layer<model.weights.length;layer++){
    const W=model.weights[layer],b=model.biases[layer],scale=model.scales?.[layer]??1;const next=b.slice();
    for(let i=0;i<v.length;i++){const value=v[i]*scale,w=W[i];for(let j=0;j<next.length;j++)next[j]+=value*w[j];}
    v=layer===model.weights.length-1?next:next.map(n=>Math.max(0,n));
  }
  const max=Math.max(...v),e=v.map(n=>Math.exp(n-max)),sum=e.reduce((a,b)=>a+b,0);
  if(!Number.isFinite(sum)||sum<=0)return null;
  return e.map((n,i)=>({label:model.labels[i],score:n/sum})).sort((a,b)=>b.score-a.score);
}
export function classify(model,x,kind='letter'){
  const ranks=modelScores(model,x);
  if(!ranks||ranks.length<2)return null;
  const [a,b]=ranks;if(a.score<model.threshold||a.score-b.score<model.margin)return null;
  const gate=model.plausibility;if(gate){const k=model.labels.indexOf(a.label),centroids=gate.centroids[k];let nearest=Infinity;for(const center of centroids){let d=0;for(let i=0;i<x.length;i++){const delta=x[i]-center[i]/gate.scale;d+=delta*delta;}nearest=Math.min(nearest,d/x.length);}if(nearest>gate.radii[k])return null;}
  return {...a,kind};
}
export function mlp(model,x){return classify(model,x,'letter');}
export function temporalFeatures(frames){
  if(frames.length<5)return null;
  const seq=resample(frames,12);if(!seq||seq.filter(f=>f[0]===1).length<6)return null;
  const chosen=resample(seq,6),mean=new Array(132).fill(0),std=new Array(132).fill(0);
  for(const f of seq)for(let i=0;i<132;i++)mean[i]+=f[i]/seq.length;
  for(const f of seq)for(let i=0;i<132;i++){const d=f[i]-mean[i];std[i]+=d*d/seq.length;}
  return [...chosen.flat(),...mean,...std.map(Math.sqrt)];
}
export function temporalMlp(model,frames){return classify(model,temporalFeatures(frames),'word');}
// Isolated captures can start/end a little early or late. Require agreement on
// two out of three slightly shifted views, and abstain on any confident conflict.
export function captureConsensus(model,frames){
  if(frames.length<7)return null;
  const shift=Math.max(1,Math.floor(frames.length*.08));
  const views=[frames,frames.slice(shift),frames.slice(0,-shift)];
  const accepted=views.map(f=>temporalMlp(model,f)).filter(Boolean);
  if(accepted.length<2||new Set(accepted.map(v=>v.label)).size!==1)return null;
  return accepted.sort((a,b)=>a.score-b.score)[0];
}

export function resample(frames,n=12){if(frames.length<3)return null;return Array.from({length:n},(_,i)=>frames[Math.round(i*(frames.length-1)/(n-1))]);}
export function distance(a,b){let sum=0,count=0;for(let i=0;i<a.length;i++)for(let j=0;j<a[i].length;j++){const d=a[i][j]-b[i][j];sum+=d*d;count++;}return sum/count;}
export function matchTemplates(frames,templates,threshold=.035,margin=.002){
  const a=resample(frames);if(!a||a.filter(x=>x[0]===1).length<6)return null;
  const best=new Map();
  for(const t of templates){if(t.frames.length!==12)continue;const d=distance(a,t.frames);if(!best.has(t.label)||d<best.get(t.label))best.set(t.label,d);}
  const rank=[...best].sort((a,b)=>a[1]-b[1]);if(!rank.length)return null;const [label,d]=rank[0],next=rank[1]?.[1]??Infinity;
  return d<=threshold&&next-d>=margin?{label,score:Math.max(0,1-d/threshold),kind:'word',distance:d}:null;
}
export function validatePersonal(data){
  return Array.isArray(data)&&data.length<=160&&data.every(t=>t&&['ISL','ASL'].includes(t.lang)&&typeof t.label==='string'&&t.label.length>0&&t.label.length<=40&&Array.isArray(t.frames)&&t.frames.length===12&&t.frames.every(f=>Array.isArray(f)&&f.length===132&&f.every(n=>typeof n==='number'&&Number.isFinite(n)&&Math.abs(n)<=4)));
}
export class Stability {
  constructor(){this.reset();}
  reset(){this.last='';this.count=0;this.lastEmission='';this.absent=0;}
  update(candidate,visible=!!candidate){
    // A low-confidence frame interrupts a streak but isn't a hand release.
    this.absent=visible?0:this.absent+1;
    if(this.absent>=3)this.lastEmission='';
    if(!candidate){this.count=0;this.last='';return null;}
    if(candidate.label!==this.last){this.last=candidate.label;this.count=0;}
    if(++this.count<3||this.lastEmission===candidate.label)return null;
    this.lastEmission=candidate.label;
    return candidate;
  }
}

// Wrist movement is diluted by the 126 shape coordinates in frame distance.
// Track it separately, ignoring a transient change in detected hand count.
function moved(a,b){
  if(!a||a[66]!==b[66])return false;
  for(const offset of a[66]?[0,66]:[0]){
    if(Math.hypot(a[offset+1]-b[offset+1],a[offset+2]-b[offset+2])>=.035)return true;
  }
  return distance([a],[b])>=.022**2;
}

// Only score a complete gesture. A time limit is a discard boundary, never
// evidence that a word ended. Require fresh movement after a settled pose.
export class LiveSegments {
  constructor(){this.reset();}
  reset(){
    this.frames=[];this.previous=null;this.blocked=false;this.moving=0;
    this.missing=0;this.lastSeen=0;this.lastLabel='';
  }
  update(frame,now){
    const visible=frame?.[0]===1;
    if(!visible){
      if(!this.previous)return null;
      if(++this.missing<2||now-this.lastSeen<400)return null;
      const clip=this.finish(),previousLabel=this.lastLabel;
      this.reset();
      if(clip)this.lastLabel=previousLabel;
      return clip;
    }
    if(this.previous&&now-this.lastSeen>750){
      // An inference stall cannot establish a release or join two clips.
      this.frames=[];this.previous=null;this.moving=0;
    }
    const motion=moved(this.previous,frame);
    this.previous=frame;this.lastSeen=now;this.missing=0;
    if(this.blocked){
      this.moving=motion?this.moving+1:0;
      if(this.moving<2)return null;
      this.blocked=false;this.moving=0;
    }
    if(!this.frames.length){this.started=now;this.lastMove=now;}
    if(motion)this.lastMove=now;
    this.frames.push(frame);
    const elapsed=now-this.started;
    if(elapsed>3500||this.frames.length>=72){
      this.frames=[];this.blocked=true;
    }else if(elapsed>=950&&this.frames.length>=7&&now-this.lastMove>=500){
      this.blocked=true;
      return this.finish();
    }
    return null;
  }
  finish(){
    const frames=this.frames;this.frames=[];
    return frames.length>=7&&this.lastSeen-this.started>=650?frames:null;
  }
  accept(result){
    // Until hands leave, another pause in the same word is not a repeat.
    const duplicate=result?.label===this.lastLabel;
    if(!this.previous)this.lastLabel='';
    else if(result)this.lastLabel=result.label;
    return duplicate?null:result;
  }
}

export function recognizeIsl(model,frames,templates=[],live=false){
  const trim=Math.floor(frames.length*.08);
  const clip=frames.slice(trim,frames.length-trim);
  if(clip.length<7)return null;
  if(templates.length){
    const own=matchTemplates(clip,templates,live ? .012 : .025,.003);
    if(own)return own;
  }
  if(!model)return null;
  if(!live)return captureConsensus(model,clip);

  // A static background pose can get high softmax scores in a closed
  // vocabulary. Require movement and unanimous confident timing views.
  let changes=0;
  for(let i=1;i<clip.length;i++)if(moved(clip[i-1],clip[i]))changes++;
  if(changes<2)return null;
  const shift=Math.max(1,Math.floor(clip.length*.1));
  const views=[clip,clip.slice(shift),clip.slice(0,-shift)];
  const votes=views.map(view=>temporalMlp(model,view));
  if(votes.some(v=>!v||v.score<.95||v.label!==votes[0].label))return null;
  return votes.sort((a,b)=>a.score-b.score)[0];
}

// Samples taken while teaching must never enter the live buffers, including
// the last frame of an example and any outstanding worker reply on exit.
export class RecognitionSession {
  constructor(){
    this.letters=new Stability();
    this.words=new LiveSegments();
    this.reset();
  }
  reset(now=0){
    this.letters.reset();this.words.reset();
    this.frames=[];this.lastCheck=0;this.since=now;
  }
  allows(timestamp,teaching){
    return !teaching&&timestamp>=this.since;
  }
  personalAsl(frame,now,templates){
    this.frames.push({t:now,f:frame});
    while(this.frames.length>72||this.frames[0].t<now-2100)this.frames.shift();
    if(now-this.lastCheck<140)return undefined;
    this.lastCheck=now;
    let best=null;
    for(const window of [900,1450,2100]){
      const samples=this.frames.filter(x=>x.t>now-window);
      if(samples.length<5||now-samples[0].t<window*.58)continue;
      const m=matchTemplates(samples.map(x=>x.f),templates,.025,.003);
      if(m&&(!best||m.distance<best.distance))best=m;
    }
    return best;
  }
}
