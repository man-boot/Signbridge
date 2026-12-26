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
  update(candidate){if(!candidate){this.count=0;this.last='';if(++this.absent>=3)this.lastEmission='';return null;}this.absent=0;if(candidate.label!==this.last){this.last=candidate.label;this.count=1;}else this.count++;if(this.count>=3&&this.lastEmission!==candidate.label){this.lastEmission=candidate.label;return candidate;}return null;}
}

// A word must survive multiple independent evaluations; windows that disagree
// never select the one with the most flattering probability.
export class TemporalConsensus {
  constructor(required=3){this.required=required;this.reset();}
  reset(){this.label='';this.count=0;this.last=null;}
  update(candidates){
    const valid=candidates.filter(Boolean);if(!valid.length){this.reset();return null;}
    const counts=new Map();for(const c of valid)counts.set(c.label,(counts.get(c.label)||0)+1);
    const ranked=[...counts].sort((a,b)=>b[1]-a[1]);const [label,n]=ranked[0];
    if(ranked.length>1&&n<=valid.length/2){this.reset();return null;}
    if(this.label!==label){this.label=label;this.count=1;}else this.count++;
    this.last=valid.filter(c=>c.label===label).sort((a,b)=>b.score-a.score)[0];
    return this.count>=this.required?this.last:null;
  }
}
