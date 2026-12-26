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
export function mlp(model,x){
  if(!x)return null;
  let v=x; for(let layer=0;layer<model.weights.length;layer++){const W=model.weights[layer],b=model.biases[layer];const next=b.slice();for(let i=0;i<v.length;i++){const w=W[i];for(let j=0;j<next.length;j++)next[j]+=v[i]*w[j];}v=layer===model.weights.length-1?next:next.map(n=>Math.max(0,n));}
  const max=Math.max(...v),e=v.map(n=>Math.exp(n-max)),sum=e.reduce((a,b)=>a+b,0);
  const ranks=e.map((n,i)=>({label:model.labels[i],score:n/sum})).sort((a,b)=>b.score-a.score);
  const [a,b]=ranks;
  return a.score>=model.threshold&&a.score-b.score>=model.margin?{...a,kind:'letter'}:null;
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
