"""Train a compact temporal ISL model from OpenCV-extracted clips.

Clip-level splits use contiguous blocks by sorted source filename; identities
are unavailable, so this is NOT signer-independent. No raw video nor per-clip
landmark sequences are written to the shipped model.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
ROOT=Path(__file__).resolve().parents[1]
RNG=np.random.default_rng(42)
def feature(seq):
    seq=np.asarray(seq,dtype=np.float32)
    # Six evenly spaced poses plus trajectory summaries (per-feature mean and std).
    indices=np.floor(np.linspace(0,len(seq)-1,6)+.5).astype(int)
    return np.concatenate((seq[indices].reshape(-1),seq.mean(axis=0),seq.std(axis=0)))
def augment(seq):
    a=np.array(seq,np.float32).copy()
    # Variations in camera framing and timings, preserving hand shapes.
    for hand in [0,66]:
        mask=a[:,hand]>.5
        a[mask,hand+1:hand+3]+=RNG.normal(0,.035,size=(1,2))
        a[mask,hand+3:hand+66]+=RNG.normal(0,.012,size=(mask.sum(),63))
    idx=np.clip(np.arange(12)+RNG.integers(-1,2,12),0,11)
    return a[idx]
def prob(W,B,x,Q=None):
    v=np.asarray(x,np.float32)
    for i,(w,b) in enumerate(zip(W,B)):
        v=v@w+b
        if i<len(W)-1:v=np.maximum(v,0)
    e=np.exp(v-v.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def encode_quant(w):
    scale=max(float(np.abs(w).max())/127.,1.e-9)
    q=np.clip(np.round(w/scale),-127,127).astype(np.int8)
    return q,scale
def score(p,y,threshold,margin):
    idx=np.argsort(p,axis=1);chosen=idx[:,-1];best=p[np.arange(len(y)),chosen];second=p[np.arange(len(y)),idx[:,-2]]
    ok=(best>=threshold)&(best-second>=margin)
    return {'count':len(y),'forced_correct':int((chosen==y).sum()),'accepted':int(ok.sum()),'accepted_correct':int((ok&(chosen==y)).sum())}
def train(rows,degraded_rows,out,report):
    groups=defaultdict(list)
    for r in rows:
        if r['tracked_frames']>=6 and np.isfinite(np.asarray(r['features'])).all():groups[r['label']].append(r)
    labels=sorted(groups);classes={x:i for i,x in enumerate(labels)}
    tr=[];va=[];te=[]
    for label,g in sorted(groups.items()):
        g=sorted(g,key=lambda r:r['file']);n=len(g)
        if n<8:raise ValueError(f"not enough detected clips for {label}: {n}")
        nt=max(2,n//5);nv=max(2,n//5)
        tr+=g[:-nt-nv];va+=g[-nt-nv:-nt];te+=g[-nt:]
    X=[];Y=[]
    for r in tr:
        s=np.array(r['features']);X.append(feature(s));Y.append(classes[r['label']])
        for _ in range(7):X.append(feature(augment(s)));Y.append(classes[r['label']])
    X=np.array(X,np.float32);Y=np.array(Y);V=np.array([feature(r['features']) for r in va]);VY=np.array([classes[r['label']] for r in va]);T=np.array([feature(r['features']) for r in te]);TY=np.array([classes[r['label']] for r in te])
    scaler=StandardScaler().fit(X);XS=scaler.transform(X)
    candidates=[]
    for name,m in [('logistic',LogisticRegression(C=.1,max_iter=300,random_state=42)),('mlp32',MLPClassifier(hidden_layer_sizes=(32,),max_iter=120,random_state=42,early_stopping=False,alpha=.015))]:
        m.fit(XS,Y)
        if name=='logistic':W=[m.coef_.T];B=[m.intercept_]
        else:W=list(m.coefs_);B=list(m.intercepts_)
        W0=W[0].copy()/scaler.scale_[:,None];B[0]=B[0]-scaler.mean_@W0;W[0]=W0
        qscales=[encode_quant(w) for w in W];qw=[q.astype(np.float32)*s for q,s in qscales]
        p=prob(qw,B,V);acc=accuracy_score(VY,p.argmax(axis=1))
        candidates.append((acc,name,qscales,B,p))
    acc,name,qscales,B,pv=max(candidates,key=lambda x:(x[0],x[1]=='logistic'))
    choices=[]
    for threshold in [.55,.65,.75,.85,.90,.95]:
        for margin in [.10,.20,.30,.40,.50]:
            s=score(pv,VY,threshold,margin)
            if s['accepted'] and s['accepted_correct']/s['accepted']>=.95:choices.append((s['accepted'],s['accepted_correct'],threshold,margin))
    threshold,margin=(max(choices)[2:] if choices else (.95,.50))
    qw=[q.astype(np.float32)*s for q,s in qscales]
    report_data={'labels':labels,'model_choice':name,'train_clips':len(tr),'validation_clips':len(va),'test_clips':len(te),'detected_clip_count':sum(len(g) for g in groups.values()),'source_clips':len(rows),'validation_models':{n:round(float(a),4) for a,n,*_ in candidates},'validation':score(pv,VY,threshold,margin),'test':score(prob(qw,B,T),TY,threshold,margin),'threshold':threshold,'margin':margin,'split':'sorted contiguous clip blocks per label; no signer IDs; validation selected model and gates; test untouched'}
    pred=prob(qw,B,T)
    report_data['per_class']={l:score(pred[TY==classes[l]],TY[TY==classes[l]],threshold,margin) for l in labels}
    # Exact same held-out filenames for degraded-camera comparison, when available.
    test_names={r['file'] for r in te};d=[r for r in degraded_rows if r['file'] in test_names]
    if d:
        valid=[r for r in d if r['tracked_frames']>=6]
        if valid:report_data['degraded_test']={'total_clips':len(d),'tracked_clips':len(valid),**score(prob(qw,B,np.array([feature(r['features']) for r in valid])),np.array([classes[r['label']] for r in valid]),threshold,margin)}
    old=json.loads((ROOT/'public/models/isl.json').read_text())
    if old.get('kind')=='temporal-template':
        old_templates=[(t['label'],np.array(t['frames'])) for t in old['templates']]
        old_pred=[]
        for r in te:
            a=np.array(r['features']);ranks=sorted((float(np.mean((a-b)**2)),l) for l,b in old_templates)
            old_pred.append(ranks[0][1])
        report_data['old_comparison_not_independent']=int(sum(x==r['label'] for x,r in zip(old_pred,te)))
    result={'version':2,'language':'ISL','kind':'temporal-quantized-mlp','labels':labels,'weights':[q.tolist() for q,s in qscales],'scales':[s for q,s in qscales],'biases':[np.round(b,6).tolist() for b in B],'threshold':threshold,'margin':margin,'source':'INCLUDE CC-BY-4.0 subset; DOI 10.1145/3394171.3413528','license':'CC-BY-4.0','evaluation':report_data}
    Path(out).write_text(json.dumps(result,separators=(',',':')));Path(report).write_text(json.dumps(report_data,indent=2)+'\n')
    print(json.dumps(report_data,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('features');p.add_argument('--degraded');p.add_argument('--out',required=True);p.add_argument('--report',required=True);a=p.parse_args();train(json.loads(Path(a.features).read_text()),json.loads(Path(a.degraded).read_text()) if a.degraded else [],a.out,a.report)
