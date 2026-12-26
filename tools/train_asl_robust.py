"""Retrain ASL with independently collected browser-landmark data + augmentation."""
import argparse,io,json,re,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
RNG=np.random.default_rng(42)
LETTERS=[c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' if c not in 'JZ']

def norm(a):
    a=np.asarray(a,np.float32).reshape(21,3).copy();a-=a[0];s=np.linalg.norm(a,axis=1).max()
    return (a/max(s,1e-6)).reshape(-1)
def augment(a):
    a=np.asarray(a,np.float32).reshape(21,3).copy();a-=a[0]
    if RNG.random()<.5:a[:,0]*=-1
    a[:,0]*=RNG.uniform(.75,1.3);a[:,1]*=RNG.uniform(.85,1.15);a[:,2]*=RNG.uniform(.8,1.2)
    theta=RNG.uniform(-.17,.17);c,s=np.cos(theta),np.sin(theta)
    a[:,:2]=a[:,:2]@np.array([[c,-s],[s,c]],np.float32)
    a+=RNG.normal(0,.007*np.linalg.norm(a,axis=1).max(),a.shape)
    return norm(a)
def load(source1,source2):
    g=defaultdict(list);h=defaultdict(list)
    with zipfile.ZipFile(source1) as z:
        for f in z.namelist():
            m=re.fullmatch(r'landmarks/([A-Z])/frame_(\d+)\.npy',f)
            if not m or m[1] not in LETTERS:continue
            x=np.load(io.BytesIO(z.read(f)),allow_pickle=False).reshape(21,3)
            if np.isfinite(x).all():g[m[1]].append((int(m[2]),x))
    for label in LETTERS:
        for p in sorted((Path(source2)/label).glob('*.json')):
            try:a=np.array([[q['x'],q['y'],q['z']] for q in json.loads(p.read_text())],np.float32)
            except (ValueError,TypeError,KeyError):continue
            if a.shape==(21,3) and np.isfinite(a).all():h[label].append((p.name,a))
    return g,h
def quant(w):
    s=max(float(np.abs(w).max())/127.,1e-9);return np.round(w/s).clip(-127,127).astype(np.int8),s
def predict(W,B,x):
    v=x
    for i,(w,b) in enumerate(zip(W,B)):
        v=v@w+b
        if i<len(W)-1:v=np.maximum(v,0)
    e=np.exp(v-v.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def metrics(p,y,threshold,margin):
    order=np.argsort(p,axis=1);best=order[:,-1];s=p[np.arange(len(y)),best];second=p[np.arange(len(y)),order[:,-2]]
    accepted=(s>=threshold)&(s-second>=margin)
    return {'count':len(y),'forced_correct':int((best==y).sum()),'accepted':int(accepted.sum()),'accepted_correct':int((accepted&(best==y)).sum())}

def train(zipfile_path,aslnow,out,report):
    g,h=load(zipfile_path,aslnow);X=[];Y=[];old_test=[];old_labels=[];now_test=[];now_labels=[];V=[];VY=[]
    for i,label in enumerate(LETTERS):
        gg=sorted(g[label],key=lambda x:x[0]);hh=sorted(h[label],key=lambda x:x[0])
        if len(hh)<12 or len(gg)<30:raise ValueError(f'not enough samples {label} {len(gg)} {len(hh)}')
        # Keep last 20% originals and ASLNow held-out UUIDs, separate validation.
        o=int(.8*len(gg));n0=int(.65*len(hh));n1=int(.8*len(hh))
        train_old=[x for _,x in gg[:o]];train_new=[x for _,x in hh[:n0]]
        for x in train_old[::2]:
            X.append(norm(x));Y.append(i);X.append(augment(x));Y.append(i)
        for x in train_new:
            X.append(norm(x));Y.append(i)
            for _ in range(7):X.append(augment(x));Y.append(i)
        for _,x in gg[o:]:old_test.append(norm(x));old_labels.append(i)
        for _,x in hh[n0:n1]:V.append(norm(x));VY.append(i)
        for _,x in hh[n1:]:now_test.append(norm(x));now_labels.append(i)
    X=np.asarray(X,np.float32);Y=np.asarray(Y);V=np.asarray(V,np.float32);VY=np.asarray(VY)
    scaler=StandardScaler().fit(X);m=MLPClassifier(hidden_layer_sizes=(64,32),max_iter=130,alpha=.005,random_state=42,early_stopping=False)
    m.fit(scaler.transform(X),Y)
    W=list(m.coefs_);B=list(m.intercepts_);W0=W[0]/scaler.scale_[:,None];B[0]=B[0]-scaler.mean_@W0;W[0]=W0
    qs=[quant(w) for w in W];qW=[q.astype(np.float32)*s for q,s in qs];pv=predict(qW,B,V)
    candidates=[]
    for th in [.75,.80,.85,.90,.95,.98]:
        for ma in [.25,.35,.45,.55]:
            r=metrics(pv,VY,th,ma)
            if r['accepted'] and r['accepted_correct']/r['accepted']>=.95:candidates.append((r['accepted'],r['accepted_correct'],th,ma))
    th,ma=max(candidates)[2:] if candidates else (.98,.55)
    pt=predict(qW,B,np.asarray(now_test));oldp=predict(qW,B,np.asarray(old_test))
    result={'source1':'https://www.kaggle.com/datasets/borisgraudt/asl-alphabet-hand-landmarks (CC0)','source2':'https://huggingface.co/datasets/sid220/asl-now-fingerspelling (MIT)','split':'CC0 contiguous frame holdout; ASLNow UUID file holdout with validation; signer IDs unavailable','train_augmented_samples':len(X),'validation':metrics(pv,VY,th,ma),'asl_now_test':metrics(pt,np.asarray(now_labels),th,ma),'original_test':metrics(oldp,np.asarray(old_labels),th,ma),'threshold':th,'margin':ma}
    model={'version':2,'language':'ASL','kind':'mlp-static','labels':LETTERS,'weights':[q.tolist() for q,s in qs],'scales':[s for q,s in qs],'biases':[np.round(b,6).tolist() for b in B],'threshold':th,'margin':ma,'evaluation':result,'source':result['source1']+'; '+result['source2'],'license':'CC0/MIT source material; Apache-2.0 app code'}
    Path(out).write_text(json.dumps(model,separators=(',',':')));Path(report).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('zip');p.add_argument('asl_now');p.add_argument('--out',required=True);p.add_argument('--report',required=True);a=p.parse_args();train(a.zip,a.asl_now,a.out,a.report)
