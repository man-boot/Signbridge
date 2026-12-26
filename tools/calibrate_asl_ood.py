"""Fit a small centroid plausibility gate for static ASL (no raw records shipped)."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from train_asl_robust import load,norm,augment,LETTERS,predict
p=argparse.ArgumentParser();p.add_argument('zip');p.add_argument('asl_now');p.add_argument('--model',required=True);p.add_argument('--out',required=True);a=p.parse_args()
m=json.loads(Path(a.model).read_text())
W=[np.array(w,np.float32)*s for w,s in zip(m['weights'],m['scales'])];B=[np.array(b,np.float32) for b in m['biases']]
g,h=load(a.zip,a.asl_now);centroids=[];radii=[];val=[];vl=[];test=[];tl=[]
for idx,label in enumerate(LETTERS):
    gg=sorted(g[label],key=lambda x:x[0]);hh=sorted(h[label],key=lambda x:x[0]);o=int(.8*len(gg));n0=int(.65*len(hh));n1=int(.8*len(hh))
    rows=[]
    for _,x in gg[:o:3]:
        rows.extend([norm(x),augment(x)])
    for _,x in hh[:n0]:
        rows.extend([norm(x),augment(x),augment(x)])
    X=np.asarray(rows,np.float32)
    k=KMeans(n_clusters=5,n_init=5,random_state=42).fit(X)
    # Mean-square distance in normalized coordinate space.
    centers=np.round(k.cluster_centers_*127).clip(-127,127).astype(np.int8)
    c=centers.astype(np.float32)/127
    dist=((X[:,None,:]-c[None,:,:])**2).mean(axis=2).min(axis=1)
    centroids.append(centers.tolist());radii.append(float(np.quantile(dist,.97)))
    for _,x in hh[n0:n1]:val.append(norm(x));vl.append(idx)
    for _,x in hh[n1:]:test.append(norm(x));tl.append(idx)
C=np.array(centroids,np.float32)/127;R=np.array(radii,np.float32)
def score(X,Y,mul):
    X=np.asarray(X);Y=np.asarray(Y);P=predict(W,B,X);r=np.argsort(P,axis=1);pred=r[:,-1];best=P[np.arange(len(Y)),pred];second=P[np.arange(len(Y)),r[:,-2]]
    confidence=(best>=m['threshold'])&(best-second>=m['margin'])
    ds=((X[:,None,:]-C[pred])**2).mean(axis=2).min(axis=1);accepted=confidence&(ds<=R[pred]*mul)
    return {'count':len(Y),'forced_correct':int((pred==Y).sum()),'accepted':int(accepted.sum()),'accepted_correct':int((accepted&(pred==Y)).sum())}
choices=[]
for mul in [.8,1.,1.2,1.5,2.,2.5,3.]:
    r=score(val,vl,mul)
    if r['accepted'] and r['accepted_correct']/r['accepted']>=.95:choices.append((r['accepted'],r['accepted_correct'],mul))
mul=max(choices)[2] if choices else 1.
m['plausibility']={'centroids':centroids,'radii':[round(x*mul,8) for x in radii],'scale':127}
m['evaluation']['gate_validation']=score(val,vl,mul);m['evaluation']['gate_asl_now_test']=score(test,tl,mul);m['evaluation']['gate_radius_multiplier']=mul
Path(a.out).write_text(json.dumps(m,separators=(',',':')));print(json.dumps({k:v for k,v in m['evaluation'].items() if k.startswith('gate')},indent=2))
