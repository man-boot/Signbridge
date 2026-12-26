"""Exploratory face-relative context experiment using identical clip splits.
Only model parameters and aggregate metrics are output; never source frames.
"""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from train_temporal import feature,augment,prob,encode_quant,score
p=argparse.ArgumentParser();p.add_argument('hands');p.add_argument('context');p.add_argument('--model',required=True);p.add_argument('--out',required=True);p.add_argument('--report',required=True);a=p.parse_args()
hands=json.loads(Path(a.hands).read_text());contexts={r['file']:r for r in json.loads(Path(a.context).read_text())}
old=json.loads(Path(a.model).read_text());labels=old['labels'];ids={x:i for i,x in enumerate(labels)}
group=defaultdict(list)
for r in hands:
 if r['tracked_frames']>=6:group[r['label']].append(r)
tr=[];va=[];te=[]
for label,g in sorted(group.items()):
 g=sorted(g,key=lambda r:r['file']);n=len(g);nt=nv=max(2,n//5);tr+=g[:-nt-nv];va+=g[-nt-nv:-nt];te+=g[-nt:]
tr=[r for r in tr if r['file'] in contexts];va=[r for r in va if r['file'] in contexts];te=[r for r in te if r['file'] in contexts]
X=[];Y=[]
for r in tr:
 s=contexts[r['file']]['features'];X.append(feature(s));Y.append(ids[r['label']])
 for _ in range(7):X.append(feature(augment(s)));Y.append(ids[r['label']])
if len(set(Y))!=len(labels) or len(va)<7 or len(te)<7:raise SystemExit('Insufficient context samples')
X=np.array(X,np.float32);Y=np.array(Y);scaler=StandardScaler().fit(X)
m=LogisticRegression(C=.1,max_iter=300,random_state=42).fit(scaler.transform(X),Y)
w=m.coef_.T/scaler.scale_[:,None];b=m.intercept_-scaler.mean_@w;q,s=encode_quant(w);qw=[q.astype(np.float32)*s];B=[b]
def compare(rows):
 y=np.array([ids[r['label']] for r in rows]);cx=np.array([feature(contexts[r['file']]['features']) for r in rows]);hx=np.array([feature(r['features']) for r in rows]);p=prob(qw,B,cx)
 oldw=[np.array(w,np.float32)*scale for w,scale in zip(old['weights'],old['scales'])];oldb=[np.array(b,np.float32) for b in old['biases']]
 return p,prob(oldw,oldb,hx),y
pv,ov,vy=compare(va);pt,ot,ty=compare(te)
cands=[]
for th in [.65,.75,.85,.9,.95]:
 for ma in [.3,.5,.6]:
  sc=score(pv,vy,th,ma)
  if sc['accepted'] and sc['accepted_correct']/sc['accepted']>=.95:cands.append((sc['accepted'],sc['accepted_correct'],th,ma))
th,ma=max(cands)[2:] if cands else (.95,.6)
report={'train_context_clips':len(tr),'validation_context_clips':len(va),'test_context_clips':len(te),'face_context_coverage':len(contexts),'hand_only_validation':score(ov,vy,old['threshold'],old['margin']),'face_context_validation':score(pv,vy,th,ma),'hand_only_test':score(ot,ty,old['threshold'],old['margin']),'face_context_test':score(pt,ty,th,ma),'threshold':th,'margin':ma,'split':'same original clip-level split, only context-available clips; no signer identities'}
model={'version':1,'language':'ISL','kind':'temporal-quantized-mlp','context':'face-relative-wrist-position','labels':labels,'weights':[q.tolist()],'biases':[np.round(b,6).tolist()],'scales':[s],'threshold':th,'margin':ma,'evaluation':report,'license':'CC-BY-4.0 INCLUDE derived weights'}
Path(a.out).write_text(json.dumps(model,separators=(',',':')));Path(a.report).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
