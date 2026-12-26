"""Train static ASL on CC0 dataset. No raw data copied into project."""
import argparse,io,json,zipfile,re
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
p=argparse.ArgumentParser();p.add_argument("zip");p.add_argument("--output",default="public/models/asl.json");args=p.parse_args()
groups=defaultdict(list)
with zipfile.ZipFile(args.zip) as z:
    for f in z.namelist():
        m=re.fullmatch(r"landmarks/([A-Z])/frame_(\d+)\.npy",f)
        if not m or m[1] in "JZ": continue
        v=np.load(io.BytesIO(z.read(f)),allow_pickle=False).reshape(21,3)
        if np.isfinite(v).all(): groups[m[1]].append((int(m[2]),v))
def features(v):
    v=v-v[0]
    return (v/max(np.max(np.linalg.norm(v,axis=1)),1e-6)).reshape(-1)
train=[];test=[]; ty=[];ey=[]
for label, examples in sorted(groups.items()):
    examples=sorted(examples,key=lambda x:x[0]); cut=int(.8*len(examples))
    for i,(_,v) in enumerate(examples):
        for flip in ([1,-1] if i<cut else [1]):
            x=v.copy();x[:,0]*=flip; x=features(x)
            (train if i<cut else test).append(x);(ty if i<cut else ey).append(label)
X=np.asarray(train); Z=np.asarray(test)
m=MLPClassifier(hidden_layer_sizes=(96,48),max_iter=140,random_state=42,early_stopping=False,validation_fraction=.15)
m.fit(X,ty)
prob=m.predict_proba(Z); order=np.argsort(prob,axis=1); best=prob[np.arange(len(Z)),order[:,-1]];margin=best-prob[np.arange(len(Z)),order[:,-2]]
pred=m.classes_[order[:,-1]];accepted=(best>=.85)&(margin>=.30)
rounds=lambda v:np.round(v,6).tolist()
model={"version":1,"language":"ASL","kind":"mlp-static","labels":m.classes_.tolist(),"weights":[rounds(v) for v in m.coefs_],"biases":[rounds(v) for v in m.intercepts_],"threshold":.85,"margin":.30,"source":"https://www.kaggle.com/datasets/borisgraudt/asl-alphabet-hand-landmarks","license":"CC0-1.0","evaluation":{"split":"last 20% frames per class; signer identity unavailable","total":len(Z),"accuracy":float(accuracy_score(ey,pred)),"accepted":int(accepted.sum()),"acceptedAccuracy":float(np.mean(pred[accepted]==np.asarray(ey)[accepted])) if accepted.any() else None}}
Path(args.output).write_text(json.dumps(model,separators=(',',':')))
print(json.dumps(model["evaluation"],indent=2))
