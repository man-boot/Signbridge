"""Build seven-sign prototype pack using only CC BY 4.0 INCLUDE clips.
No raw video or identifiers shipped. Separate signer validation still required."""
import argparse,json,math
from pathlib import Path
import numpy as np
import cv2
import mediapipe as mp
p=argparse.ArgumentParser();p.add_argument("clips");p.add_argument("--model",default="public/models/hand_landmarker.task");p.add_argument("--out",default="public/models/isl.json");args=p.parse_args()
V=mp.tasks.vision
opts=V.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=args.model),running_mode=V.RunningMode.IMAGE,num_hands=2,min_hand_detection_confidence=.35,min_hand_presence_confidence=.35)
def encode(hands):
    ordered=sorted(hands,key=lambda a:a[0,0])
    out=[]
    for h in ordered[:2]:
        rel=h-h[0]; scale=max(np.linalg.norm(rel,axis=1).max(),.035)
        out.extend([1.,float(h[0,0])*0.8,float(h[0,1])*0.8]);out.extend((rel/scale*.5).ravel().tolist())
    return np.array(out+[0.]*(132-len(out)),np.float32)
def extract(path,landmarker):
    cap=cv2.VideoCapture(str(path)); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); n=18
    frames=[]; detected=0
    if count<=0: cap.release();return None
    # evenly sample clip, avoiding dead time at edges
    for idx in np.linspace(max(0,int(count*.08)),max(0,int(count*.92)-1),n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx));ok,im=cap.read()
        if not ok: continue
        h,w=im.shape[:2];im=cv2.resize(im,(320,max(1,round(h*320/w))))
        result=landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)))
        hands=[np.array([[q.x,q.y,q.z] for q in pts],dtype=np.float32) for pts in result.hand_landmarks]
        detected+=bool(hands);frames.append(encode(hands))
    cap.release()
    if detected<6 or len(frames)<12:return None
    return np.asarray(frames)[np.linspace(0,len(frames)-1,12).round().astype(int)]
def dist(a,b):
    # Mean squared feature distance (temporal aligned); mask / wrist are weighted in encoder.
    return float(np.mean((a-b)**2))
groups={}
with V.HandLandmarker.create_from_options(opts) as landmarker:
    for path in sorted(Path(args.clips).glob("*/*.mp4")):
        if "__INCLUDE__" not in path.name:continue
        seq=extract(path,landmarker)
        if seq is not None:groups.setdefault(path.parent.name,[]).append(seq)
        print(path.parent.name, "ok" if seq is not None else "rejected",flush=True)
train=[];test=[]
for label,seqs in groups.items():
    if len(seqs)<4:continue
    for i,s in enumerate(seqs): (test if i in {len(seqs)//2,len(seqs)-1} else train).append((label,s))
if not train or not test:raise SystemExit("insufficient usable clips")
correct=0;details=[]
for l,s in test:
    ranks=sorted((dist(s,x),k) for k,x in train);p=ranks[0][1];correct+=p==l;details.append([l,p,round(ranks[0][0],4)])
model={"version":1,"language":"ISL","kind":"temporal-template","labels":sorted({x[0] for x in train}),"templates":[{"label":l.replace("_"," "),"frames":np.round(s,4).tolist()} for l,s in train],"threshold":.025,"margin":.004,"source":"https://huggingface.co/datasets/vidit031/isl-isolated-40words (INCLUDE clips only); https://zenodo.org/records/4010759","license":"CC-BY-4.0","evaluation":{"trainClips":len(train),"testClips":len(test),"correct":correct,"split":"two held-out clips per class, signer identity unavailable","predictions":details}}
Path(args.out).write_text(json.dumps(model,separators=(",",":")))
print(model["evaluation"])
