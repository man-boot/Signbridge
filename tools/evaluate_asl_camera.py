"""Independent still-image camera-path test for the static ASL model.

Use licensed evaluation images named A.jpg etc (not distributed with the app).
Compare original images with a reproducible low-quality camera simulation.
OpenCV only decodes/processes the image; MediaPipe finds landmarks; the app's
small neural head recognizes 24 static ASL letters. No videos are uploaded.
"""
import argparse, json, math, resource, time
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def static_features(hand):
    a=np.array([[q.x,q.y,q.z] for q in hand],np.float32)
    a-=a[0];scale=np.linalg.norm(a,axis=1).max()
    if not np.isfinite(a).all() or scale<.025:return None
    return (a/scale).reshape(-1)

def predict(model, x):
    if x is None:return None,None
    v=x
    for i,(w,b) in enumerate(zip(model["weights"],model["biases"])):
        v=v@w+b
        if i<len(model["weights"])-1:v=np.maximum(v,0)
    p=np.exp(v-v.max());p/=p.sum();ranks=np.argsort(p)
    i,j=ranks[-1],ranks[-2]
    accepted=float(p[i])>=model['threshold'] and float(p[i]-p[j])>=model['margin']
    if accepted and 'plausibility' in model:
        gate=model['plausibility'];centers=np.array(gate['centroids'][i],np.float32)/gate['scale'];accepted=float(((centers-x)**2).mean(axis=1).min())<=gate['radii'][i]
    return model["labels"][i],(model["labels"][i] if accepted else None)

def evaluate(images, out, model_path=None):
    model=json.loads(Path(model_path or ROOT/'public/models/asl.json').read_text())
    model["weights"]=[np.array(w,np.float32)*(model.get("scales",[1]*len(model["weights"]))[i]) for i,w in enumerate(model["weights"])];model["biases"]=[np.array(b,np.float32) for b in model["biases"]]
    V=mp.tasks.vision;opts=V.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'public/models/hand_landmarker.task')),running_mode=V.RunningMode.IMAGE,num_hands=1,min_hand_detection_confidence=.4,min_hand_presence_confidence=.4)
    rows=[];latencies=[]
    with V.HandLandmarker.create_from_options(opts) as tracker:
        for label in model['labels']:
            src=cv2.imread(str(Path(images)/f"{label}.jpg"))
            if src is None:continue
            for condition in ['original','padded_camera','low_quality']:
                if condition=='original':im=src
                elif condition=='padded_camera':
                    resized=cv2.resize(src,(176,176),interpolation=cv2.INTER_AREA)
                    bg=tuple(int(v) for v in np.median(src.reshape(-1,3),axis=0));im=cv2.copyMakeBorder(resized,32,32,72,72,cv2.BORDER_CONSTANT,value=bg)
                else:
                    small=cv2.resize(src,(112,112),interpolation=cv2.INTER_AREA)
                    small=cv2.GaussianBlur(small,(3,3),0);small=np.clip(small.astype(np.float32)*.65+8,0,255).astype('uint8')
                    ok,enc=cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,45])
                    im=cv2.resize(cv2.imdecode(enc,cv2.IMREAD_COLOR),(200,200),interpolation=cv2.INTER_LINEAR) if ok else small
                t=time.perf_counter();r=tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)))
                forced,accepted=predict(model,static_features(r.hand_landmarks[0])) if r.hand_landmarks else (None,None)
                ms=(time.perf_counter()-t)*1000;latencies.append(ms)
                rows.append({'label':label,'condition':condition,'tracked':bool(r.hand_landmarks),'forced':forced,'accepted':accepted,'ms':round(ms,2)})
                print(label,condition,forced,accepted,round(ms,1),flush=True)
    summary={}
    for condition in ['original','padded_camera','low_quality']:
        x=[r for r in rows if r['condition']==condition]
        summary[condition]={'images':len(x),'tracked':sum(r['tracked'] for r in x),'forced_correct':sum(r['forced']==r['label'] for r in x),'accepted':sum(r['accepted'] is not None for r in x),'accepted_correct':sum(r['accepted']==r['label'] for r in x)}
    result={'source':'https://www.kaggle.com/datasets/grassknoted/asl-alphabet (test images only; GPL-2.0, no source images redistributed)','summary':summary,'median_ms':round(float(np.median(latencies)),2) if latencies else None,'p95_ms':round(float(np.percentile(latencies,95)),2) if latencies else None,'peak_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),'rows':rows}
    Path(out).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['summary'],indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images');p.add_argument('--out',required=True);p.add_argument('--model');a=p.parse_args();evaluate(a.images,a.out,a.model)
