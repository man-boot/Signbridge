"""Explore preprocessing on the same licensed ASL evaluation images (not a fresh holdout)."""
import argparse,json
from pathlib import Path
import cv2, numpy as np, mediapipe as mp, time
from evaluate_asl_camera import static_features,predict,ROOT
p=argparse.ArgumentParser();p.add_argument('images');p.add_argument('--out',required=True);a=p.parse_args()
model=json.loads((ROOT/'public/models/asl.json').read_text());model['weights']=[np.array(w,np.float32)*model.get('scales',[1]*len(model['weights']))[i] for i,w in enumerate(model['weights'])];model['biases']=[np.array(b,np.float32) for b in model['biases']]
clahe=cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8))
def low(src):
    small=cv2.resize(src,(112,112),interpolation=cv2.INTER_AREA)
    small=np.clip(cv2.GaussianBlur(small,(3,3),0).astype(np.float32)*.65+8,0,255).astype(np.uint8)
    ok,b=cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,45])
    return cv2.resize(cv2.imdecode(b,cv2.IMREAD_COLOR),(200,200)) if ok else small
def prep(src,mode):
    if mode=='none':return src
    if mode in ['bright','bright_pad']:src=np.clip(src.astype(np.float32)*1.5,0,255).astype(np.uint8)
    if mode in ['clahe','clahe_pad']:
        lab=cv2.cvtColor(src,cv2.COLOR_BGR2LAB);lab[:,:,0]=clahe.apply(lab[:,:,0]);src=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
    if mode.endswith('pad'):
        s=cv2.resize(src,(176,176),interpolation=cv2.INTER_AREA);bg=tuple(int(v) for v in np.median(src.reshape(-1,3),axis=0));src=cv2.copyMakeBorder(s,32,32,72,72,cv2.BORDER_CONSTANT,value=bg)
    return src
V=mp.tasks.vision;opts=V.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'public/models/hand_landmarker.task')),running_mode=V.RunningMode.IMAGE,num_hands=1,min_hand_detection_confidence=.4,min_hand_presence_confidence=.4)
data={}
with V.HandLandmarker.create_from_options(opts) as tracker:
    for mode in ['none','bright','clahe','bright_pad','clahe_pad']:
        res=[]
        for label in model['labels']:
            src=cv2.imread(str(Path(a.images)/f'{label}.jpg'))
            if src is None:continue
            im=prep(low(src),mode);t=time.perf_counter()
            r=tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)))
            f,accepted=predict(model,static_features(r.hand_landmarks[0])) if r.hand_landmarks else (None,None)
            res.append((label,bool(r.hand_landmarks),f,accepted,(time.perf_counter()-t)*1000))
        data[mode]={'count':len(res),'tracked':sum(r[1] for r in res),'forced_correct':sum(r[2]==r[0] for r in res),'accepted':sum(r[3] is not None for r in res),'accepted_correct':sum(r[3]==r[0] for r in res),'median_ms':round(float(np.median([r[4] for r in res])),2)}
        print(mode,data[mode],flush=True)
Path(a.out).write_text(json.dumps(data,indent=2)+'\n')
