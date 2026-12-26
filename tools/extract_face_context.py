"""Experimental transient face-position context for ISL research.
No identity recognition; only modify hand wrist positions relative to detected
face box, never export facial landmarks or source images. Run on licensed clips.
"""
import argparse,json,resource,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, mediapipe as mp, numpy as np

def transform(row,path,model,width):
    cv2.setNumThreads(1);V=mp.tasks.vision
    opts=V.FaceDetectorOptions(base_options=mp.tasks.BaseOptions(model_asset_path=model),running_mode=V.RunningMode.IMAGE,min_detection_confidence=.35)
    cap=cv2.VideoCapture(str(path));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n<=0:cap.release();return None
    idxs=np.linspace(max(0,int(n*.08)),max(0,int(n*.92)-1),16).round().astype(int)
    desired=set(idxs[::3]);det={};i=0;lat=[]
    with V.FaceDetector.create_from_options(opts) as face:
        while True:
            ok,im=cap.read()
            if not ok:break
            if i in desired:
                h,w=im.shape[:2];im=cv2.resize(im,(width,max(1,round(h*width/w))),interpolation=cv2.INTER_AREA)
                hh,ww=im.shape[:2];t=time.perf_counter()
                r=face.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)));lat.append((time.perf_counter()-t)*1000)
                if len(r.detections)==1:
                    box=r.detections[0].bounding_box
                    bw=box.width/ww;bh=box.height/hh
                    if bw>=.045 and bh>=.06:det[i]=[(box.origin_x+box.width/2)/ww,(box.origin_y+box.height/2)/hh,bw,bh]
            i+=1
    cap.release()
    if len(det)<2:return None
    sample_idx=idxs[np.linspace(0,len(idxs)-1,12).round().astype(int)]
    x=np.asarray(row['features'],np.float32).copy();valid=0
    for j,k in enumerate(sample_idx):
        nearest=min(det,key=lambda q:abs(q-k))
        if abs(nearest-k)>max(4,(idxs[-1]-idxs[0])*.23):continue
        fx,fy,fw,fh=det[nearest];valid+=1
        for slot in [0,66]:
            if x[j,slot]>.5:
                x[j,slot+1]=np.clip((x[j,slot+1]/.8-fx)/max(fw,.045)*.25,-2,2)
                x[j,slot+2]=np.clip((x[j,slot+2]/.8-fy)/max(fh,.06)*.25,-2,2)
    if valid<9:return None
    return {**{k:v for k,v in row.items() if k!='features'},'features':x.tolist(),'face_valid_frames':valid,'face_latency_ms':lat}

def run(arg):return transform(*arg)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('features');p.add_argument('clips');p.add_argument('model');p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    rows=json.loads(Path(a.features).read_text());paths={x.name:x for x in Path(a.clips).glob('*/*.mp4')};out=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(run,[(row,paths[row['file']],a.model,320) for row in rows if row['file'] in paths and row['tracked_frames']>=6]):
            if r:out.append(r);print(r['label'],r['face_valid_frames'],flush=True)
    Path(a.out).write_text(json.dumps(out,separators=(',',':')));print('context clips',len(out),flush=True)
