"""OpenCV + MediaPipe video-mode extraction / benchmark for licensed INCLUDE clips."""
import argparse, json, os, resource, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
MODEL=str(ROOT/'public/models/hand_landmarker.task')
def encode(hands):
    out=[]
    for h in sorted(hands,key=lambda a:a[0,0])[:2]:
        rel=h-h[0];scale=max(np.linalg.norm(rel,axis=1).max(),.035)
        out.extend([1.,float(h[0,0])*.8,float(h[0,1])*.8])
        out.extend((rel/scale*.5).ravel().tolist())
    return np.array(out+[0.]*(132-len(out)),np.float32)

def extract(task):
    path,width,frames_n,degraded=task
    cv2.setNumThreads(1)
    V=mp.tasks.vision
    opts=V.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=MODEL),running_mode=V.RunningMode.VIDEO,num_hands=2,min_hand_detection_confidence=.4,min_hand_presence_confidence=.4,min_tracking_confidence=.4)
    cap=cv2.VideoCapture(str(path));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS) or 25
    if n<=0:cap.release();return None
    select=set(np.linspace(max(0,int(n*.08)),max(0,int(n*.92)-1),frames_n).round().astype(int))
    out=[];lat=[];actual=[]
    t_init=time.perf_counter()
    with V.HandLandmarker.create_from_options(opts) as tracker:
        init_ms=(time.perf_counter()-t_init)*1000
        i=0;t0=time.perf_counter()
        while True:
            ok,im=cap.read()
            if not ok:break
            if i in select:
                t=time.perf_counter()
                h,w=im.shape[:2];im=cv2.resize(im,(width,max(1,round(h*width/w))),interpolation=cv2.INTER_AREA)
                if degraded:
                    sh,sw=im.shape[:2];im=cv2.resize(im,(max(64,sw//2),max(48,sh//2)),interpolation=cv2.INTER_AREA)
                    im=np.clip(cv2.GaussianBlur(im,(3,3),0).astype(np.float32)*.65+8,0,255).astype(np.uint8)
                    im=cv2.resize(im,(sw,sh),interpolation=cv2.INTER_LINEAR)
                result=tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)),round(i*1000/fps))
                hands=[np.array([[q.x,q.y,q.z] for q in pts],np.float32) for pts in result.hand_landmarks]
                out.append(encode(hands));actual.append(len(hands));lat.append((time.perf_counter()-t)*1000)
            i+=1
        elapsed=time.perf_counter()-t0
    cap.release()
    if len(out)<6:return None
    sampled=np.asarray(out)[np.linspace(0,len(out)-1,12).round().astype(int)]
    return {'file':str(path.name),'label':path.parent.name.replace('_',' '),'features':sampled.tolist(),'tracked_frames':int(sum(x>0 for x in actual)),'frames':len(actual),'latencies_ms':lat,'elapsed_sec':elapsed,'initialization_ms':init_ms,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}

def main():
    p=argparse.ArgumentParser();p.add_argument('clips');p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--width',type=int,default=320);p.add_argument('--frames',type=int,default=16);p.add_argument('--degraded',action='store_true');p.add_argument('--file-list');a=p.parse_args()
    all_paths=sorted(Path(a.clips).glob('*/*.mp4'))
    if a.file_list:
        names=set(Path(a.file_list).read_text().splitlines());all_paths=[p for p in all_paths if p.name in names]
    tasks=[(x,a.width,a.frames,a.degraded) for x in all_paths]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(extract,tasks):
            if result:rows.append(result);print(result['label'],result['file'],result['tracked_frames'], '/',result['frames'],round(float(np.median(result['latencies_ms'])),1),'ms',flush=True)
    Path(a.out).write_text(json.dumps(rows,separators=(',',':')))
    print('processed', len(rows), 'clips',flush=True)
if __name__=='__main__':main()
