import os,sys,random,cv2,numpy as np,mediapipe as mp,time,collections
from mediapipe.tasks.python import vision, BaseOptions
V,M=sys.argv[1],sys.argv[2]
H=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=f"{M}/hand_landmarker.task"),num_hands=2,min_hand_detection_confidence=0.3,min_hand_presence_confidence=0.3))
P=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=f"{M}/pose_landmarker_full.task")))
allv=sorted(os.path.join(dp,f) for dp,dn,fn in os.walk(V) for f in fn); random.seed(1); samp=random.sample(allv,120)
def hands(img):
    r=H.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(img[:,:,::-1]))); return len(r.hand_landmarks)
stats=collections.defaultdict(list); t0=time.time(); nfr=0; scale=[]
for p in samp:
    cap=cv2.VideoCapture(p); fr=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        fr.append(f)
    act_full=act_crop=act=0
    for f in fr:
        nfr+=1
        pr=P.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(f[:,:,::-1])))
        if not pr.pose_landmarks: continue
        L=pr.pose_landmarks[0]; h,w=f.shape[:2]
        sw=abs(L[11].x-L[12].x)*w; scale.append(sw)
        # "active" = a wrist raised above the hip-shoulder midpoint
        mid=(L[11].y+L[23].y)/2
        if not (L[15].y<mid or L[16].y<mid): continue
        act+=1
        act_full+= hands(f)>0
        cx=(L[11].x+L[12].x)/2*w; cy=(L[11].y+L[12].y)/2*h; half=max(sw*1.6,40)
        x0,y0=int(max(cx-half,0)),int(max(cy-half*1.2,0)); x1,y1=int(min(cx+half,w)),int(min(cy+half*0.8,h))
        crop=cv2.resize(f[y0:y1,x0:x1],(384,384),interpolation=cv2.INTER_CUBIC)
        act_crop+= hands(crop)>0
    if act: stats['full'].append(act_full/act); stats['crop'].append(act_crop/act); stats['sw'].append(np.median(scale[-len(fr):]))
print("videos tested",len(samp),"with active-signing frames",len(stats['full']),"| %.1f frames/s for pose+2x hands"%(nfr/(time.time()-t0)))
for k in ('full','crop'):
    a=np.array(stats[k]); print(f"{k:5s}: hand found in active frames mean {a.mean():.0%}, median {np.median(a):.0%}; videos with >=70% coverage: {(a>=.7).mean():.0%}; videos <30%: {(a<.3).mean():.0%}")
sw=np.array(stats['sw']); c=np.array(stats['crop'])
for lo,hi in ((0,60),(60,100),(100,1000)):
    m=(sw>=lo)&(sw<hi); 
    if m.any(): print(f"shoulder width {lo}-{hi}px: {m.sum()} videos, crop coverage mean {c[m].mean():.0%}")
