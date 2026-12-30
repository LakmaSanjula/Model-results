import os,sys,hashlib,collections,numpy as np,warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, top_k_accuracy_score
CSV,LMK=sys.argv[1],sys.argv[2]; T=16
# same dedupe rule as the CSV baseline: drop cross-class duplicates, keep one copy of within-class duplicates
hashes=collections.defaultdict(set); items=[]
for dp,dn,fn in os.walk(CSV):
    for f in sorted(fn):
        p=os.path.join(dp,f); rel=os.path.relpath(p,CSV); cls=rel.split(os.sep)[1]
        h=hashlib.md5(open(p,'rb').read()).hexdigest(); hashes[h].add(cls); items.append((h,cls,rel))
cross={h for h,c in hashes.items() if len(c)>1}; seen=set(); keep=[]
for h,cls,rel in items:
    if h in cross or (h,cls) in seen: continue
    seen.add((h,cls)); keep.append((cls,os.path.join(LMK,rel[:-4]+".npz")))
def fill(a):  # a: (F,K,D) with NaN rows -> linear interp over time; returns filled, presence
    F=a.shape[0]; pres=~np.isnan(a[:,0,0]); out=a.copy()
    if pres.sum()==0: return np.zeros_like(a),pres
    idx=np.arange(F)
    for k in range(a.shape[1]):
        for d in range(a.shape[2]): out[:,k,d]=np.interp(idx,idx[pres],a[pres,k,d])
    return out,pres
def resample(a):
    idx=np.linspace(0,len(a)-1,T); lo=np.floor(idx).astype(int); hi=np.minimum(lo+1,len(a)-1); fr=(idx-lo).reshape(-1,*[1]*(a.ndim-1))
    return a[lo]*(1-fr)+a[hi]*fr
XP=[];XH=[];Y=[]
for cls,p in keep:
    d=np.load(p); pose,_=fill(d['pose'])
    mid=(pose[:,11,:2]+pose[:,12,:2])/2; w=np.linalg.norm(pose[:,11,:2]-pose[:,12,:2],axis=1).mean()+1e-6
    body=(pose[:,:23,:2]-mid.mean(0))/w; br=resample(body)
    fp=np.concatenate([br.ravel(),np.diff(br[:,15:23],axis=0).ravel(),br.std(0).ravel()])
    hf=[]
    for key in ('left_hand','right_hand'):
        h,pres=fill(d[key])
        size=np.linalg.norm(h[:,9,:2]-h[:,0,:2],axis=1,keepdims=True)[:,:,None]+1e-6
        shape=(h[:,:,:3]-h[:,:1,:3])/size              # handshape, wrist-relative & scale-free
        loc=(h[:,0,:2]-mid.mean(0))/w                  # hand position relative to shoulders
        sr=resample(shape); lr=resample(loc)
        act=shape[pres] if pres.any() else np.zeros((1,21,3))
        hf+= [sr.ravel(), lr.ravel(), act.mean(0).ravel(), act.std(0).ravel(), [pres.mean()]]
    XP.append(fp); XH.append(np.concatenate([fp]+hf)); Y.append(cls)
XP=np.array(XP,np.float32); XH=np.nan_to_num(np.array(XH,np.float32)); Y=np.array(Y); cnt=collections.Counter(Y)
print("samples",len(Y),"classes",len(cnt),"| pose feats",XP.shape[1],"pose+hand feats",XH.shape[1],flush=True)
csv_ref={30:(0.783,0.956),20:(0.726,0.910),10:(0.696,0.865),5:(0.589,0.754)}
weak=['Look','Cut','Purple','Day','1. one','Us','Cry','Green']
for thr in (30,20,10,5):
    m=np.array([cnt[c]>=thr for c in Y]); ys=Y[m]; cl=np.unique(ys); skf=StratifiedKFold(5,shuffle=True,random_state=0)
    line=f"classes>={thr:2d} ({len(cl):3d} cls, {m.sum():4d} samples) | old CSV top1 {csv_ref[thr][0]:.3f} top5 {csv_ref[thr][1]:.3f}"
    preds={}
    for name,X in (("video-pose",XP),("pose+hands",XH)):
        P=cross_val_predict(ExtraTreesClassifier(500,n_jobs=4,random_state=0,max_features="sqrt"),X[m],ys,cv=skf,method="predict_proba")
        pr=cl[P.argmax(1)]; preds[name]=pr
        line+=f" | {name} top1 {accuracy_score(ys,pr):.3f} top5 {top_k_accuracy_score(ys,P,k=5,labels=cl):.3f}"
    print(line,flush=True)
    if thr==20:
        for c in weak:
            if c in cl: print(f"   {c:8s} pose-only {(preds['video-pose'][ys==c]==c).mean():.2f} -> pose+hands {(preds['pose+hands'][ys==c]==c).mean():.2f}",flush=True)
        acc={c:(preds['pose+hands'][ys==c]==c).mean() for c in cl}; s=sorted(acc.items(),key=lambda x:x[1])
        print("   worst now:",[(c,round(v,2)) for c,v in s[:8]],flush=True)
        print("   classes >=80%:",sum(v>=.8 for v in acc.values()),"of",len(cl),flush=True)
