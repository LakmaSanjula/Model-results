import os,sys,csv,json,hashlib,collections,numpy as np, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, top_k_accuracy_score
root=sys.argv[1]; T=24; LM=list(range(23))
seqs=[];labels=[];hashes=collections.defaultdict(set);files=[]
for dp,dn,fn in os.walk(root):
    for f in sorted(fn):
        p=os.path.join(dp,f); raw=open(p,'rb').read(); cls=os.path.relpath(p,root).split(os.sep)[1]
        h=hashlib.md5(raw).hexdigest(); hashes[h].add(cls); files.append((h,cls,p))
cross={h for h,c in hashes.items() if len(c)>1}; seen=set(); vis=[]
for h,cls,p in files:
    if h in cross or (h,cls) in seen: continue
    seen.add((h,cls))
    a=np.array([[json.loads(c) for c in r] for r in csv.reader(open(p))],dtype=np.float32) # F,33,4
    vis.append(a[:,15:23,3].mean())
    xyz=a[:,LM,:3]; mid=(a[:,11,:3]+a[:,12,:3])/2; w=np.linalg.norm(a[:,11,:2]-a[:,12,:2],axis=1).mean()+1e-6
    xyz=(xyz-mid.mean(0))/w
    idx=np.linspace(0,len(a)-1,T); lo=np.floor(idx).astype(int); hi=np.minimum(lo+1,len(a)-1); fr=(idx-lo)[:,None,None]
    r=xyz[lo]*(1-fr)+xyz[hi]*fr
    vel=np.diff(r,axis=0)
    feat=np.concatenate([r[:,:,:2].ravel(), r[:,15:23,2].ravel()*0.5, vel[:,15:23,:2].ravel(), r.std(0).ravel(), [len(a)/100]])
    seqs.append(feat); labels.append(cls)
X=np.array(seqs); y=np.array(labels); cnt=collections.Counter(y)
print("after dedupe/dropping cross-class dups:",len(y),"samples,",len(cnt),"classes; mean hand-pt visibility %.2f"%np.mean(vis))
for thr in (30,20,10,5):
    keep=np.array([cnt[c]>=thr for c in y]); Xs,ys=X[keep],y[keep]
    k=min(5,thr); skf=StratifiedKFold(k,shuffle=True,random_state=0)
    for name,m in [("ExtraTrees",ExtraTreesClassifier(500,n_jobs=4,random_state=0)),
                   ("LogReg",make_pipeline(StandardScaler(),LogisticRegression(C=0.05,max_iter=2000)))]:
        P=cross_val_predict(m,Xs,ys,cv=skf,method="predict_proba",n_jobs=1)
        cl=np.unique(ys); pred=cl[P.argmax(1)]
        print(f"classes>={thr:2d}: {len(cl):3d} cls {len(ys):4d} samples | {name:10s} top1 {accuracy_score(ys,pred):.3f} top5 {top_k_accuracy_score(ys,P,k=5,labels=cl):.3f}")
    if thr==20:
        per={c:(pred[ys==c]==c).mean() for c in cl}; s=sorted(per.items(),key=lambda x:x[1])
        print("   worst:",[(c,round(v,2)) for c,v in s[:8]]); print("   best:",[(c,round(v,2)) for c,v in s[-8:]])
