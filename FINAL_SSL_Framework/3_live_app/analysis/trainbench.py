import os,sys,collections,time,numpy as np,torch,torch.nn as nn
torch.manual_seed(0); np.random.seed(0)
L=sys.argv[1]; files=[]
for dp,dn,fn in os.walk(L):
    for f in fn:
        if f.endswith('.npz'): files.append((os.path.relpath(dp,L).split(os.sep)[1],os.path.join(dp,f)))
cnt=collections.Counter(c for c,_ in files); T=32
def feat(p):
    d=np.load(p); pose=np.nan_to_num(d['pose'][:,:23,:2]); mid=(pose[:,11]+pose[:,12])/2; w=np.linalg.norm(pose[:,11]-pose[:,12],axis=1).mean()+1e-6
    b=(pose-mid.mean(0))/w; hs=[]
    for k in('left_hand','right_hand'):
        h=d[k]; pres=~np.isnan(h[:,0,0]); h=np.nan_to_num(h); size=np.linalg.norm(h[:,9,:2]-h[:,0,:2],axis=1)[:,None,None]+1e-6
        hs+=[((h-h[:,:1])/size).reshape(len(h),-1)*pres[:,None], ((h[:,0,:2]-mid.mean(0))/w)*pres[:,None], pres[:,None].astype(float)]
    x=np.concatenate([b.reshape(len(b),-1)]+hs,1).astype(np.float32)
    out=np.zeros((T,x.shape[1]),np.float32); out[:min(T,len(x))]=x[:T]; return out
for thr in (20,10):
    sel=[(c,p) for c,p in files if cnt[c]>=thr]; cl=sorted({c for c,_ in sel}); ci={c:i for i,c in enumerate(cl)}
    X=torch.tensor(np.stack([feat(p) for _,p in sel])); Y=torch.tensor([ci[c] for c,_ in sel])
    print(f"\n== {len(cl)} classes, {len(Y)} samples, input {tuple(X.shape[1:])}",flush=True)
    class GRU(nn.Module):
        def __init__(s): super().__init__(); s.inp=nn.Linear(X.shape[2],128); s.g=nn.GRU(128,128,2,batch_first=True,bidirectional=True,dropout=0.3); s.o=nn.Sequential(nn.Dropout(0.4),nn.Linear(256,len(cl)))
        def forward(s,x): h,_=s.g(torch.relu(s.inp(x))); return s.o(h.mean(1))
    class TF(nn.Module):
        def __init__(s): super().__init__(); s.inp=nn.Linear(X.shape[2],128); s.pos=nn.Parameter(torch.zeros(1,T,128)); s.e=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,256,0.2,batch_first=True),4); s.o=nn.Linear(128,len(cl))
        def forward(s,x): return s.o(s.e(s.inp(x)+s.pos).mean(1))
    for name,M in (("BiGRU",GRU),("Transformer",TF)):
        m=M(); opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-2); n=sum(p.numel() for p in m.parameters())
        perm=torch.randperm(len(Y)); va,tr=perm[:len(Y)//5],perm[len(Y)//5:]
        times=[]
        for ep in range(1,(41 if (name=="BiGRU" and thr==20) else 6)):
            t0=time.time(); m.train(); idx=tr[torch.randperm(len(tr))]
            for i in range(0,len(idx),64):
                b=idx[i:i+64]; xb=X[b]*(1+0.1*torch.randn(len(b),1,1))+0.01*torch.randn_like(X[b])  # light augmentation
                loss=nn.functional.cross_entropy(m(xb),Y[b],label_smoothing=0.1); opt.zero_grad(); loss.backward(); opt.step()
            times.append(time.time()-t0)
            if ep%10==0 or ep==5:
                m.eval()
                with torch.no_grad(): acc=(m(X[va]).argmax(1)==Y[va]).float().mean().item()
                print(f"  {name:11s} ({n/1e3:.0f}k params) epoch {ep:3d}: {np.mean(times):.2f}s/epoch, val acc {acc:.3f}",flush=True)
