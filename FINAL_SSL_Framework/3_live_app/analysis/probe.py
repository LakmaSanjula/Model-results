import os,sys,cv2,collections,statistics
V,C=sys.argv[1],sys.argv[2]
res=collections.Counter();fps=collections.Counter();fails=[];diff=[];dur=[];cod=collections.Counter();rot=collections.Counter()
for dp,dn,fn in os.walk(V):
    for f in fn:
        p=os.path.join(dp,f); rel=os.path.relpath(p,V); csvp=os.path.join(C,os.path.splitext(rel)[0]+".csv")
        cap=cv2.VideoCapture(p)
        if not cap.isOpened(): fails.append(rel); continue
        n=0;shape=None
        while True:
            ok,fr=cap.read()
            if not ok: break
            n+=1; shape=shape or fr.shape[:2]
        fp=cap.get(cv2.CAP_PROP_FPS); c=int(cap.get(cv2.CAP_PROP_FOURCC)); cod[bytes([(c>>8*i)&255 for i in range(4)]).decode(errors='replace')]+=1
        rot[int(cap.get(cv2.CAP_PROP_ORIENTATION_META))]+=1
        cap.release()
        if n==0: fails.append(rel); continue
        res[f"{shape[1]}x{shape[0]}"]+=1; fps[round(fp)]+=1; dur.append(n/fp if fp else 0)
        rows=sum(1 for _ in open(csvp)); diff.append(n-rows)
print("decode failures",len(fails),fails[:5])
print("resolution (decoded WxH)",res.most_common(10)); print("fps",fps.most_common()); print("codec",cod.most_common()); print("rotation meta",rot)
print("duration s min %.1f median %.1f max %.1f"%(min(dur),statistics.median(dur),max(dur)))
dc=collections.Counter(diff); print("video frames - csv rows: exact match %d/%d"%(dc[0],len(diff)),"| distribution",sorted(dc.items())[:5],"...",sorted(dc.items())[-5:])
