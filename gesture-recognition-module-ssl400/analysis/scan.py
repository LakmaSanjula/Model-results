import csv, sys, os, collections, statistics, json
root=sys.argv[1]
cols=collections.Counter(); celllen=collections.Counter(); frames=[]; bad=[]; empty=0
per_class={}; dup_hashes=collections.defaultdict(list); lowvis_hand=0; tot_frames=0
nan_cells=0; outside=0; zero_motion=[]
for dp,dn,fn in os.walk(root):
    for f in fn:
        p=os.path.join(dp,f); cat,cls=os.path.relpath(p,root).split(os.sep)[:2]
        per_class.setdefault((cat,cls),0); per_class[(cat,cls)]+=1
        try:
            rows=list(csv.reader(open(p)))
        except Exception as e: bad.append((p,str(e))); continue
        if not rows: empty+=1; continue
        frames.append(len(rows)); tot_frames+=len(rows)
        dup_hashes[hash(open(p).read())].append(p)
        wr=[]
        for r in rows:
            cols[len(r)]+=1
            vals=[]
            for c in r:
                try: v=json.loads(c)
                except Exception: nan_cells+=1; v=None
                celllen[len(v) if isinstance(v,list) else -1]+=1
                vals.append(v)
            if len(vals)==33 and all(vals):
                # wrists 15,16 visibility
                if vals[15][3]<0.5 and vals[16][3]<0.5: lowvis_hand+=1
                wr.append(vals[15][:2]+vals[16][:2])
        if wr:
            rng=max(max(w[i] for w in wr)-min(w[i] for w in wr) for i in range(4))
            if rng<0.02: zero_motion.append(p)
print("files",len(frames),"bad",len(bad),bad[:3],"empty",empty)
print("cols per row",cols); print("cell lengths",celllen,"unparseable",nan_cells)
print("frames/seq min %d max %d mean %.1f median %d"%(min(frames),max(frames),statistics.mean(frames),statistics.median(frames)))
q=sorted(frames); print("p5,p25,p75,p95",[q[int(len(q)*x)] for x in (.05,.25,.75,.95)])
print("total frames",tot_frames,"frames with both wrists vis<0.5: %.1f%%"%(100*lowvis_hand/tot_frames))
cnts=sorted(per_class.values()); print("classes",len(per_class),"samples/class min",cnts[0],"max",cnts[-1],"mean %.1f"%statistics.mean(cnts),"median",statistics.median(cnts))
print("hist",sorted(collections.Counter(cnts).items()))
print("smallest",sorted(per_class.items(),key=lambda x:x[1])[:15])
print("largest",sorted(per_class.items(),key=lambda x:-x[1])[:10])
d=[v for v in dup_hashes.values() if len(v)>1]; print("exact duplicate groups",len(d),d[:3])
print("near-static wrists (range<0.02)",len(zero_motion),zero_motion[:5])
# class name clashes across categories
names=collections.defaultdict(list)
for c,n in per_class: names[n.strip().lower()].append(c)
print("names in >1 category",{k:v for k,v in names.items() if len(v)>1})
