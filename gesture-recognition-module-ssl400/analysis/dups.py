import os,sys,hashlib,collections
root=sys.argv[1]; h=collections.defaultdict(list); per=collections.Counter()
for dp,dn,fn in os.walk(root):
    for f in fn:
        p=os.path.join(dp,f); cls=os.path.relpath(p,root).split(os.sep)[1]; per[cls]+=1
        h[hashlib.md5(open(p,'rb').read()).hexdigest()].append(cls+"/"+f)
g=[v for v in h.values() if len(v)>1]
cross=[v for v in g if len({x.split('/')[0] for x in v})>1]
print("dup groups",len(g),"files involved",sum(len(v) for v in g),"cross-class groups",len(cross))
for v in cross: print("  ",v)
for t in (5,10,15,20,30):
    k=[c for c,n in per.items() if n>=t]; print(f">= {t} samples: {len(k)} classes, {sum(per[c] for c in k)} files")
