import os,sys,csv,collections,numpy as np,warnings
warnings.filterwarnings("ignore")
sys.argv=[sys.argv[0],"Dataset - MP - CSV","Dataset - Landmarks"]
src=open(os.path.join(os.path.dirname(__file__),"baseline2.py")).read().split("csv_ref=")[0]
exec(src)   # reuses the exact features/dedupe from baseline2 -> XH, Y, keep
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import ExtraTreesClassifier
cat={}; 
for dp,dn,fn in os.walk(CSV):
    for f in fn: c,s=os.path.relpath(dp,CSV).split(os.sep); cat[s]=c
man={r['video'].rsplit('.',1)[0]:float(r['hand_coverage']) for r in csv.DictReader(open(os.path.join(LMK,"manifest.csv")))}
low=collections.Counter(); 
for k,v in man.items():
    if v<0.2: low[k.split('/')[1]]+=1
m=np.array([cnt[c]>=15 for c in Y]); ys=Y[m]; cl=np.unique(ys)
P=cross_val_predict(ExtraTreesClassifier(500,n_jobs=4,random_state=0,max_features="sqrt"),XH[m],ys,cv=StratifiedKFold(5,shuffle=True,random_state=0),method="predict_proba")
pr=cl[P.argmax(1)]
rows=[]
for c in cl:
    s=ys==c; acc=(pr[s]==c).mean(); conf=collections.Counter(pr[s][pr[s]!=c]).most_common(2)
    rows.append(dict(sign=c,category=cat[c],samples=int(cnt[c]),low_hand_videos=low[c],accuracy=round(acc,2),most_confused_with="; ".join(f"{a} ({b})" for a,b in conf)))
rows.sort(key=lambda r:(-r['samples']))
with open(sys.argv[0].replace("vocab.py","vocab.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows: print(f"{r['sign'][:18]:18s} {r['category'][:11]:11s} n={r['samples']:3d} low={r['low_hand_videos']:2d} acc={r['accuracy']:.2f}  {r['most_confused_with']}")
# mutual confusion pairs
pairs=collections.Counter()
for a,b in zip(ys,pr):
    if a!=b: pairs[tuple(sorted((a,b)))]+=1
print("\nTOP CONFUSED PAIRS:",pairs.most_common(15))
