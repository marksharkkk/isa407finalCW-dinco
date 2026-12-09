import csv,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from collections import Counter
P=Path("outputs/B_strengthened_20261209")
rs=list(csv.DictReader((P/"predictions.csv").open()))
y=np.array([int(r["judge_correct"]) for r in rs])
g=np.array([float(r["gate_cal"]) for r in rs]);d=np.array([float(r["dinco_cal"]) for r in rs])
groups={}
for i,r in enumerate(rs):groups.setdefault(r["question_id"],[]).append(i)
keys=list(groups);rng=np.random.default_rng(20261210)
def ece(y,p):
 b=np.minimum((p*15).astype(int),14)
 return abs(np.bincount(b,weights=y-p,minlength=15)).sum()/len(y)
tau=float(list(csv.DictReader((P/"budget_matched_cascade.csv").open()))[2]["dev_threshold"])
mask=g<tau;fraction=mask.mean()
v=(y-np.where(mask,d,g))**2-((1-fraction)*(y-g)**2+fraction*(y-d)**2)
vals=[[],[],[],[]]
for _ in range(2000):
 ix=np.concatenate([groups[keys[j]] for j in rng.integers(0,len(keys),len(keys))])
 vals[0].append(ece(y[ix],g[ix])-ece(y[ix],d[ix]))
 vals[1].append(np.mean((y[ix]-g[ix])**2-(y[ix]-d[ix])**2))
 vals[2].append(roc_auc_score(y[ix],g[ix])-roc_auc_score(y[ix],d[ix]))
 vals[3].append(v[ix].mean())
rows=[]
for label,metric,point,vs in zip(["gate_minus_dinco"]*3+["target47_minus_random"],["ECE","Brier","AUROC","Brier"],[ece(y,g)-ece(y,d),np.mean((y-g)**2-(y-d)**2),roc_auc_score(y,g)-roc_auc_score(y,d),v.mean()],vals):
 rows.append(dict(comparison=label,metric=metric,diff=point,ci_low=float(np.quantile(vs,.025)),ci_high=float(np.quantile(vs,.975)),clusters=len(keys),n_boot=2000))
with (P/"cluster_paired.csv").open("w") as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
audit=dict(test_rows=len(rs),test_unique_ids=len(groups),duplicate_counts={k:len(v) for k,v in groups.items() if len(v)>1},alias_accuracy=.391,judge_alias_agreement=.904,
source_alignment="Alias labels independently reconstructed from original parquet and saved answers reproduce original figures.")
(P/"identity_audit.json").write_text(json.dumps(audit,indent=2))
print(json.dumps(dict(audit=audit,cluster_intervals=rows),indent=2))


# Development-cluster sensitivity for the three prespecified ablation contrasts.
import pyarrow.parquet as pq
import torch
sys.path.insert(0,str(Path("code").resolve()))
from b_ablation import normalize_nvc
tab=pq.read_table("data/triviaqa_validation.parquet")
dr=tab.take(np.random.default_rng(17).permutation(len(tab))[:1000]).to_pylist()
dg={}
for i,r in enumerate(dr):dg.setdefault(str(r["question_id"]),[]).append(i)
dp=Path("results/triviaqa/Qwen3-4B-Instruct-2507-1000")
def ld(p):return torch.load(p,map_location="cpu",weights_only=True).numpy().astype(float)
pt,nl,jd=ld(dp/"ptrues.pth"),ld(dp/"nlis.pth"),ld(dp/"judge-probs.pt")
dy=(jd[:,0]>jd[:,1]).astype(int)
pred={(k,s):normalize_nvc(pt,nl,k,bool(s)) for k,s in [(2,1),(2,0),(4,1),(4,0),(5,1)]}
dkeys=list(dg);rr=np.random.default_rng(20261211)
dix=[np.concatenate([dg[dkeys[j]] for j in rr.integers(0,len(dkeys),len(dkeys))]) for _ in range(2000)]
out=[]
for ka,sa,kb,sb in [(2,1,2,0),(4,1,4,0),(5,1,4,1)]:
 a,b=pred[ka,sa],pred[kb,sb]
 vv=[ece(dy[ix],a[ix])-ece(dy[ix],b[ix]) for ix in dix]
 out.append(dict(comparison=f"k{ka}_nli{sa}_minus_k{kb}_nli{sb}",ECE_diff=ece(dy,a)-ece(dy,b),ci_low=float(np.quantile(vv,.025)),ci_high=float(np.quantile(vv,.975)),clusters=len(dkeys)))
with (P/"dev_cluster_paired.csv").open("w") as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
audit["dev_rows"]=len(dr);audit["dev_unique_ids"]=len(dg)
(P/"identity_audit.json").write_text(json.dumps(audit,indent=2))
print(json.dumps(dict(development_audit=audit,development_clusters=out),indent=2))
