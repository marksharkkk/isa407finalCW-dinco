"""Verify frozen-prediction metrics with Python standard library only."""
from pathlib import Path
from itertools import groupby
from b_shared_metrics import metrics
import csv,math
P=Path(__file__).resolve().parents[1]
data=list(csv.DictReader((P/"data/enhanced/predictions.csv").open()))
summaries=list(csv.DictReader((P/"data/enhanced/test_methods.csv").open()))
def measure(y,p):
 n=len(y); ece=0.
 for b in range(15):
  group=[i for i,x in enumerate(p) if min(int(x*15),14)==b]
  if group:ece+=abs(sum(y[i]-p[i] for i in group))/n
 brier=sum((a-b)**2 for a,b in zip(y,p))/n
 ordered=sorted(zip(p,y))
 rank_sum=0.;start=1
 for conf,gr in groupby(ordered,key=lambda z:z[0]):
  labels=[z[1] for z in gr];rank_sum+=sum(labels)*(start+(len(labels)-1)/2);start+=len(labels)
 pos=sum(y);neg=n-pos
 auc=(rank_sum-pos*(pos+1)/2)/(pos*neg)
 total=0.;risk=[]
 for conf,gr in groupby(sorted(zip(p,y),reverse=True),key=lambda z:z[0]):
  labels=[z[1] for z in gr];avg=sum(labels)/len(labels)
  for _ in labels:total+=avg;risk.append(1-total/(len(risk)+1))
 return dict(ECE=ece,Brier=brier,AUROC=auc,SelAcc60=1-risk[round(.6*n)-1],SelAcc80=1-risk[round(.8*n)-1],AURC=sum(risk)/n)
y=[int(r["judge_correct"]) for r in data]
assert len(data)==1000 and len({r["question_id"] for r in data})==997
for r in summaries:
 m=r["method"];p=[float(x[m]) for x in data]
 v=metrics(y,p)
 for key,value in v.items():assert abs(value-float(r[key]))<1e-10,(m,key,value,r[key])
 print(m,"PASS")
# Specific invariants prevent arbitrary tie ordering from generating skill.
v=measure(y,[.48]*len(y))
assert abs(v["AUROC"]-.5)<1e-12 and abs(v["SelAcc60"]-sum(y)/len(y))<1e-12
print("PASS: 7 methods, 7 metrics each; constant-score tie invariants.")
