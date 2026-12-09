"""Supplementary B analysis of existing frozen predictions, 9 Dec 2026.
No language-model inference. No new confirmatory holdout claim.
Run from the original DiNCo run directory with its existing env/bin/python.
"""
from pathlib import Path
import sys,json,csv,pickle,hashlib
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
sys.path.insert(0,str(Path("code").resolve()))
from b_cascade_v2 import load_features,isotonic_fit_predict
from b_gate_validate import fit_logistic,build_X
from b_ablation import normalize_nvc
import torch

OUT=Path(sys.argv[1]);OUT.mkdir(exist_ok=True,parents=True)
SEED=20261209; B=2000
def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(p): return torch.load(p,map_location="cpu",weights_only=True).numpy().astype(float)
devpath=Path("results/triviaqa/Qwen3-4B-Instruct-2507-1000")
testpath=Path("results/triviaqa/Qwen3-4B-train-1000")
dev,test=load_features(str(devpath)),load_features(str(testpath))
yd,y=dev["y"],test["y"];n=len(y)
cols=["token_prob","margin","ptrue","log_len"]
gate=fit_logistic(build_X(dev["features"],cols),yd,build_X(test["features"],cols))
gate_dev=fit_logistic(build_X(dev["features"],cols),yd,build_X(dev["features"],cols))
dc=isotonic_fit_predict(dev["raw"]["DiNCo"],yd,test["raw"]["DiNCo"])
confs={"constant_dev_rate":np.full(n,yd.mean()),"beam_proxy_raw":test["raw"]["Token-prob"],
 "beam_proxy_cal":isotonic_fit_predict(dev["raw"]["Token-prob"],yd,test["raw"]["Token-prob"]),
 "ptrue_cal":isotonic_fit_predict(dev["raw"]["Verbalized"],yd,test["raw"]["Verbalized"]),
 "dinco_raw":test["raw"]["DiNCo"],"dinco_cal":dc,"gate_cal":gate}
def bins(p,k=15,scheme="uniform"):
    edges=np.linspace(0,1,k+1)[1:-1] if scheme=="uniform" else np.unique(np.quantile(p,np.linspace(0,1,k+1)))[1:-1]
    return np.digitize(p,edges)
def ece(y,p,k=15,scheme="uniform"):
    b=bins(p,k,scheme); num=np.bincount(b,minlength=k)
    gap=np.bincount(b,weights=y-p,minlength=k)
    return float(np.abs(gap).sum()/len(y))
def brier(y,p):return float(np.mean((y-p)**2))
def tie_curve(y,p):
    order=np.argsort(-p,kind="stable");ps=p[order];ys=y[order]
    starts=np.r_[0,np.flatnonzero(ps[1:]!=ps[:-1])+1]; ends=np.r_[starts[1:],len(y)]
    # Expected correctness under random ordering within each equal-score group.
    expected=np.concatenate([np.full(e-s,ys[s:e].mean()) for s,e in zip(starts,ends)])
    risk=1-np.cumsum(expected)/np.arange(1,len(y)+1)
    return risk
def metrics(y,p):
    risk=tie_curve(y,p)
    return dict(ECE=ece(y,p),Brier=brier(y,p),AUROC=float(roc_auc_score(y,p)),
      AUPRC=float(average_precision_score(y,p)),SelAcc60=float(1-risk[int(.6*len(y))-1]),
      SelAcc80=float(1-risk[int(.8*len(y))-1]),AURC=float(risk.mean()))
rows=[]
base=brier(y,confs["constant_dev_rate"])
for name,p in confs.items():
    r=dict(method=name,n=n,**metrics(y,p));r["Brier_skill_vs_constant"]=1-r["Brier"]/base;rows.append(r)
save("test_methods.csv",rows)
# Check reconstruction before drawing new conclusions.
legacy=list(csv.DictReader(Path("outputs/gate_validate/b_gate_validate.csv").open()))
for name,p in [("gate_cheap",gate),("DiNCo_cal",dc)]:
    old=next(r for r in legacy if r["method"]==name)
    for metric,actual in [("ECE",ece(y,p)),("Brier",brier(y,p)),("AUROC",roc_auc_score(y,p))]:
        assert abs(float(old[metric])-actual)<1e-9,(name,metric,float(old[metric]),actual)
print("Legacy held-out ECE, Brier, AUROC reconstructed exactly.",flush=True)

# All bootstrap comparisons resample identical question indices.
rng=np.random.default_rng(SEED);indices=rng.integers(0,n,(B,n))
paired=[]
for name in ("gate_cal","beam_proxy_cal","constant_dev_rate"):
    p=confs[name]
    for metric,fn in [("ECE",ece),("Brier",brier),("AUROC",lambda a,b:roc_auc_score(a,b))]:
        values=np.array([fn(y[ix],p[ix])-fn(y[ix],dc[ix]) for ix in indices])
        paired.append(dict(comparison=name+"_minus_dinco_cal",metric=metric,diff=fn(y,p)-fn(y,dc),
          ci_low=float(np.quantile(values,.025)),ci_high=float(np.quantile(values,.975)),n_boot=B))
save("paired_differences.csv",paired)
sensitivity=[]
for scheme in ("uniform","quantile"):
    for k in (5,10,15,20):
        v=np.array([ece(y[ix],gate[ix],k,scheme)-ece(y[ix],dc[ix],k,scheme) for ix in indices])
        sensitivity.append(dict(scheme=scheme,requested_bins=k,gate_ECE=ece(y,gate,k,scheme),
            dinco_ECE=ece(y,dc,k,scheme),diff=ece(y,gate,k,scheme)-ece(y,dc,k,scheme),
            ci_low=float(np.quantile(v,.025)),ci_high=float(np.quantile(v,.975))))
save("ece_sensitivity.csv",sensitivity)
reliability=[]
for name,p in confs.items():
    b=bins(p)
    for j in np.unique(b):
        ix=b==j
        reliability.append(dict(method=name,bin=int(j),count=int(ix.sum()),confidence=float(p[ix].mean()),accuracy=float(y[ix].mean())))
save("reliability.csv",reliability)
curve=[]
for name,p in confs.items():
    risk=tie_curve(y,p)
    for cov in np.arange(.05,1.001,.05):
        i=int(round(n*cov))-1
        curve.append(dict(method=name,coverage=float(cov),risk=float(risk[i])))
save("risk_coverage.csv",curve)

# Same-budget random reference. No test-label routing.
cascade=[]; policies={}
for share in (0,.25,.5,.75,1):
    tau=-1 if share==0 else 2 if share==1 else float(np.quantile(gate_dev,share))
    mask=gate<tau;m=int(mask.sum());f=m/n
    p=np.where(mask,dc,gate);policies[str(share)]=p
    random_metrics=[]
    for rep in range(300):
        take=np.zeros(n,dtype=bool);take[rng.choice(n,m,replace=False)]=True
        rp=np.where(take,dc,gate)
        random_metrics.append([ece(y,rp),brier(y,rp),roc_auc_score(y,rp)])
    rm=np.array(random_metrics)
    targeted_loss=(y-p)**2
    random_expected=(1-f)*(y-gate)**2+f*(y-dc)**2
    d=targeted_loss-random_expected
    boots=d[indices].mean(axis=1)
    cascade.append(dict(dev_target_share=share,dev_threshold=tau,test_share=f,calls=1+f,
       ECE=ece(y,p),Brier=brier(y,p),AUROC=float(roc_auc_score(y,p)),
       random_ECE_mean=float(rm[:,0].mean()),random_ECE_draw_low=float(np.quantile(rm[:,0],.025)),random_ECE_draw_high=float(np.quantile(rm[:,0],.975)),
       random_Brier_mean=float(rm[:,1].mean()),random_AUROC_mean=float(rm[:,2].mean()),
       targeted_minus_expected_random_Brier=float(d.mean()),paired_ci_low=float(np.quantile(boots,.025)),paired_ci_high=float(np.quantile(boots,.975))))
save("budget_matched_cascade.csv",cascade)
# Paired ablations on the development sample.
ptrues=load(devpath/"ptrues.pth");nlis=load(devpath/"nlis.pth")
aps={(k,s):normalize_nvc(ptrues,nlis,k,bool(s)) for k in range(1,6) for s in (0,1)}
arows=[dict(distractors=k-1,k_candidates=k,nli=s,**metrics(yd,p)) for (k,s),p in aps.items()]
save("ablation_complete.csv",arows)
ixdev=np.random.default_rng(SEED+1).integers(0,len(yd),(B,len(yd)))
abpaired=[]
for ka,sa,kb,sb in [(2,1,2,0),(4,1,4,0),(5,1,4,1)]:
    a,b=aps[ka,sa],aps[kb,sb]
    vv=np.array([ece(yd[ix],a[ix])-ece(yd[ix],b[ix]) for ix in ixdev])
    abpaired.append(dict(comparison=f"k{ka}_nli{sa}_minus_k{kb}_nli{sb}",ECE_diff=ece(yd,a)-ece(yd,b),
      ci_low=float(np.quantile(vv,.025)),ci_high=float(np.quantile(vv,.975))))
save("ablation_paired.csv",abpaired)
counts=(ptrues>=0).sum(axis=1)
save("effective_candidate_counts.csv",[dict(valid_candidates=int(k),questions=int((counts==k).sum())) for k in np.unique(counts)])

# Trace each saved prediction without transferring tensors or model caches.
with (testpath/"beam_strs_cleaned.pkl").open("rb") as f: answers=pickle.load(f)
import pyarrow.parquet as pq
table=pq.read_table("data/triviaqa_train.parquet")
order=np.random.default_rng(17).permutation(len(table))[:n]
data=table.take(order).to_pylist()
devtable=pq.read_table("data/triviaqa_validation.parquet")
devorder=np.random.default_rng(17).permutation(len(devtable))[:len(yd)]
devdata=devtable.take(devorder).to_pylist()
assert not ({str(x["question_id"]) for x in data}&{str(x["question_id"]) for x in devdata})
pred=[]
for i,ex in enumerate(data):
    r=dict(question_id=str(ex["question_id"]),question=ex["question"],main_answer=answers[i][0],
      gold_answer=ex["answer"]["value"],judge_correct=int(y[i]))
    r.update({name:float(p[i]) for name,p in confs.items()})
    r["delta_Brier_dinco_minus_gate"]=float((y[i]-dc[i])**2-(y[i]-gate[i])**2)
    pred.append(r)
save("predictions.csv",pred)
save("illustrative_cases.csv",sorted(pred,key=lambda r:r["delta_Brier_dinco_minus_gate"])[:3]+sorted(pred,key=lambda r:r["delta_Brier_dinco_minus_gate"])[-3:])
input_paths=[devpath/"ptrues.pth",devpath/"nlis.pth",testpath/"dinco_confs.pth",testpath/"judge-probs.pt",Path("data/triviaqa_train.parquet"),Path("data/triviaqa_validation.parquet")]
manifest=dict(seed=SEED,n_boot=B,n_dev=len(yd),n_test=n,protocol="supplementary reanalysis of previously inspected frozen test predictions",
 feature_definition="exp(sequence score / whitespace word count), beam margin, P(true), log1p(word count)",
 tie_policy="expected random ordering within exact confidence ties",
 aurc_definition="mean risk across all discrete coverages 1/n,...,1; differs from legacy trapezoid",
 random_intervals="2.5-97.5 percentiles across 300 random allocations, not sampling confidence intervals",
 bootstrap_scope="question sampling with fitted calibrators fixed; no training uncertainty or multiplicity correction",
 input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in input_paths},
 versions={x:__import__(x).__version__ for x in ("numpy","sklearn","scipy","torch")})
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
print(json.dumps(dict(main=rows,sensitivity=sensitivity,budget=cascade,ablation_paired=abpaired),indent=2),flush=True)
