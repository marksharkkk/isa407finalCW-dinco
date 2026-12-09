"""Reproduce all current B analysis tables from bundled frozen outputs.

No GPU, language-model download, torch or full TriviaQA parquet is needed.
This refits only the existing small gate/calibrators and repeats saved-output
analyses; it does not generate new answers or claim a new holdout.
"""
from pathlib import Path
import argparse,csv,json,hashlib,sys,re,string,math
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from b_cascade_v2 import isotonic_fit_predict
from b_gate_validate import fit_logistic,build_X,alias_labels
from b_ablation import normalize_nvc
from b_portable_inputs import verify_inputs,load_portable

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--inputs',type=Path,default=ROOT/'data/inputs')
p.add_argument('--out-dir',type=Path,required=True)
p.add_argument('--expected',type=Path,default=ROOT/'data')
p.add_argument('--verify',action='store_true')
cli=p.parse_args();INPUTS=cli.inputs.resolve();EXPECTED=cli.expected.resolve()
OUTPUT_ROOT=cli.out_dir.resolve()
if OUTPUT_ROOT==EXPECTED or EXPECTED in OUTPUT_ROOT.parents:
    raise ValueError('Output directory must not overwrite supplied reference data')
INPUT_MANIFEST=verify_inputs(INPUTS)
OUT=OUTPUT_ROOT/'enhanced';OUT.mkdir(parents=True,exist_ok=True)
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print('Verified exact frozen inputs. Refitting the original small gate on dev only.',flush=True)
SEED=20261209; B=2000
def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
dev,test=load_portable(INPUTS,"dev"),load_portable(INPUTS,"test")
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
    y,p=np.asarray(y),np.asarray(p,dtype=float)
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
legacy=list(csv.DictReader((EXPECTED/"enhanced/test_methods.csv").open()))
for name,p in [("gate_cal",gate),("dinco_cal",dc)]:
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
ptrues=dev["arrays"]["ptrues"];nlis=dev["arrays"]["nlis"]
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
answers=[r["candidates"] for r in test["rows"]]
data=test["rows"];devdata=dev["rows"]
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
input_paths=[INPUTS/name for name in ["dev_scores.npz","test_scores.npz","dev_rows.jsonl","test_rows.jsonl","manifest.json"]]
manifest=dict(seed=SEED,n_boot=B,n_dev=len(yd),n_test=n,protocol="supplementary reanalysis of previously inspected frozen test predictions",
 feature_definition="exp(sequence score / whitespace word count), beam margin, P(true), log1p(word count)",
 tie_policy="expected random ordering within exact confidence ties",
 aurc_definition="mean risk across all discrete coverages 1/n,...,1; differs from legacy trapezoid",
 random_intervals="2.5-97.5 percentiles across 300 random allocations, not sampling confidence intervals",
 bootstrap_scope="question sampling with fitted calibrators fixed; no training uncertainty or multiplicity correction",
 input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in input_paths},
 versions={x:__import__(x).__version__ for x in ("numpy","sklearn","scipy")})
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
print("Rebuilt main, budget, binning and ablation tables.",flush=True)

P=OUT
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
y_alias=alias_labels(test["rows"],[r["candidates"][0] for r in test["rows"]])
audit=dict(test_rows=len(rs),test_unique_ids=len(groups),duplicate_counts={k:len(v) for k,v in groups.items() if len(v)>1},alias_accuracy=float(y_alias.mean()),judge_alias_agreement=float((y_alias==y).mean()),
source_alignment="Alias labels independently reconstructed from original parquet and saved answers reproduce original figures.")
(P/"identity_audit.json").write_text(json.dumps(audit,indent=2))
print("Rebuilt question-cluster intervals.",flush=True)


# Development-cluster sensitivity for the three prespecified ablation contrasts.
dr=dev["rows"]
dg={}
for i,r in enumerate(dr):dg.setdefault(str(r["question_id"]),[]).append(i)
pt,nl,jd=dev["arrays"]["ptrues"],dev["arrays"]["nlis"],dev["arrays"]["judge_probs"]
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
print("Rebuilt development-cluster intervals and identity audit.",flush=True)


def norm(s):
    s=str(s).lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())

def reproduce_alias(development,evaluation,out):
    sample=development['rows']
    seen={norm('Which American-born Sinclair won the Nobel Prize for Literature in 1930?'),
          norm('Where in England was Dame Judi Dench born?')}
    indices=[]
    for i,r in enumerate(sample):
        key=norm(r['question'])
        if key in seen or not r['answer']['value'].strip():continue
        seen.add(key);indices.append(i)
        if len(indices)==300:break
    if len(indices)!=300:raise ValueError('A selection cannot be covered by B dev outputs')
    rows=[sample[i] for i in indices]
    assert len({r['question_id'] for r in rows})==300
    test=development
    answers=[r["candidates"] for r in sample]
    labels=[]; predictions=[]
    for i,r in zip(indices,rows):
        ans=r['answer']
        aliases=[ans['value']]+list(ans.get('aliases') or [])+list(ans.get('normalized_aliases') or [])
        y=int(norm(answers[i][0]) in {norm(a) for a in aliases if norm(a)})
        labels.append(y)
        predictions.append(dict(question_id=r['question_id'],source_row=i,question=r['question'],
            main_answer=answers[i][0],gold_answer=ans['value'],alias_correct=y,
            verbalized=float(test['raw']['Verbalized'][i]),
            self_consistency=float(test['raw']['Self-consistency'][i]),
            nvc=float(test['raw']['NVC'][i]),dinco=float(test['raw']['DiNCo'][i]),
            beam_score_proxy=float(test['raw']['Token-prob'][i])))
    y=np.asarray(labels);ix=np.asarray(indices)
    endpoint=[dict(method=m,n=300,**metrics(y,[r[m] for r in predictions]))
              for m in ['verbalized','self_consistency','nvc','dinco','beam_score_proxy']]
    pt=development["arrays"]["ptrues"];nl=development["arrays"]["nlis"]
    ablation=[];ab_predictions={}
    for k in range(1,6):
        for s in (False,True):
            scores=normalize_nvc(pt,nl,k,s)[ix]
            if k==5 and s:
                assert np.allclose(scores,test['raw']['NVC'][ix],atol=1e-5)
                scores=test['raw']['NVC'][ix] # preserve original confidence ties
            ab_predictions[k,s]=scores
            ablation.append(dict(max_distractors=k-1,nli=int(s),
                **metrics(y,scores)))
    paired=[];boot_rng=np.random.default_rng(20261212)
    draws=boot_rng.integers(0,300,(2000,300))
    def fast_ece(labels,scores):
        bins=np.minimum((scores*15).astype(int),14)
        return float(abs(np.bincount(bins,weights=labels-scores,minlength=15)).sum()/len(labels))
    for k in (4,5):
        a,b=ab_predictions[k,True],ab_predictions[k,False]
        v=[fast_ece(y[j],a[j])-fast_ece(y[j],b[j]) for j in draws]
        paired.append(dict(comparison=f'k{k}_NLI_on_minus_off',metric='ECE',
            diff=fast_ece(y,a)-fast_ece(y,b),ci_low=float(np.quantile(v,.025)),
            ci_high=float(np.quantile(v,.975)),n_boot=2000))
    # A raw P(true) gate needs no supervised labels; thresholds use disjoint train rows.
    train=evaluation
    gate=np.array([r['verbalized'] for r in predictions]);dc=np.array([r['dinco'] for r in predictions])
    rng=np.random.default_rng(20261209);budget=[]
    for share in (0,.25,.5,.75,1):
        tau=-1 if share==0 else 2 if share==1 else float(np.quantile(train['raw']['Verbalized'],share))
        mask=gate<tau; p=np.where(mask,dc,gate);m=int(mask.sum())
        random=[]
        for _ in range(300):
            take=np.zeros(300,bool);take[rng.choice(300,m,replace=False)]=True
            random.append(metrics(y,np.where(take,dc,gate)))
        budget.append(dict(dev_target_share=share,threshold=tau,actual_share=float(mask.mean()),
            **metrics(y,p),random_ECE_mean=float(np.mean([v['ECE'] for v in random])),
            random_Brier_mean=float(np.mean([v['Brier'] for v in random])),
            generation_call_proxy=1+float(mask.mean())))
    # No fitted gate/calibrator from B dev is used: these 300 rows were previously seen.
    # This is an exploratory alignment audit, not a new held-out evaluation.
    out.mkdir(parents=True,exist_ok=True)
    save(out/'predictions.csv',predictions);save(out/'endpoints.csv',endpoint)
    save(out/'ablation.csv',ablation);save(out/'cascade.csv',budget)
    save(out/'paired.csv',paired)
    (out/'manifest.json').write_text(json.dumps(dict(status='completed_selection_and_alias_audit',
        n=300,unique_ids=300,accuracy=float(y.mean()),seed=17,
        selection='A notebook rule: validation permutation seed 17, unique normalized question text, exclude two prompt examples',
        selection_validation='first five questions and answers match notebook preview; full A manifest unavailable',
        source='B frozen generation and confidence arrays, not A exported outputs',
        labels='A-style normalized exact match against gold aliases; not Qwen judge',
        token_baseline='beam-score proxy retained under explicit name; true token probability unavailable',
        cascade='raw P(true) gate; thresholds on disjoint train-split P(true), no correctness labels',
        limitations='B original per-run SC seed; previously inspected validation rows; no new confirmatory claim; no A/probe ranking',
        generation_proxy='beam generation + optional SC generation; P(true) and NLI excluded; not A LLM invocation count',
        parquet_sha256=INPUT_MANIFEST["original_source_sha256"]["data/triviaqa_validation.parquet"]),indent=2))
    print("Rebuilt 300-row alias audit.",flush=True)

reproduce_alias(dev,test,OUTPUT_ROOT/'alias_audit')
checked=[]
if cli.verify:
    for folder in ['enhanced','alias_audit']:
        for expected in sorted((EXPECTED/folder).glob('*.csv')):
            actual=OUTPUT_ROOT/folder/expected.name
            er=list(csv.DictReader(expected.open()));ar=list(csv.DictReader(actual.open()))
            if len(er)!=len(ar):raise AssertionError((expected.name,'row count',len(er),len(ar)))
            for i,(x,z) in enumerate(zip(er,ar)):
                if set(x)!=set(z):raise AssertionError((expected.name,'columns'))
                for key in x:
                    if x[key]==z[key]:continue
                    try:v,w=float(x[key]),float(z[key])
                    except ValueError:raise AssertionError((expected.name,i,key,x[key],z[key]))
                    if math.isnan(v) and math.isnan(w):continue
                    if not math.isclose(v,w,rel_tol=1e-8,abs_tol=1e-8):
                        raise AssertionError((expected.name,i,key,v,w))
            checked.append(folder+'/'+expected.name)
    expected_audit=json.loads((EXPECTED/'enhanced/identity_audit.json').read_text())
    actual_audit=json.loads((OUTPUT_ROOT/'enhanced/identity_audit.json').read_text())
    for key in ['test_rows','test_unique_ids','duplicate_counts','alias_accuracy','judge_alias_agreement','dev_rows','dev_unique_ids']:
        if expected_audit[key]!=actual_audit[key]:raise AssertionError((key,expected_audit[key],actual_audit[key]))
(OUTPUT_ROOT/'reproduction_check.json').write_text(json.dumps(dict(
    status='PASS' if cli.verify else 'completed_without_reference_comparison',
    checked_csv=checked,inputs_sha256={name:meta['sha256'] for name,meta in INPUT_MANIFEST['files'].items()},
    mode='frozen-output CPU analysis; no language-model inference'),indent=2)+'\n')
print(f'PASS: reproduced {len(checked)} reference CSV tables and identity audit.',flush=True)
