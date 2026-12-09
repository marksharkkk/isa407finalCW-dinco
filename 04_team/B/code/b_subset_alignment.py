"""Audit B's frozen predictions on A's documented validation selection rule.

This is NOT reuse of A's exported predictions and does NOT use A's Qwen judge.
It uses the shared deterministic question-selection rule and A-style gold-alias
labels. Original B SC sampling differs; no cross-member performance ranking.
Run in B's original run directory, with existing numpy/torch/pyarrow installed.
"""
import argparse
import csv
import hashlib
import json
import re
import string
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from b_ablation import normalize_nvc
from b_cascade_v2 import load_features, load_tensor
from b_shared_metrics import metrics


def norm(s):
    s=str(s).lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())


def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main(run,out):
    import pickle
    parquet=run/'data/triviaqa_validation.parquet'
    table=pq.read_table(parquet)
    order=np.random.default_rng(17).permutation(len(table))
    sample=table.take(order[:1000]).to_pylist()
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
    result=run/'results/triviaqa/Qwen3-4B-Instruct-2507-1000'
    test=load_features(str(result))
    with (result/'beam_strs_cleaned.pkl').open('rb') as f:answers=pickle.load(f)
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
    pt=load_tensor(str(result/'ptrues.pth'));nl=load_tensor(str(result/'nlis.pth'))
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
    train=load_features(str(run/'results/triviaqa/Qwen3-4B-train-1000'))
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
        parquet_sha256=hashlib.sha256(parquet.read_bytes()).hexdigest()),indent=2))
    print(json.dumps(dict(endpoints=endpoint,cascade=budget),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True)
    a=p.parse_args();main(a.run_dir,a.out_dir)
