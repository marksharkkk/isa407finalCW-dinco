"""Load B's portable frozen arrays; no model, pickle or torch dependency."""
import hashlib
import json
from pathlib import Path

import numpy as np


def read_rows(path):
    # JSON strings can contain Unicode separators which str.splitlines()
    # treats as line breaks. JSONL records are separated by ASCII newlines.
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(s) for s in f if s.strip()]


def verify_inputs(folder):
    folder=Path(folder)
    manifest=json.loads((folder/'manifest.json').read_text())
    for name, metadata in manifest['files'].items():
        data=(folder/name).read_bytes()
        if len(data)!=metadata['bytes'] or hashlib.sha256(data).hexdigest()!=metadata['sha256']:
            raise ValueError(f'Input integrity check failed: {name}')
    dev=read_rows(folder/'dev_rows.jsonl');test=read_rows(folder/'test_rows.jsonl')
    if {r['question_id'] for r in dev}&{r['question_id'] for r in test}:
        raise ValueError('Development and evaluation IDs overlap')
    return manifest


def load_portable(folder, split):
    folder=Path(folder)
    with np.load(folder/f'{split}_scores.npz',allow_pickle=False) as f:
        arrays={key:f[key].astype(float) for key in f.files}
    rows=read_rows(folder/f'{split}_rows.jsonl')
    n=len(rows)
    if n!=1000 or any(len(a)!=n for a in arrays.values()):
        raise ValueError('Frozen rows and scores are misaligned')
    lengths=np.array([max(1,len(r['candidates'][0].split())) for r in rows],float)
    lls=arrays['beam_lls_cleaned'];pt=arrays['ptrues'];judge=arrays['judge_probs']
    proxy=np.clip(np.exp(np.clip(lls[:,0]/lengths,-50.,0.)),0.,1.)
    margin=lls[:,0]-lls[:,1]
    margin=np.where(np.isfinite(margin),margin,np.nanmedian(margin))
    sc=np.mean(np.concatenate([arrays['sc_nlis'],np.ones((n,1))],axis=1)>.9,axis=1)
    return dict(n=n,y=(judge[:,0]>judge[:,1]).astype(int),rows=rows,arrays=arrays,
        features=dict(token_prob=proxy,margin=margin,ptrue=np.clip(pt[:,0],0,1),log_len=np.log1p(lengths)),
        raw={'Verbalized':np.clip(pt[:,0],0,1),'Self-consistency':np.clip(sc,0,1),
             'NVC':np.clip(arrays['nvcs'],0,1),'DiNCo':np.clip(arrays['dinco_confs'],0,1),
             'Token-prob':proxy})
