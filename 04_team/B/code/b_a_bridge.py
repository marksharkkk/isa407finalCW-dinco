"""B analyses directly on A's exported frozen predictions; no model inference.

python b_a_bridge.py --a-export /path/to/member_A/full --out-dir /path/to/final
Requires test_predictions.jsonl, dev_teacher.jsonl and run_config.json.
This raw token-confidence cascade needs no correctness labels for fitting.
It is separate from B's supervised calibrated-gate extension.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from b_ablation import normalize_nvc
from b_shared_metrics import metrics


def save(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(source, out):
    required = ['test_predictions.jsonl', 'dev_teacher.jsonl', 'run_config.json']
    for name in required:
        if not (source/name).is_file():
            raise FileNotFoundError(f'A frozen export required: {source/name}')
    config = json.loads((source/'run_config.json').read_text())
    for key, expected in [('model', 'Qwen/Qwen3-4B-Instruct-2507'),
                          ('seed', 17), ('beams', 5), ('samples', 5),
                          ('max_new_tokens', 100), ('mode', 'full')]:
        if config.get(key) != expected:
            raise ValueError(f'Unexpected A setting {key}: {config.get(key)!r}')
    test, dev = (read_rows(source/name) for name in required[:2])
    if len(test) != 300 or len(dev) != 200:
        raise ValueError('Full A export must contain 300 test and 200 dev rows')
    test_ids = [r['id'].split(':', 1)[-1] for r in test]
    dev_ids = [r['id'].split(':', 1)[-1] for r in dev]
    if len(set(test_ids)) != 300 or len(set(dev_ids)) != 200 or set(test_ids)&set(dev_ids):
        raise ValueError('Duplicate IDs or dev/test leakage')
    for r in test:
        if int(r['y']) != int(float(r['judge_p']) > .5):
            raise ValueError('Judge label does not match A judge probability')
        if abs(float(r['dinco'])-(float(r['nvc'])+float(r['self_consistency']))/2) > 1e-5:
            raise ValueError('DiNCo reconstruction mismatch')
    y = [int(r['y']) for r in test]
    names = ['verbalized', 'self_consistency', 'token_prob', 'nvc', 'dinco']
    if all('probe' in r for r in test):
        names.append('probe')
    endpoints = [dict(method=m, **metrics(y, [float(r[m]) for r in test])) for m in names]
    gate = np.array([float(r['token_prob']) for r in test])
    teacher = np.array([float(r['dinco']) for r in test])
    dev_gate = np.array([float(r['token_prob']) for r in dev])
    for a in (gate, teacher, dev_gate):
        if not np.isfinite(a).all() or ((a<0)|(a>1)).any():
            raise ValueError('Invalid confidence values')
    budget = []
    rng = np.random.default_rng(20261209)
    for share in (0, .25, .5, .75, 1):
        tau = -1 if share == 0 else 2 if share == 1 else float(np.quantile(dev_gate, share))
        mask = gate < tau
        p = np.where(mask, teacher, gate)
        m = int(mask.sum())
        random_metrics = []
        for _ in range(300):
            take = np.zeros(len(y), bool)
            take[rng.choice(len(y), m, replace=False)] = True
            random_metrics.append(metrics(y, np.where(take, teacher, gate)))
        # Counts include the gate, plus full teacher scoring on escalated rows.
        # Latency is a replay estimate from A's measured stages, not a live cascade run.
        row = dict(dev_target_share=share, threshold=tau, actual_share=float(mask.mean()),
                   **metrics(y, p),
                   confidence_llm_invocations=1+2*float(mask.mean()),
                   end_to_end_llm_invocations_fixed_beam=2+2*float(mask.mean()),
                   confidence_llm_sequences=float(np.mean([
                       1+int(z)*(r['n_candidates']+5) for r,z in zip(test,mask)])),
                   replay_confidence_seconds=float(np.mean([
                       r['feature_seconds']+int(z)*r['teacher_extra_seconds'] for r,z in zip(test,mask)])),
                   random_ECE_mean=float(np.mean([r['ECE'] for r in random_metrics])),
                   random_Brier_mean=float(np.mean([r['Brier'] for r in random_metrics])))
        budget.append(row)
    ablations = []
    for k in range(1,6):
        for use_nli in (False, True):
            ps = []
            for r in test:
                pt = np.asarray(r['candidate_ptrue'], float)[None, :]
                nl = np.asarray(r['candidate_nli'], float)[None, :]
                ps.append(float(normalize_nvc(pt,nl,min(k,pt.shape[1]),use_nli)[0]))
            if k == 5 and use_nli:
                if not np.allclose(ps, [r['nvc'] for r in test], atol=1e-5):
                    raise ValueError('Full NVC reconstruction differs from A export')
                # Preserve original floating-point ties at the unablated endpoint.
                ps = [float(r['nvc']) for r in test]
            ablations.append(dict(max_distractors=k-1,nli=int(use_nli),**metrics(y,ps)))
    # Write results only after validating the complete input and reconstruction.
    out.mkdir(parents=True,exist_ok=True)
    save(out/'endpoints.csv',endpoints)
    save(out/'cascade.csv',budget)
    save(out/'ablation.csv',ablations)
    (out/'manifest.json').write_text(json.dumps(dict(
        status='completed', protocol='B directly reuses A frozen answers, scores and Qwen judge labels',
        n_test=len(test),n_dev=len(dev), label='A Qwen judge',
        gate='true answer-token geometric-mean probability from A; raw, not supervised calibrated gate',
        thresholds='development token-confidence quantiles, no test labels',
        replay_latency='sum of A measured scoring stages; includes extra gate forward; not live timing',
        cost='confidence-only and fixed-beam end-to-end LLM invocations; NLI excluded from LLM counts',
        full_teacher_reference='2 confidence LLM invocations; 3 with shared beam generation',
        inference='none', test_ids=test_ids, dev_ids=dev_ids,
        sha256={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in required}),indent=2))
    print(f'PASS: A/B bridge on {len(test)} common frozen test predictions')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a-export',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    a=p.parse_args()
    run(a.a_export,a.out_dir)
