"""Offline submission checks. No model inference, downloads or output overwrites."""
import ast
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '04_team/B/code'))
from b_shared_metrics import metrics

def table(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def close(a, b, tol, label):
    if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol):
        raise AssertionError(f'{label}: recomputed {a}, saved {b}')

def main():
    checks = []
    ap = ROOT / '04_team/A/member_A_full_results'
    ar = [json.loads(s) for s in (ap / 'test_predictions.jsonl').read_text().splitlines() if s.strip()]
    assert len(ar) == len({r['id'] for r in ar}) == 300
    train = [json.loads(s) for s in (ap / 'train_teacher.jsonl').read_text().splitlines() if s.strip()]
    dev = [json.loads(s) for s in (ap / 'dev_teacher.jsonl').read_text().splitlines() if s.strip()]
    assert len(train) == 800 and len(dev) == 200
    ids = [{r['id'] for r in rows} for rows in (train, dev, ar)]
    assert all(not ids[i] & ids[j] for i in range(3) for j in range(i))
    for saved in table(ap / 'final_metrics.csv'):
        method = saved['']
        result = metrics([int(r['y']) for r in ar], [float(r[method]) for r in ar])
        # A computes ECE/Brier in torch float32; allow its rounding difference.
        for k in ['ECE', 'Brier', 'AUROC', 'AUPRC', 'AURC']:
            close(result[k], saved[k], 3e-6, f'A {method} {k}')
    try:
        import numpy as np
    except ImportError:
        print('Optional NumPy array-ID check skipped (install NumPy to enable).')
    else:
        with np.load(ap / 'probe_features.npz', allow_pickle=False) as f:
            for key, rows in [('train', train), ('dev', dev), ('test', ar)]:
                assert f['X_'+key].shape == (len(rows), 2560)
                assert list(f[key+'_ids']) == [r['id'] for r in rows]
                assert np.isfinite(f['X_'+key]).all()
        checks.append('A probe features: shapes, finite values and train/dev/test IDs')
    checks.append('A: 800/200/300 rows, disjoint IDs and five reported metrics per method')
    cp = ROOT / '04_team/C'
    docs = json.loads((cp / 'document_qa_dataset.json').read_text())
    questions = [q for d in docs for q in d['questions']]
    assert len(docs) == 10 and len(questions) == 80
    assert len({q['question_id'] for q in questions}) == 80
    for d in docs:
        assert (cp / 'docs' / (d['document_id']+'.pdf')).is_file()
    with zipfile.ZipFile(cp / 'results/dinco_C_results.zip') as z:
        assert z.testzip() is None
        summary = list(csv.DictReader(io.StringIO(z.read('final/summary_by_fraction.csv').decode())))
        cohorts = {}
        compared = 0
        for frac in [10,25,50,100]:
            rows = list(csv.DictReader(io.StringIO(z.read(f'final/frac{frac:03d}.csv').decode())))
            assert len(rows) == len({r['id'] for r in rows}) == 80
            cohorts[frac] = {r['id'] for r in rows}
            for s in summary:
                fraction = float(s['doc_fraction'])
                if fraction not in (frac, frac/100):
                    continue
                compared += 1
                m = s['method']; result=metrics([int(float(r['correct'])) for r in rows],[float(r[m]) for r in rows])
                for key in ['ECE','Brier','AUROC','AUPRC']:
                    close(result[key],s[key],.0011,f'C {frac}% {m} {key}')
        assert all(v == cohorts[100] for v in cohorts.values())
        assert compared == 24, compared
    checks.append('C: ten PDFs, 80 questions and four paired 80-row result conditions')
    dp=ROOT/'04_team/D'
    dr=table(dp/'results/d_predictions_labelled.csv')
    assert len(dr)==120 and len({r['question_id'] for r in dr})==60
    for saved in table(dp/'results/d_calibration.csv'):
        rows=[r for r in dr if r['condition']==saved['condition']]
        label='y_truth' if saved['label']=='truth' else 'y_doc'
        result=metrics([int(r[label]) for r in rows],[float(r[saved['method']]) for r in rows])
        for k in ['ECE','Brier','AUROC']:
            close(result[k],saved[k],1e-9,f'D {saved["condition"]} {saved["label"]} {saved["method"]} {k}')
    checks.append('D: 60 paired questions and calibration under both label definitions')
    manifest=ROOT/'submission_manifest.json'
    if manifest.is_file():
        data=json.loads(manifest.read_text())
        for item in data['files']:
            p=ROOT/item['path']
            assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'], item['path']
        checks.append('Submission manifest: all supplied file hashes')
    deck=ROOT/'DiNCo_in_Practice.pptx'
    if deck.is_file():
        with zipfile.ZipFile(deck) as z:
            assert z.testzip() is None
            slides=[n for n in z.namelist() if n.startswith('ppt/slides/slide') and n.endswith('.xml') and '/_rels/' not in n]
            assert len(slides)==24
        checks.append('PowerPoint: 24 slides and valid ZIP CRC')
    for c in checks:print('PASS:',c)
    print('All available offline checks passed. No model inference was run.')

if __name__=='__main__':main()
