"""Export existing B outputs and exact questions to a portable numeric archive.

Use only on the trusted original run. This reads existing torch/pickle outputs;
it performs no model inference and downloads nothing. The exported files can
be loaded with NumPy allow_pickle=False and ordinary JSON, without PyTorch.
"""
import argparse
import hashlib
import importlib.metadata
import json
import pickle
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export(run, out):
    if out.exists():
        raise FileExistsError(f'Export directory already exists: {out}')
    out.mkdir(parents=True)
    source_hashes = {}
    identities = {}
    mapping = {'dev': ('validation', 'Qwen3-4B-Instruct-2507-1000'),
               'test': ('train', 'Qwen3-4B-train-1000')}
    arrays = ['beam_lls', 'beam_lls_cleaned', 'ptrues', 'nlis', 'nvcs',
              'sc_nlis', 'dinco_confs', 'judge-probs']
    for split, (dataset_split, result_name) in mapping.items():
        result = run/'results/triviaqa'/result_name
        scores = {}
        for name in arrays:
            path = result/(name+('.pt' if name == 'judge-probs' else '.pth'))
            scores[name.replace('-', '_')] = torch.load(
                path, map_location='cpu', weights_only=True).detach().numpy()
            source_hashes[str(path.relative_to(run))] = digest(path)
        assert all(len(v) == 1000 for v in scores.values())
        np.savez_compressed(out/f'{split}_scores.npz', **scores)
        with np.load(out/f'{split}_scores.npz',allow_pickle=False) as check:
            for key, original in scores.items():
                assert check[key].dtype == original.dtype
                assert np.array_equal(check[key],original,equal_nan=True)
        strings = {}
        for name in ['beam_strs', 'beam_strs_cleaned', 'sampled_strs']:
            path = result/(name+'.pkl')
            with path.open('rb') as f:
                strings[name] = pickle.load(f)
            assert len(strings[name]) == 1000
            source_hashes[str(path.relative_to(run))] = digest(path)
        path = run/'data'/f'triviaqa_{dataset_split}.parquet'
        source_hashes[str(path.relative_to(run))] = digest(path)
        table = pq.read_table(path)
        indices = np.random.default_rng(17).permutation(len(table))[:1000]
        selected = table.take(indices).to_pylist()
        rows = []
        for i, (index, row) in enumerate(zip(indices, selected)):
            rows.append(dict(source_index=int(index), question_id=str(row['question_id']),
                question=row['question'], answer=row['answer'],
                candidates=strings['beam_strs_cleaned'][i],
                raw_beams=strings['beam_strs'][i],
                sampled_answers=strings['sampled_strs'][i]))
        with (out/f'{split}_rows.jsonl').open('w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        identities[split] = dict(rows=len(rows), unique_ids=len(set(r['question_id'] for r in rows)))
    files = {p.name:dict(bytes=p.stat().st_size,sha256=digest(p))
             for p in sorted(out.iterdir()) if p.is_file()}
    manifest = dict(format=1, purpose='Frozen-output reproduction of B analyses; no new LLM run',
        dataset='mandarjoshi/trivia_qa rc.nocontext', sampling_seed=17,
        selection='numpy default_rng(17).permutation(full split)[:1000], order retained',
        identities=identities, files=files, original_source_sha256=source_hashes,
        model='Qwen/Qwen3-4B-Instruct-2507',
        judge='meta-llama/Llama-3.1-8B-Instruct',
        nli='MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli',
        versions={p:importlib.metadata.version(p) for p in
                  ['numpy','scipy','scikit-learn','torch','transformers','pyarrow']},
        array_policy='Original numeric dtype, shape, padding and ordering preserved; no object arrays',
        answer_policy='Gold answer and aliases preserved; raw and cleaned candidates and samples retained')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(bytes=sum(p.stat().st_size for p in out.iterdir()),
                         identities=identities, files=files),indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    a=p.parse_args();export(a.run_dir,a.out_dir)
