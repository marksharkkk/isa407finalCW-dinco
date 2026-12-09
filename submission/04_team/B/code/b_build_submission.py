"""Assemble only B's required reproduction materials, preserving relative paths."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FILES=['requirements-analysis.txt']
FILES += ['code/'+name for name in [
    'b_reproduce.py','b_portable_inputs.py','b_shared_metrics.py','b_ablation.py',
    'b_analysis.py','b_cascade_v2.py','b_gate_validate.py','b_verify_frozen.py',
    'b_export_inputs.py','b_build_submission.py','test_shared_metrics.py']]
DIRECTORIES=['code/original_inference','data','figures','slides']
SLIDES={'B_frames.tex','main.tex'} # The group supplies one final deck, not B's preview.


def build(dest):
    dest=dest.resolve()
    if dest==ROOT or ROOT in dest.parents:
        raise ValueError('Destination must be outside the source B folder')
    if dest.exists():
        raise FileExistsError(f'Refusing to overwrite an existing snapshot: {dest}')
    paths=[ROOT/name for name in FILES]
    for folder in DIRECTORIES:
        paths += [p for p in (ROOT/folder).rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts
                  and (folder!='slides' or p.name in SLIDES)]
    for p in paths:
        if not p.is_file():raise FileNotFoundError(p)
    dest.mkdir(parents=True)
    for p in paths:
        target=dest/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,target)
    (dest/'README.md').write_text('''# Part B: component and budget analysis

Contribution: candidate-count/NLI ablations, confidence gates and cascades,
equal-budget controls, calibration/selective metrics and statistical audits.

This is the B component of the group submission. Keep `04_team/B/` together.
From the submission root, run the standard-library quick checks:

```bash
python 04_team/B/code/b_verify_frozen.py
python 04_team/B/code/test_shared_metrics.py
```

For full CPU analysis, use Python 3.11 and the three pinned packages in
`requirements-analysis.txt`, then run:

```bash
python 04_team/B/code/b_reproduce.py --out-dir reproduced_B --verify
```

No GPU, model weights, PyTorch or full source dataset is required for this
analysis command. It refits the small gate on the 1,000 dev rows only and
recomputes the 18 supplied result CSVs and identity audit. The original
generation source/environment are preserved under `code/original_inference/`.

Inputs: exact question order, gold aliases, raw/cleaned answers, samples and
numeric candidate/semantic/judge scores in `data/inputs/`. Source and export
SHA-256 values are in its manifest. NumPy archives use no object/pickle arrays.
The two cohorts have 979 dev and 997 evaluation question IDs, with no ID overlap.

Current results: `data/enhanced/` and `data/alias_audit/`. Successful frozen-output
verification: `data/reproduction_check.json`. These are supplemental analyses
of existing predictions, not new model inference or a new unseen holdout.

`slides/B_frames.tex` and its preview wrapper retain editable chart source;
the group separately supplies its final `group_name.pptx`. The B preview PDF,
speaking script and Q&A are deliberately omitted from this minimal component.

Interpretation: NLI helps in the original labelled development setting; the
alias/subset audit is inconclusive. The 38.4% saving counts generation calls,
not measured latency/token savings. No cross-member numerical ranking is made.

References: Wang and Stengel-Eskin, DiNCo, arXiv:2509.25532, official code at
https://github.com/victorwang37/dinco . TriviaQA: `mandarjoshi/trivia_qa`,
`rc.nocontext`. Generator, judge and NLI model IDs and versions are in the
input manifest and original-inference environment record.
''')
    files={str(p.relative_to(dest)):dict(bytes=p.stat().st_size,
           sha256=hashlib.sha256(p.read_bytes()).hexdigest())
           for p in sorted(dest.rglob('*')) if p.is_file()}
    (dest/'submission_manifest.json').write_text(json.dumps(dict(
        scope='B component only; merged group slides, prompt log and contributions are separate',
        files=files),indent=2)+'\n')
    print(json.dumps(dict(destination=str(dest),files=len(files)+1,
                         bytes=sum(p.stat().st_size for p in dest.rglob('*') if p.is_file())),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,required=True)
    build(p.parse_args().dest)
