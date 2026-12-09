# Part B: component and budget analysis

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
