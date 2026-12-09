# DiNCo in Practice

Reproduction, Cheaper Inference, and Robustness on Document QA

## Contributions

- Adelia Iakupova (A): TriviaQA reproduction, baseline evaluation and confidence-probe distillation.
- Wentao Qian (B, group leader): component ablations, calibrated gate and cascade, equal-budget controls and statistical audits; established and maintained the team's GitHub repository, coordinated member deliverables and presentation handoff, checked consistency across contributions, and integrated and validated the final group submission.
- Anna Iurchik (C): document-QA dataset, annotation, transfer experiments, context truncation, selective prediction and refusal-evaluation sensitivity.
- Milena Kim (D): independent annotation and agreement analysis, paired misleading-document stress test and final result analysis.

The shared DiNCo framework supports complementary tests of calibration, cost,
transfer and robustness. C and D share documents and questions. Sample sets,
judges and cost units differ between experiments; cross-member tables are not
a controlled leaderboard.

## Contents and entry points

- `DiNCo_in_Practice.pptx`: final 24-slide presentation, preserving the supplied PDF layout. Pages are embedded for reliable playback; edit content in the team's LaTeX project.
- `slides/Presentation_DinCo.pdf`: authoritative final PDF, provided as a rendering backup.
- `prompts.md`: supplied English prompt records, without AI responses.
- `04_team/A/`: notebook and exported reproduction/probe results.
- `04_team/B/`: portable CPU analysis with exact frozen inputs and final results.
- `04_team/C/`: ten source PDFs, 80 labelled questions, final notebook and saved result archive.
- `04_team/D/`: independent annotation workbooks, paired excerpts, inference notebook, analysis code, configuration and results.
- `verify_submission.py`: offline integrity and result checks.

From this directory, run:

```bash
python verify_submission.py
python 04_team/B/code/b_verify_frozen.py
python 04_team/B/code/test_shared_metrics.py
```

For full B CPU analysis, install its `requirements-analysis.txt`, then run:

```bash
python 04_team/B/code/b_reproduce.py --out-dir reproduced_B --verify
```

For C offline analysis, start Jupyter in `04_team/C/`, install its
`requirements-analysis.txt`, open `document_qa_dinco_final.ipynb` and leave
`recompute = False`. It loads `results/dinco_C_results.zip` without model
inference. For D, consult its README and supplied local/Colab dependency files.
Run annotation regeneration only on a copy so completed manual labels are kept.
A's README explains the exported arrays and how to recreate the small probe
head from them. Fresh A/C/D GPU inference uses each notebook's setup and
public model downloads; full backbone weights are intentionally not bundled.

Only submission-copy dataset/archive paths were repaired during integration;
no model inference or new experimental claims were added. Member originals
remain unchanged in the source repository. `submission_manifest.json` records
source revision and file hashes.

## References

Wang and Stengel-Eskin, *Calibrating Verbalized Confidence with Self-Generated
Distractors*, ICLR 2026, arXiv:2509.25532. Official implementation:
https://github.com/victorwang37/dinco . The notebooks pin upstream commit
`b82751b2ef2463ed4e5a4a25f83babe215f2a780`. Model revisions and experiment
settings are preserved with the corresponding results.
