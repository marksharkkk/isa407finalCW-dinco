# B: components and computation budgets in the group DiNCo study

Start with [the current report section](B_report_section.md) and
[the A/B protocol alignment record](PROTOCOL_ALIGNMENT.md).

## Current deliverables

- `slides/B_polished.pdf`: four presentation content slides.
- `slides/B_frames.tex`: editable LaTeX frames for the group template.
- `slides/main.tex`: standalone Madrid preview wrapper.
- `slides/speaker_notes.txt`: B's connection to the joint research question.
- `data/enhanced/`: completed ablations, held-out prediction reanalysis,
  budget-matched controls, binning and question-cluster sensitivity.
- `data/alias_audit/`: actual 300-row selection and gold-alias audit on the lab CPU.
- `code/b_shared_metrics.py`: A-compatible AP/selective/AURC definitions.
- `code/b_verify_frozen.py`: verifies seven metrics for seven frozen methods.
- `code/b_a_bridge.py`: exact A-export bridge, software-tested but **not yet run
  on A's real data**; see protocol record for missing inputs.

The older root `B_slides.pptx`, rounded root CSVs and original cost plot are
historical. The enhanced data and report supersede their statistical claims.
The current four-slide PDF presents B's larger Llama-judge setting; it must not
be described as the completed unified A/Qwen-judge comparison. The alias audit
also limits how broadly its NLI conclusion can be generalized.

## Quick verification

```bash
python 04_team/B/code/test_shared_metrics.py
python 04_team/B/code/b_verify_frozen.py
```

These use the standard library. Model tensors, model weights and full datasets
remain outside Git. The lab scripts require the existing numpy/torch/sklearn/
pyarrow environment; they do not install or download dependencies.

`b_supplementary.py` and `b_cluster_audit.py` reproduce the enhanced analyses
from the original B run directory, with its `code/`, `data/` and `results/`
layout. They intentionally reuse inspected predictions. The scripts retain
their dated output paths so the corresponding manifests remain traceable.

## Merge scope

The user authorized this update directly on `main`, restricted to `04_team/B/`.
Other members' source files and the shared Overleaf project are unchanged by
this Git update. No new language-model inference has run in this step.
