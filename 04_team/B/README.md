# B — presentation for 10 December

B provides the component and computation-budget evidence within the group's
DiNCo study. The four content slides follow the group Madrid/Beamer template.

## Present and rehearse

1. `slides/B_polished.pdf` — current four-slide presentation.
2. `slides/speaker_notes.txt` — 211-word plain-English script, about two minutes.
3. `slides/QA.md` — concise answers to likely questions.
4. `slides/OVERLEAF_HANDOFF.md` — precise instructions for merging B only.

The single editable content source is `slides/B_frames.tex`. For standalone
preview, compile `slides/main.tex` together with `B_frames.tex`. The wrapper
inputs those same frames; do not replace the group's main file with it.

## Evidence behind the slides

- `B_report_section.md`: current group-report section and methods details.
- `data/enhanced/`: completed 0–4 distractor ablations, frozen evaluation
  predictions, equal-budget random controls and statistical sensitivity checks.
- `data/alias_audit/`: completed supplementary 300-row selection/alias audit;
  it is background evidence for the setting-specific NLI conclusion.
- `data/inputs/`: exact 2,000 selected questions, candidate answers and numeric
  score arrays, with SHA-256 provenance. Full source datasets are unnecessary.
- `code/`: portable analysis and verification scripts; original inference snapshot.
- `figures/`: vector figures and the budget-control PNG.

The folder contains only the current presentation, report, analysis sources and
supporting results. Old PPTX/rounded summaries/cost plots are removed; their
previous versions remain recoverable in Git history at commit `3908469`.

```text
B/
  README.md             presentation entry point
  B_report_section.md   current methods and results
  VALIDATION.md         completed checks
  slides/               PDF, shared frames, preview wrapper, script and Q&A
  code/                 analysis and verification
  data/enhanced/        main results and statistical checks
  data/alias_audit/     supplementary label/subset audit
  figures/              current figures (vector + report PNG)
```

## Reproduce the analysis

Use Python 3.11 and the versions in `requirements-analysis.txt` for the full
refit and statistical reproduction. From the repository/package root:

```bash
python 04_team/B/code/b_reproduce.py --out-dir reproduced_B --verify
```

This verifies input hashes, refits the small gate on development labels only,
rebuilds the main ablations, calibration, routing, binning and cluster analyses,
repeats the alias audit, and compares generated tables with the supplied results.
It needs NumPy/SciPy/scikit-learn, with no GPU, PyTorch or model downloads.
Choose an output directory outside `data/` to preserve reference results.

`code/b_export_inputs.py` documents the one-time export from the trusted original
run; it requires the original torch/pyarrow environment, but graders do not need
to run it. `code/original_inference/` preserves generation/evaluation provenance.

## Quick verification

```bash
python 04_team/B/code/test_shared_metrics.py
python 04_team/B/code/b_verify_frozen.py
```

Both quick checks use the standard library. Portable frozen scores and exact
question rows are now bundled. Model weights and full source datasets remain
outside Git. The older raw-array analysis scripts are retained as provenance;
use `b_reproduce.py` for the self-contained analysis.

The main comparisons hold answers and labels fixed within B. A/B settings differ,
so the presentation connects their research questions without ranking their scores
across tables. The 38.4% saving is a generation-call proxy; actual latency/token
savings are not claimed.

## Group submission component

The verified snapshot is already in `submission/04_team/B/`. To create another
copy, choose a new, empty destination:

```bash
python 04_team/B/code/b_build_submission.py --dest /path/to/new/B
```

The builder refuses to overwrite an existing snapshot. It includes the analysis
code, exact frozen inputs, final results, provenance and chart source, while
omitting personal speaking notes, Q&A, preview PDF and development-only helpers.
Merge B's English prompt record separately into the group's root `prompts.md`.
