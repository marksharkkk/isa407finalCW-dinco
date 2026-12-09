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
- `code/`: analysis and verification scripts.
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

## Verify

```bash
python 04_team/B/code/test_shared_metrics.py
python 04_team/B/code/b_verify_frozen.py
```

Both checks use the standard library. The raw-array analysis scripts require the
existing lab environment. Model weights, raw tensors and full datasets remain
outside Git. No new full model reproduction is part of this presentation release.

The main comparisons hold answers and labels fixed within B. A/B settings differ,
so the presentation connects their research questions without ranking their scores
across tables. The 38.4% saving is a generation-call proxy; actual latency/token
savings are not claimed.
