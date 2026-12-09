# B — presentation for 10 December

B provides the component and computation-budget evidence within the group's
DiNCo study. The four content slides follow the group Madrid/Beamer template.

## Present and rehearse

1. `slides/B_polished.pdf` — current four-slide presentation.
2. `slides/speaker_notes.txt` — 200-word English script, about two minutes.
3. `slides/QA.md` — concise answers to likely questions.
4. `slides/OVERLEAF_HANDOFF.md` — precise instructions for merging B only.

Editable source: `slides/B_frames.tex`. `slides/main.tex` is a standalone preview,
not a replacement for the group's main file. The older root `B_slides.pptx` is
superseded by the current Beamer PDF and must not be used for this presentation.

## Evidence behind the slides

- `B_report_section.md`: current group-report section and methods details.
- `data/enhanced/`: completed 0–4 distractor ablations, frozen evaluation
  predictions, equal-budget random controls and statistical sensitivity checks.
- `data/alias_audit/`: completed supplementary 300-row selection/alias audit;
  it is background evidence for the setting-specific NLI conclusion.
- `code/`: analysis and verification scripts.
- `figures/`: vector figures and the budget-control PNG.

Historical rounded root CSVs and the original cost plot are retained as
provenance. Current slides and the enhanced tables supersede their older claims.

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
