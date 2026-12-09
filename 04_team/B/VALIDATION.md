# Validation of the 9 December B update

- Four metric regression tests pass: known tied ranking, constant baseline,
  invariance to row ordering inside ties, and invalid-score rejection.
- `b_verify_frozen.py` reproduces all seven metrics for seven methods on
  1,000 frozen B predictions; constant-score selective invariants pass.
- A's actual notebook metric code was extracted from cell 12 and executed in
  the existing lab environment against the same 1,000 B predictions. ECE,
  Brier, AUROC, AP, selective accuracy at 60%/80%, and AURC agree with the
  shared evaluator for all seven methods, within 2e-7 (including torch float32
  differences). This validates metric definitions, not a common A/B dataset.
- The real selection/alias audit ran on the lab CPU with two numerical-library
  threads. It covers 300 distinct IDs and exports predictions, endpoints,
  ten NLI/candidate configurations, raw P(true) routing, equal-budget random
  references, and 2,000-draw paired NLI intervals.
- All B Python sources compile; JSON manifests parse; `git diff --check` passes.
- The final four-page PDF was recompiled in Overleaf with zero errors and
  zero warnings, then all four pages were rendered and visually inspected.
  The compiled text contains the latest cooperation, audit and uncertainty notes.
  The standalone preview wrapper inputs the same integration frames.
- The 211-word plain-English speaking script, Q&A and B-only integration instructions are
  included. The final handoff ZIP passed its archive integrity check.

No dependencies or models were installed or downloaded. The cancelled CPU timing probe produced no new experimental results used in
the slides. No full model reproduction is included. Data/model caches and raw
tensors remain on the lab machine. Only small final tables, predictions, plots,
source and presentation files are included in Git.

## Presentation scope

The user cancelled the full reproduction on 9 December. It is excluded from
this presentation release; only completed analyses support the slides.
The real 300-row alias audit remains supplementary evidence; its NLI intervals
include zero, so the original finding is explicitly setting-specific.

The update is restricted to `04_team/B/` on the user-authorized `main` branch.

## Folder cleanup

Removed the superseded root PPTX, eight rounded summary CSVs and two original
cost plots. Previous copies are recoverable from commit `3908469`. Analysis
sources, frozen predictions, manifests and current figures are retained. The
preview wrapper uses `\input{B_frames.tex}` to avoid a second copy of the frames.

The revised speaking notes explain ECE and Brier in ordinary language, link the
positive findings to the displayed figures, and retain their scope. LaTeX hidden
notes match the script. Only hidden notes changed; the visible PDF is unchanged.
