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

## Portable submission reproduction

Exact 1,000-row development and evaluation selections, original/cleaned candidates
and samples, gold aliases, and all numeric scores are bundled in `data/inputs/`.
All 16 exported numeric arrays passed dtype/element-preserving round-trip checks.
The export is about 3.0 MB before final ZIP compression; no model weights are used.

`code/b_reproduce.py` ran in the existing lab Python 3.11 CPU environment with
two numeric-library threads. It rebuilt all 18 enhanced/alias CSV tables and
matched the reference values within 1e-8, together with the identity audit.
`data/reproduction_check.json` records PASS and the input hashes. This is
reproduction of existing analyses, not new language-model inference.

The raw source torch files are retained in the lab. Graders use bundled safe
numeric NPZ files and JSONL, requiring only NumPy/SciPy/scikit-learn for the full
analysis; the quick metric check uses the standard library. No dependencies were
installed while preparing this release.

The final 1,289,264-byte B ZIP was extracted into a separate lab directory. All
51 file checksums listed in the component manifest passed, as did the
standard-library metric check.
Running the documented full command from that extracted directory rebuilt and
matched the same 18 tables and identity audit using only bundled inputs.
The B component occupies 3,507,384 bytes before ZIP compression; its English
prompt record is included separately for the group-log merge.
