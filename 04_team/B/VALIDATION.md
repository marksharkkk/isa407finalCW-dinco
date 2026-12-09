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
- The exact A-export bridge completed an end-to-end software test with
  explicitly synthetic schema fixtures. Missing exports and overlapping split
  IDs are rejected before result files are created. Synthetic fixtures are
  not study data and are not included in result tables.
- All B Python sources compile; JSON manifests parse; `git diff --check` passes.
- Presentation visible content is unchanged from the visually checked four-page
  PDF. Hidden notes now explain cooperation and the label/subset sensitivity.
  The budget-control PNG was rendered from the final vector figure and inspected.

No dependencies or models were installed or downloaded. No GPU inference ran;
all GPUs had pre-existing processes at the checks. Data/model caches and raw
tensors remain on the lab machine. Only small final tables, predictions, plots,
source and presentation files are included in Git.

## Outstanding empirical work

The exact shared-output experiment still requires A's exported records. The
300-row selection/alias audit is complete but is not a substitute for that run.
Its NLI-on/off intervals at three and four distractors both include zero, so
the larger Llama-labelled development finding must remain setting-specific.

The Git update is restricted to `04_team/B/`. The user explicitly authorized
updating `main`; no other member files or official source files are modified.
