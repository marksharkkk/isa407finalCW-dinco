# B within the shared DiNCo study

Updated 9 December 2026. Only B files are changed by this update.

## What should be shared

A direct probe-versus-cascade comparison should reuse the exact evaluation
questions, generated answers, confidence endpoints, correctness labels and
metric code. It must also use the same cost boundary. A different number of
training/development examples is legitimate when needed by a method, provided
the common evaluation set remains untouched by fitting.

Transfer to document QA and misleading-document stress tests necessarily use
different questions. They answer complementary parts of the same research
question; numerical equality of all datasets is not required for collaboration.

## Current state

| Item | A reference notebook | B larger extension | Alignment in this update |
|---|---|---|---|
| Model and NLI | Qwen3-4B / DeBERTa | Same model families | Retained |
| Evaluation questions | 300 unique validation questions | 1,000 train-split rows | Added 300-row audit following A's selection rule; full A manifest unavailable |
| Correctness labels | Qwen judge, plus exact-match audit | Llama judge | New audit uses A-style alias labels; direct Qwen-label bridge still pending |
| Token confidence | True answer-token geometric mean | Word-normalized beam-score proxy | Explicitly renamed proxy; bridge consumes A's true token confidence |
| Selective metrics | Expected random ordering in ties, ceiling coverage, discrete AURC | Legacy arbitrary ties/trapezoid | B entry points now use A-compatible conventions |
| Average precision | Grouped score ties | Legacy row-order dependent AP | B entry points now use grouped AP |
| SC random seeds | Per-question hashed seed | Original B per-run seed | Retained as extension; exact-output bridge will reuse A's existing SC |
| Calibration | Raw baseline / teacher-distilled probe | Correctness-supervised calibration on separate dev rows | Kept separate; raw comparisons and supervised calibration are labelled |
| Cost | Confidence-only and end-to-end sequences, invocations, timings | Generation-call proxy | Costs named explicitly; A bridge includes extra gate-forward overhead |

The completed audit is an **alignment diagnostic**, not proof that the full
A/B evaluation protocol is already identical. It changes subset and labels
together, so it cannot isolate either factor. Its manifest records the exact
limits. There is no empirical direct A/probe comparison in this update.

## Direct shared-output experiment

Run `code/b_a_bridge.py` on A's existing full export. Required files:

- `test_predictions.jsonl` (300 rows, including the probe column if available)
- `dev_teacher.jsonl` (200 rows)
- `run_config.json`

The script validates model/settings, distinct IDs, split separation, judge
labels and DiNCo/NVC reconstruction before writing results. It evaluates the
same raw baselines and probe as A, NLI/candidate ablations, and a raw token-gate
cascade using dev-only thresholds and equal-count random controls. It does not
train B's supervised calibrated gate on A's evaluation questions.

Status: **not run on A data**. The repository contains A's notebook, but not
these exported per-question records. Accessible Drive search and the personal
lab DiNCo directory did not contain the export. All lab GPUs had existing
processes during the resource checks, so no fresh model inference was started.

## Cost ledger

The legacy B 38.4% figure counts beam generation plus optional SC generation.
It omits P(true), NLI and gate overhead. A's LLM invocation counts include
confidence forwards and cannot be compared with that percentage directly.

For the A-export bridge, after identical beam generation:

- Full DiNCo: 2 LLM invocations (candidate P(true), sampled generation).
- Token-confidence gate alone: 1 backbone forward.
- Cascade: 1 + 2 × actual escalation share in confidence LLM invocations.
- Add 1 shared beam-generation invocation for the end-to-end counts.
- NLI is reported outside LLM invocation counts; it still consumes computation.
- Replay latency adds A's measured gate stage and escalated teacher stages;
  it is not a measured live cascade latency or a token-saving claim.

Thus even complete escalation has gate overhead. The old 1 + share proxy is
not silently reused as a total-cost measure.

## Source traceability

A reference: `../A/DiNCo_Member_A_Reproduction_and_Distillation (3).ipynb`.
Current B figures and conclusions: `B_report_section.md` and `data/enhanced/`.
Actual new audit: `data/alias_audit/`. Dataset and input hashes are recorded in
the associated manifests. Historical root CSVs are retained as provenance;
the legacy bootstrap mean is not the observed point difference.
