# B. Component Validation and Computation Budgets within the Group DiNCo Study

## B.1 Role in the joint research question

The group investigates when DiNCo confidence is reliable, affordable and robust. Following the reproduction framework in A, B tests which components contribute and whether selective computation preserves useful confidence. Probe distillation and confidence routing address complementary efficiency questions. The document-QA and misleading-document experiments address transfer and robustness; B's TriviaQA findings alone do not establish either.

B contributes component ablations, calibrated-gate evaluation and equal-budget controls. The 9 December update aligns metric definitions with A, adds an actual 300-question selection/alias audit, and provides a direct A-export bridge. **The direct bridge has not run: A's exported per-question records are not currently available.** No cross-member performance ranking is claimed.

## B.2 Protocol and comparisons

The existing B run uses Qwen3-4B-Instruct-2507, DeBERTa NLI and a Llama-3.1-8B judge on TriviaQA rc.nocontext. Development has 1,000 rows (979 distinct question IDs); evaluation has 1,000 rows (997 distinct IDs), sampled from disjoint validation and training splits respectively. No question-ID overlap was found. Development labels fit the gate and calibrators and set routing thresholds.

The original evaluation was held out from fitting. The added December analyses reuse already inspected predictions, so they are supplementary, exploratory analyses, not a new confirmatory holdout. Cluster bootstrap intervals resample question IDs, keeping duplicate rows together; fitted calibrators remain fixed.

A's notebook uses 300 unique validation questions, Qwen as judge, genuine answer-token probability, and a different SC seed scheme. Consequently, B's larger experiment is an additional validation setting. It is not the common benchmark for ranking A's probe against B's calibrated gate. See [protocol alignment](PROTOCOL_ALIGNMENT.md).

### Shared metric definitions

All current B analysis entry points use the A-compatible selective convention: expected random ordering within exact confidence ties, ceiling for requested coverage, grouped average precision, and discrete mean-risk AURC. ECE uses 15 equal-width bins, Brier is mean squared probability error and AUROC uses average ranks for ties. A's torch float32 ECE may have small boundary/rounding differences from the shared evaluator's float64 arithmetic.

The legacy feature labelled `Token-prob` in the original B scripts is **exp(beam sequence score / whitespace word count)**. It is a beam-score proxy, not A's geometric mean of actual answer-token probabilities. Legacy internal variable names remain for compatibility; current text and supplemental tables use the explicit proxy name.

## B.3 Completed component ablations

The ablation recomputes NVC on fixed generated answers. Candidate counts are prefix maxima after cleaning; a row may contain fewer candidates than the configured limit.

| Maximum distractors | NLI off ECE | NLI on ECE |
|---:|---:|---:|
| 0 | .2673 | .2673 |
| 1 | .2039 | .1759 |
| 2 | .2057 | .1366 |
| 3 | .2295 | .1281 |
| 4 | .2426 | .1294 |

On the original development rows and Llama labels, NLI-on minus off at three distractors is -.10136, with question-cluster 95% interval [-.12204, -.06900]. The three-versus-four distractor difference is unresolved. Thus the result supports NLI in this setting, not a universal optimal candidate count. Sources: `data/enhanced/ablation_complete.csv` and `dev_cluster_paired.csv`.

The additional 300-row alias audit changes both subset and label convention. At three distractors NLI-on ECE is .2117 versus .2013 off; at four, .2099 versus .2257. These point results do not reproduce the original pattern uniformly. Subset and label effects cannot be separated by this audit. We therefore do not generalize the NLI conclusion across labels or populations. Both alias-audit paired 95% intervals include zero: [-.03776, .07690] at three distractors and [-.06178, .04791] at four. Sources are in `data/alias_audit/paired.csv`.

## B.4 Calibrated gate on the larger evaluation setting

The gate combines the beam-score proxy, beam margin, P(true) and log answer word count. Logistic regression with internal isotonic calibration and the DiNCo isotonic calibrator use development labels only.

| Method | ECE | Brier | AUROC | AUPRC | AURC |
|---|---:|---:|---:|---:|---:|
| Constant development accuracy | .0010 | .2496 | .5000 | .4790 | .5210 |
| Beam-score proxy, raw | .2815 | .2706 | .7979 | .7574 | .3071 |
| Beam-score proxy, calibrated | .0422 | .1859 | .7958 | .7489 | .3045 |
| P(true), calibrated | .0370 | .1857 | .7568 | .6686 | .3603 |
| DiNCo, raw | .1452 | .1865 | .8372 | .8022 | .2780 |
| DiNCo, calibrated | .0275 | .1658 | .8343 | .7866 | .2808 |
| Calibrated gate | .0473 | .1649 | .8382 | .7930 | .2816 |

The observed gate-minus-DiNCo ECE difference is **+.01982**, replacing the old .0218 value, which was a bootstrap mean. Its question-cluster 95% interval is [-.00051, .04319]; Brier and AUROC intervals also include zero. Across eight ECE binning specifications, the direction persists but interval exclusion is sensitive to the specification. We report lower point ECE for calibrated DiNCo, without a universal significant-superiority claim.

The constant baseline demonstrates that a small ECE alone does not imply useful confidence: it has no ranking or selective-prediction skill. Frozen predictions and seven-method metrics are in `data/enhanced/`; `code/b_verify_frozen.py` reproduces all seven metrics per method using the shared standard-library evaluator.

## B.5 Equal-budget routing control

![Budget control](figures/budget_control.png)

| Evaluation escalation share | Generation-call proxy | Targeted ECE | Targeted Brier | Random mean ECE |
|---:|---:|---:|---:|---:|
| 0% | 1.000 | .0473 | .1649 | .0473 |
| 23.2% | 1.232 | .0418 | .1641 | .0474 |
| 47.2% | 1.472 | .0596 | .1709 | .0448 |
| 70.1% | 1.701 | .0579 | .1663 | .0396 |
| 100% | 2.000 | .0275 | .1658 | .0275 |

Each random reference uses exactly the targeted number of escalations; the plotted ECE averages 300 allocations. At 47.2%, targeted Brier minus the exact expected random-policy Brier is +.00560, with question-cluster 95% interval [.00096, .01023]. At 23.2%, the corresponding Brier comparison is inconclusive. Low confidence does not reliably identify the largest marginal benefit from extra computation.

The **38.4% saving** is (2 - 1.232)/2 in a narrow generation-call proxy. It excludes P(true), NLI, fitting and routing overhead; actual latency and token savings were not measured. It cannot be compared with A's total confidence-model invocations or latency speedup. The common A-export bridge includes the extra token-confidence forward pass rather than assuming it is free.

## B.6 Completed selection and alias-label audit

`code/b_subset_alignment.py` reconstructs A's documented validation-selection rule: seed-17 permutation, unique normalized question text, exclusion of the two few-shot examples and nonempty gold answers. All 300 selected rows are covered by B's saved arrays, with 300 distinct IDs. The first five questions and answers match A's displayed notebook preview. Full identity verification still needs A's exported split manifest.

The audit reuses B's frozen scores and A-style gold-alias normalization. Accuracy is 128/300 (.4267). ECE is .3227 for verbalized confidence and .1930 for raw DiNCo. These are **alias-labelled B audit results**, not A's Qwen-judge metrics. It also evaluates raw P(true) routing with thresholds from disjoint train rows, avoiding reuse of B's supervised dev-fitted gate on the same 300 validation questions. This is a separate raw-gate diagnostic, not the calibrated-gate experiment in B.4.

The raw P(true) route is non-monotonic and does not establish a broadly successful cascade. Neither these rows nor the extra robustness analyses are new unseen evaluation data. Sources and limitations are recorded in `data/alias_audit/manifest.json`.

## B.7 Direct shared-output bridge: implementation ready, empirical run pending

`code/b_a_bridge.py` accepts A's `test_predictions.jsonl`, `dev_teacher.jsonl` and `run_config.json`. It reuses exactly the same test answers, candidate scores, Qwen judge labels and true answer-token probabilities, includes A's probe if exported, and sets raw token-gate thresholds from A's development rows without correctness-label fitting. It reconstructs NVC before reporting ablations and compares routing against equal-count random allocation.

It reports confidence-only and fixed-beam end-to-end LLM invocations separately. Full DiNCo needs two confidence LLM invocations; the cascade pays one additional token-confidence forward plus teacher scoring on escalated rows. Latency is a replay estimate from A's saved stages, not a live cascade timing measurement. The calibrated B gate remains a distinct supervised extension.

This bridge passed software tests on explicitly synthetic fixtures, including missing-input and split-leakage rejection. **There are no empirical A-export bridge results yet.** A's exported records were absent from the repository and accessible sources; all lab GPUs had existing processes during the check. Nothing in this section implies a new inference run or a completed unified A/B comparison.

## B.8 Reproduction and handoff

- Presentation: `slides/B_polished.pdf`; four editable content frames in `slides/B_frames.tex`; speaking notes in `slides/speaker_notes.txt`. Preserve the group template and B divider. The older root `B_slides.pptx` is superseded.
- Current enhanced results: `data/enhanced/`; completed selection/alias audit: `data/alias_audit/`.
- Historical rounded root CSVs and the original cost plot remain provenance artefacts; use the enhanced tables and report above for current claims.
- Original arrays and datasets remain on the lab machine, outside Git; hashes are in the manifests. Current metric definitions intentionally differ from old arbitrary-tie/trapezoid summaries.

```bash
python 04_team/B/code/test_shared_metrics.py
python 04_team/B/code/b_verify_frozen.py
# Existing lab environment, no new model inference:
python 04_team/B/code/b_subset_alignment.py --run-dir /path/to/original_B_run --out-dir /path/to/alias_audit
# Once A exports are available; extract outside Git:
python 04_team/B/code/b_a_bridge.py --a-export /path/to/member_A/full --out-dir /path/to/a_bridge
```

B's contribution to the joint conclusion is mechanism and budget evidence, with explicit setting and label dependence. Transfer and robustness require the group's other evidence. No unsupported cross-member ranking or undocumented experimental dependency is asserted.
