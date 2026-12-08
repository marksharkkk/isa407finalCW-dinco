# B. Ablations, Confidence Cascade, and Cost–Calibration Trade-off

> Draft section for the group report. All numbers come from the B run on 2026-12-01 (Qwen3-4B-Instruct-2507, TriviaQA rc.nocontext, Llama-3.1-8B judge). Source CSVs are in `B_deliverables/data/`. This section is intentionally written as a negative/neutral result: the cascade hypothesis did not survive held-out validation.

## B.1 Scope and protocol

B is responsible for two questions in the proposal:

1. Which components matter: the number of distractors \(k\) and NLI weighting.
2. Can a confidence cascade run full DiNCo only on uncertain questions and keep most of the calibration gain at lower cost?

We evaluate on TriviaQA `rc.nocontext`. The development set is the validation split (1000 questions), used for all feature and threshold choices. The held-out test set is a disjoint sample of 1000 questions from the training split. The test set was generated after the protocol in this subsection was fixed and was evaluated once.

Models and metrics: Qwen3-4B-Instruct-2507 in fp16; DeBERTa-v3-base-mnli-fever-anli for NLI; Llama-3.1-8B-Instruct as the answer judge. Calibration is measured with ECE (15 bins), Brier score, AUROC, AUPRC, selective accuracy at 60%/80% coverage, and risk–coverage AUC. Confidence intervals are bootstrap 95% intervals over questions; paired comparisons use the same resamples.

Cost is reported as generation calls per question: 1 call = one beam-search generation (5 beams) or one 5-sample self-consistency generation. The cheap gate also needs one short P(true) forward pass; this is cheaper than a generation call but is not counted in the calls axis. Latency and token counts were not measured.

## B.2 Main results on the development set

Accuracy is 0.48 for every method because confidence does not change the generated answer.

| Method | ECE | Brier | AUROC | AUPRC | SelAcc@60 | SelAcc@80 | Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Verbalized | 0.2673 | 0.2688 | 0.7764 | 0.7051 | 0.7000 | 0.5700 | 2 |
| Self-consistency | 0.2763 | 0.2712 | 0.7615 | 0.6870 | 0.6650 | 0.5650 | 2 |
| NVC (main + distractors, NLI) | 0.1294 | 0.1926 | 0.8100 | 0.7532 | 0.6850 | 0.5713 | 2 |
| DiNCo (NVC + SC) | 0.1313 | 0.1741 | 0.8537 | 0.8128 | 0.7017 | 0.5863 | 2 |
| Token-prob | 0.2725 | 0.2658 | 0.8034 | 0.8030 | 0.6517 | 0.5650 | 1 |

Two observations matter for the rest of the section. First, NVC and DiNCo reduce ECE substantially relative to Verbalized and SC. Second, most of that gain is calibration: after isotonic calibration on dev, DiNCo reaches ECE 0.0405 (not shown in the table), while its ranking quality (AUROC 0.8537) is only modestly better than token-prob (0.8034).

## B.3 Distractor-count and NLI ablations

We recompute NVC from the saved candidate-level arrays, without rerunning the model, for \(k \in \{1,3,4,5\}\) candidates and NLI on/off.

| Candidates \(k\) | NLI off ECE | NLI on ECE |
|---:|---:|---:|
| 1 (main answer only) | 0.2673 | 0.2673 |
| 3 | 0.2057 | 0.1366 |
| 4 | 0.2295 | 0.1281 |
| 5 | 0.2426 | 0.1294 |

NLI weighting is the component that matters: at \(k=4\), removing NLI increases ECE from 0.1281 to 0.2295. The best configuration is \(k=4\) (main answer plus three distractors). Adding the fifth beam candidate (\(k=5\)) slightly hurts, which is consistent with the weakest candidate adding noise. With \(k=1\) there are no pairs, so the NLI switch has no effect by construction.

## B.4 Held-out validation of the cascade gate

The proposal's cascade uses raw token probability as the cheap gate. On dev, raw token-prob has ECE 0.2725. We therefore tested a calibrated gate:

- features: token-prob, beam margin (top-1 minus top-2 log-prob), main-answer P(true), answer length;
- model: logistic regression with internal isotonic calibration;
- all fitting and threshold selection on dev only;
- test evaluated once on the disjoint train-split sample.

The test set contains 1000 questions. Judge accuracy is 0.479; normalized exact match against TriviaQA gold aliases is 0.391; the two labels agree on 90.4% of questions.

| Method | ECE | Brier | AUROC |
|---|---:|---:|---:|
| Verbalized | 0.3022 | 0.2987 | 0.7569 |
| Self-consistency | 0.2860 | 0.2761 | 0.7663 |
| NVC | 0.1360 | 0.2073 | 0.7897 |
| DiNCo (raw) | 0.1452 | 0.1865 | 0.8372 |
| Token-prob (raw) | 0.2815 | 0.2706 | 0.7979 |
| Token-prob (calibrated) | 0.0422 | 0.1859 | 0.7958 |
| P(true) (calibrated) | 0.0370 | 0.1857 | 0.7568 |
| **DiNCo (calibrated)** | **0.0275** | 0.1658 | 0.8343 |
| **Cheap gate** | 0.0473 | 0.1649 | 0.8382 |
| Gate without P(true) | 0.0467 | 0.1836 | 0.8027 |
| Gate + NVC | 0.0517 | 0.1585 | 0.8504 |
| Gate + SC | 0.0528 | 0.1638 | 0.8399 |
| Gate + NVC + SC | 0.0534 | 0.1569 | 0.8523 |

Paired bootstrap, cheap gate minus calibrated DiNCo:

- ECE: +0.0218, 95% CI [0.0002, 0.0419], \(p=0.048\). The gate is significantly worse calibrated.
- Brier: -0.0008, 95% CI [-0.0104, 0.0090], \(p=0.873\). No difference.
- AUROC: +0.0037, 95% CI [-0.0138, 0.0210], \(p=0.670\). No difference.

Adding expensive signals helps ranking but not calibration. Relative to calibrated DiNCo, gate + NVC improves Brier by 0.0072 (\(p=0.047\)) and AUROC by 0.0160 (\(p=0.014\)), but ECE is 0.0244 worse (\(p=0.024\)). Gate + NVC + SC improves Brier by 0.0088 (\(p=0.010\)) and AUROC by 0.0179 (\(p=0.002\)), while ECE is 0.0267 worse (\(p=0.016\)).

The label-count learning curve tells the same story. With more dev labels the gate catches up on Brier and AUROC, but never on ECE:

| Dev labels | Gate ECE | DiNCo ECE | Gate Brier | DiNCo Brier | Gate AUROC | DiNCo AUROC |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 0.1355 | 0.1252 | 0.2072 | 0.1900 | 0.7820 | 0.8081 |
| 100 | 0.0886 | 0.0719 | 0.1744 | 0.1733 | 0.8319 | 0.8264 |
| 400 | 0.0669 | 0.0471 | 0.1678 | 0.1674 | 0.8371 | 0.8336 |
| 1000 | 0.0473 | 0.0275 | 0.1649 | 0.1658 | 0.8382 | 0.8343 |

Under the stricter gold-alias labels, the direction is unchanged: DiNCo remains better calibrated (ECE 0.1071 vs 0.1194), while the gate has better Brier (0.1795 vs 0.1949) and AUROC (0.8310 vs 0.7912). The calibration advantage of DiNCo is therefore not an artifact of the Llama judge alone.

## B.5 Cascade cost–calibration trade-off

![Cost–calibration Pareto](figures/cost_calibration_pareto.png)

*Figure B.1.* Cost–calibration Pareto on dev (left) and held-out test (right). The blue curve escalates a growing fraction of questions from the cheap gate to full calibrated DiNCo; the star is full DiNCo. The calls axis counts generation calls only; P(true) forward passes and NLI calls are not counted.

On the held-out test, escalation does not produce a free lunch:

| Share sent to DiNCo | Calls/question | ECE | Brier | AUROC |
|---:|---:|---:|---:|---:|
| 0% | 1.000 | 0.0473 | 0.1649 | 0.8382 |
| 23.2% | 1.232 | 0.0418 | 0.1641 | 0.8396 |
| 47.2% | 1.472 | 0.0596 | 0.1709 | 0.8304 |
| 70.1% | 1.701 | 0.0579 | 0.1663 | 0.8402 |
| 100% | 2.000 | 0.0275 | 0.1658 | 0.8343 |

Escalating about 23% of questions improves ECE from 0.0473 to 0.0418, but full DiNCo is still much better calibrated (0.0275) at 2 calls. The middle of the curve is non-monotonic and does not dominate full DiNCo. The cascade therefore does not satisfy the proposal's goal of keeping most of the calibration gain at a fraction of the cost.

## B.6 What B contributes

The positive claim that a cheap calibrated gate can replace full DiNCo does **not** hold on the held-out test. The result is a negative/neutral finding with three useful pieces of evidence:

1. **DiNCo's unique value is calibration, not ranking.** Cheap signals (token-prob, beam margin, P(true), length) can match DiNCo on Brier and AUROC once enough dev labels are available, but they do not match its ECE.
2. **NLI and SC add ranking information, not calibration.** Adding NVC/SC to the gate improves Brier and AUROC but leaves ECE worse than calibrated DiNCo.
3. **The cascade is not a free lunch.** Full DiNCo remains the best-calibrated option; partial escalation gives only small ECE improvements at intermediate cost.

This also explains why the earlier development-set result looked positive: the gate and its features were developed on the same validation questions, even with cross-fitting. The independent train-split test removed that optimism and reversed the conclusion. We report the negative result rather than selecting a favourable split.

## B.7 Limitations and deviations from the proposal

- **One model and one dataset.** All results use Qwen3-4B-Instruct-2507 on TriviaQA. Generalization to Qwen3-8B, SimpleQA, FActScore, or document QA is not tested.
- **Judge.** The answer judge is Llama-3.1-8B-Instruct, not Qwen3-4B as in the proposal. The gold-alias check mitigates but does not eliminate judge dependence.
- **Sample size.** The proposal planned 300 TriviaQA questions; we used 1000 dev and 1000 disjoint test questions. This is a deviation in the direction of more data, not fewer.
- **Cost.** Calls are a coarse proxy. We did not measure latency or token counts; P(true) forward passes and NLI pairs are not included in the calls axis.
- **Test distribution.** The held-out test is a different split of the same dataset, not a different dataset. It tests split generalization, not domain generalization.
- **Statistical scope.** Bootstrap intervals quantify question sampling; they do not cover model selection or judge uncertainty.

## B.8 Reproducibility

| Script | Purpose |
|---|---|
| `b_ablation.py` | Recompute NVC for \(k\) and NLI on/off from saved arrays |
| `b_analysis.py` | Five confidence methods, ECE/Brier/AUROC/AUPRC/selective metrics, cascade table |
| `b_cascade_v2.py` | Calibrated gate, forced-share cascade, feature variants |
| `b_gate_stability.py` | Repeated 50/50 split stability check |
| `b_gate_validate.py` | Held-out dev/test protocol, learning curve, alias labels, paired bootstrap |

Example commands (paths refer to the run directory containing the official DiNCo outputs):

```bash
python b_ablation.py --results results/triviaqa/Qwen3-4B-Instruct-2507-1000 --out_dir outputs/run1000 --ks 1,3,4,5
python b_analysis.py --results results/triviaqa/Qwen3-4B-Instruct-2507-1000 --out_dir outputs/run1000
python b_cascade_v2.py --results results/triviaqa/Qwen3-4B-Instruct-2507-1000 --out_dir outputs/run1000
python b_gate_validate.py \
  --dev_results results/triviaqa/Qwen3-4B-Instruct-2507-1000 \
  --test_results results/triviaqa/Qwen3-4B-train-1000 \
  --dev_data data/triviaqa_validation.parquet \
  --test_data data/triviaqa_train.parquet \
  --out_dir outputs/gate_validate
```

Result CSVs used in this section are under `04_team/B/data/` in the repository; the standalone reproducibility package also contains them under `B_deliverables/data/`. In the repository, run the analysis scripts from the repository root (`b_*.py`); in the standalone package they are under `code/`. The raw remote outputs are under `B_deliverables/data_raw/`; `verify_tables.py` checks the curated tables against them (current status: PASS). The cost–calibration figure is generated by `B_deliverables/make_pareto.py`.
