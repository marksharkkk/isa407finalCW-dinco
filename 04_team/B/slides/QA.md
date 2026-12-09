# B — presentation Q&A

## How does B contribute to the joint project?

**English:** Our shared question is when DiNCo confidence is useful. B supplies
component and budget evidence, complementing the reproduction and probe before
the group examines document transfer and robustness.

中文：共同问题是 DiNCo 的置信度何时有用；B 提供机制和计算预算证据。
不声称 C/D 采用了我们选出的参数，也不声称各成员用了完全同一批题目。

## Why are A's and B's scores different?

**English:** The model and DiNCo components are shared, while B uses a larger
validation setting and a different judge. Our claims use paired comparisons
within B; we do not rank the probe and cascade across those different tables.

中文：这是 B 的额外验证设置。不能把设置差异说成统一的同题对比。

## What exactly does 38.4% mean?

**English:** It is the reduction from 2 to 1.232 generation calls per question:
one beam generation plus optional sampled generation. P(true), NLI and fitting
are excluded. We have not measured a 38.4% latency or token reduction.

中文：只算生成调用；不是总成本、实际运行时间或 token 节省。

## Does the cascade succeed?

**English:** It provides a trade-off at some thresholds, but it does not
consistently preserve full DiNCo's calibration. At 47.2% escalation its Brier
score is worse than random allocation at the same budget. That identifies
routing quality as the unresolved issue.

中文：没有证明级联普遍成功；对照实验揭示了不确定性与追加计算收益的区别。

## Why use random escalation?

**English:** It controls the number of escalated questions. This tests whether
low-confidence routing allocates the same budget better than an uninformed
choice. The ECE curve averages 300 equal-count random allocations.

中文：比较相同预算下路由策略是否有效。300 次分配的波动不是统计置信区间。

## Is NLI always beneficial? Is three distractors optimal?

**English:** The large reduction is supported on our original Llama-labelled
development setting. Three versus four remains unresolved. A smaller alias-label
and subset audit is inconclusive, so we do not claim a universal optimum or
benefit across all labels and datasets.

中文：原设置的结论成立，但必须限定范围；不要把“点值最低”说成最优参数定论。

## Is DiNCo significantly better calibrated than the gate?

**English:** Its point ECE is lower, .0275 versus .0473. The question-clustered
interval for the difference includes zero, and the result is sensitive to
binning. We therefore report a point advantage rather than a universal
significant difference. Brier and AUROC intervals also include zero.

中文：不能再复述旧材料中“显著更好”的说法。

## Why can a constant confidence achieve ECE .001?

**English:** A constant .48 nearly matches evaluation accuracy .479. It has
AUROC .5 and no selective-prediction skill. This is why we also report Brier,
ranking and selective metrics rather than ECE alone.

## Is the gate feature true token probability?

**English:** The legacy feature is exp(beam sequence score divided by answer
word count), a beam-score proxy. It is not a tokenizer-level answer probability.
The slides name it explicitly. The gate also uses margin, P(true) and word count.

## Did you tune on the evaluation data?

**English:** Fitting and routing thresholds use development labels. The original
1000-row evaluation was separate. The new random controls and robustness audits
reuse inspected predictions and are supplementary analyses, not a new unseen
holdout. The samples contain 979 distinct dev IDs and 997 evaluation IDs;
question-cluster intervals account for repeated IDs.

## What should future work change?

**English:** Learn where extra computation improves confidence, then measure
end-to-end latency and token cost. These findings also need testing across
judges and document settings. They are future directions, not completed results.
