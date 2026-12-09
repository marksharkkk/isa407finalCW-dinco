"""Common metric definitions matching A's notebook, without heavy dependencies.

15 equal-width ECE bins; average-rank AUROC; grouped average precision;
expected random ordering within exact confidence ties; discrete mean-risk AURC.
Floating-point ECE boundaries can differ from A's float32 torch implementation.
"""
import math
from itertools import groupby


def risk_curve(y, p):
    pairs = sorted(zip(p, y), reverse=True)
    if not pairs:
        raise ValueError('Nonempty inputs required')
    correct, seen, risk = 0., 0, []
    for _, group in groupby(pairs, key=lambda z: z[0]):
        labels = [z[1] for z in group]
        count, hits = len(labels), sum(labels)
        risk.extend(1-(correct+j*hits/count)/(seen+j) for j in range(1,count+1))
        correct += hits
        seen += count
    return risk


def metrics(y, p, n_bins=15):
    y, p = list(y), list(p)
    if not y or len(y) != len(p):
        raise ValueError("Nonempty, equal-length labels and scores required")
    if any(v not in (0, 1) for v in y):
        raise ValueError("Binary correctness labels required")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in p):
        raise ValueError("Confidence must be finite and in [0, 1]")
    n, positives = len(y), sum(y)
    gaps = [0.] * n_bins
    for a, b in zip(y, p):
        gaps[min(int(b * n_bins), n_bins - 1)] += a - b
    ece = sum(map(abs, gaps)) / n
    rank_sum, start = 0., 1
    for _, group in groupby(sorted(zip(p, y)), key=lambda z: z[0]):
        labels = [z[1] for z in group]
        rank_sum += sum(labels) * (start + (len(labels) - 1) / 2)
        start += len(labels)
    auc = ((rank_sum - positives * (positives + 1) / 2) /
           (positives * (n - positives))) if 0 < positives < n else math.nan
    correct, seen, ap, risk = 0., 0, 0., []
    for _, group in groupby(sorted(zip(p, y), reverse=True), key=lambda z: z[0]):
        labels = [z[1] for z in group]
        count, hits = len(labels), sum(labels)
        ap += hits * (correct + hits) / (seen + count)
        for j in range(1, count + 1):
            risk.append(1 - (correct + j * hits / count) / (seen + j))
        seen += count
        correct += hits
    return dict(ECE=ece, Brier=sum((a-b)**2 for a,b in zip(y,p))/n,
                AUROC=auc, AUPRC=ap/positives if 0 < positives < n else math.nan,
                SelAcc60=1-risk[math.ceil(.6*n)-1],
                SelAcc80=1-risk[math.ceil(.8*n)-1], AURC=sum(risk)/n)
