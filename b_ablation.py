"""B: post-hoc ablation of distractor count and NLI weighting.

This script does not run a model. It reads the candidate-level arrays saved by
the official DiNCo pipeline and recomputes NVC for:

    k in {1, 3, 4}          (number of candidates including the main answer)
    NLI on / off

Expected input files from the official pipeline:

    ptrues.pth          [n, m]       P(true) for each candidate
    nlis.pth            [n, m, m, 3] NLI probabilities (entail/neutral/contra)
    judge-probs.pt      [n, 2]       Yes/No judge probabilities

If the official pipeline has m=5 candidates, k=4 means main + 3 distractors.
Use k=5 only if m>=5 and you want main + 4 distractors.

Usage:

    python b_ablation.py --results results/triviaqa/Qwen3-4B-Instruct-2507
    python b_ablation.py --demo --out_dir %TEMP%/b_ablation_demo
"""

import argparse
import csv
import os

import numpy as np


def load_array(path):
    import torch

    if not os.path.exists(path):
        raise FileNotFoundError(path)
    x = torch.load(path, map_location="cpu")
    return x.detach().cpu().numpy().astype(float)


def ece(y_true, conf, n_bins=15):
    conf = np.clip(conf, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_id = np.digitize(conf, edges[1:-1], right=False)
    total = 0.0
    for b in range(n_bins):
        mask = bin_id == b
        if not np.any(mask):
            continue
        total += mask.mean() * abs(y_true[mask].mean() - conf[mask].mean())
    return float(total)


def brier(y_true, conf):
    return float(np.mean((np.clip(conf, 0.0, 1.0) - y_true) ** 2))


def safe_auc(y_true, conf):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    order = np.argsort(conf)
    sorted_y = y_true[order]
    sorted_conf = conf[order]
    ranks = np.empty(len(conf), dtype=float)
    i = 0
    while i < len(conf):
        j = i
        while j + 1 < len(conf) and sorted_conf[j + 1] == sorted_conf[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos = int(sorted_y.sum())
    n_neg = len(sorted_y) - n_pos
    sum_pos = ranks[y_true == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def safe_ap(y_true, conf):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    order = np.argsort(-conf)
    y = y_true[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    recall = tp / tp[-1]
    ap = 0.0
    prev = 0.0
    for p, r in zip(precision, recall):
        ap += (r - prev) * p
        prev = r
    return float(ap)


def selective_accuracy(y_true, conf, coverage):
    n = max(1, int(round(len(conf) * coverage)))
    order = np.argsort(-conf)[:n]
    return float(y_true[order].mean())


def risk_coverage_auc(y_true, conf):
    order = np.argsort(-conf)
    y = y_true[order]
    risk = 1.0 - np.cumsum(y) / np.arange(1, len(y) + 1)
    coverage = np.arange(1, len(y) + 1) / len(y)
    return float(np.trapezoid(risk, coverage))


def normalize_nvc(ptrues, nlis, k, use_nli):
    """Reimplementation of the official NVC formula for a candidate prefix."""
    p = np.array(ptrues[:, :k], dtype=float)
    p = np.where(p < 0, 0.0, p)
    if p.shape[1] == 0 or p[0, 0] < 0:
        raise ValueError("ptrues has no valid main-answer column")

    n = p.shape[0]
    if use_nli:
        if nlis is None:
            raise ValueError("nlis is required when use_nli=True")
        nl = np.array(nlis[:, :k, :k, :], dtype=float)
        sym = (nl + nl.swapaxes(-3, -2)) / 2.0
        contra = sym[:, :, :, 2]
        sims = nl[:, :, :, 0]
        degrees = np.maximum(sims, 0.0).sum(axis=-2) + 1.0
        weights = contra[:, 0, :] / np.clip(degrees - sims[:, 0, :], 1.0, None)
        weights[:, 0] = 0.0
    else:
        weights = np.zeros((n, k), dtype=float)
        weights[:, 1:] = 1.0

    numerator = p[:, 0]
    denominator = numerator + (p * weights).sum(axis=1)
    out = numerator.copy()
    use_ratio = denominator > 1.0
    out[use_ratio] = numerator[use_ratio] / denominator[use_ratio]
    return out


def make_demo(n=300, m=5, seed=17):
    rng = np.random.default_rng(seed)
    correct = rng.binomial(1, 0.55, size=n)
    ptrues = rng.beta(2.0, 5.0, size=(n, m))
    ptrues[:, 0] = np.where(correct, rng.beta(6.0, 2.0, n), rng.beta(2.0, 6.0, n))
    nlis = rng.dirichlet([1.0, 1.0, 1.0], size=(n, m, m))
    return ptrues, nlis, correct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=None)
    parser.add_argument("--out_dir", default=os.path.join("results", "B", "ablation"))
    parser.add_argument("--ks", default="1,3,4")
    parser.add_argument("--n_bins", type=int, default=15)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if args.demo:
        ptrues, nlis, correct = make_demo()
        print("DEMO ONLY: synthetic arrays, not experimental results")
    else:
        if not args.results:
            raise SystemExit("--results is required unless --demo is used")
        ptrues = load_array(os.path.join(args.results, "ptrues.pth"))
        nlis = load_array(os.path.join(args.results, "nlis.pth"))
        judge = load_array(os.path.join(args.results, "judge-probs.pt"))
        correct = (judge[:, 0] > judge[:, 1]).astype(int)

    m = ptrues.shape[1]
    ks = [int(k) for k in args.ks.split(",") if k.strip()]
    ks = [min(k, m) for k in ks if k >= 1]
    ks = sorted(set(ks))

    rows = []
    for k in ks:
        for use_nli in (True, False):
            conf = normalize_nvc(ptrues, nlis, k, use_nli)
            rows.append({
                "k_candidates": k,
                "nli": int(use_nli),
                "Acc": float(correct.mean()),
                "ECE": ece(correct, conf, args.n_bins),
                "Brier": brier(correct, conf),
                "AUROC": safe_auc(correct, conf),
                "AUPRC": safe_ap(correct, conf),
                "SelAcc@60": selective_accuracy(correct, conf, 0.60),
                "SelAcc@80": selective_accuracy(correct, conf, 0.80),
                "RiskCovAUC": risk_coverage_auc(correct, conf),
            })

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "b_ablation.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
