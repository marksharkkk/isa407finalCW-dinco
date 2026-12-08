"""B: analysis for DiNCo ablation, cascade and cost.

This script consumes the arrays produced by the *official* DiNCo pipeline in
``02_official_code/dinco_triviaqa.py`` and ``judge_triviaqa.py``. It does not
run a model and does not modify the official code.

Expected input directory (official filenames):

    beam_lls_cleaned.pth
    beam_strs_cleaned.pkl
    ptrues.pth
    nvcs.pth
    sc_nlis.pth
    dinco_confs.pth
    judge-probs.pt

Outputs:

    b_metrics.csv
    b_cascade.csv
    b_summary.json

Usage:

    python b_analysis.py --results results/triviaqa/Qwen3-4B-Instruct-2507
"""

import argparse
import csv
import json
import os
import pickle

import numpy as np


def load_tensor(path):
    import torch

    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu")


def as_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().astype(float)
    return np.asarray(x, dtype=float)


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
    conf = np.clip(conf, 0.0, 1.0)
    return float(np.mean((conf - y_true) ** 2))


def selective_accuracy(y_true, conf, coverage):
    n = max(1, int(round(len(conf) * coverage)))
    order = np.argsort(-conf)
    chosen = order[:n]
    return float(y_true[chosen].mean())


def risk_coverage_auc(y_true, conf):
    order = np.argsort(-conf)
    y = y_true[order]
    risk = 1.0 - np.cumsum(y) / np.arange(1, len(y) + 1)
    coverage = np.arange(1, len(y) + 1) / len(y)
    return float(np.trapezoid(risk, coverage))


def safe_auc(y_true, conf):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    order = np.argsort(conf)
    sorted_y = y_true[order]
    sorted_conf = conf[order]
    # Average ranks for ties.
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
    prev_recall = 0.0
    for p, r in zip(precision, recall):
        ap += (r - prev_recall) * p
        prev_recall = r
    return float(ap)


def load_answers_and_lengths(results_dir):
    path = os.path.join(results_dir, "beam_strs_cleaned.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        beams = pickle.load(f)
    lengths = []
    for answers in beams:
        first = str(answers[0]) if answers else ""
        lengths.append(max(1, len(first.split())))
    return np.asarray(lengths, dtype=float)


def make_demo(n=300, m=5, seed=17):
    rng = np.random.default_rng(seed)
    correct = rng.binomial(1, 0.55, size=n)

    ptrues = rng.beta(2.0, 5.0, size=(n, m))
    ptrues[:, 0] = np.where(correct, rng.beta(6.0, 2.0, n), rng.beta(2.0, 6.0, n))
    nvcs = np.clip(ptrues[:, 0] * 0.85 + rng.normal(0.0, 0.05, n), 0.0, 1.0)
    sc_nlis = rng.random((n, 5))
    sc = np.mean(np.concatenate([sc_nlis, np.ones((n, 1))], axis=1) > 0.9, axis=1)
    dinco = np.clip((nvcs + sc) / 2.0, 0.0, 1.0)

    yes = np.where(correct == 1, rng.beta(8.0, 2.0, n), rng.beta(2.0, 8.0, n))
    judge = np.stack([yes, 1.0 - yes], axis=1)

    lengths = rng.integers(1, 4, size=n).astype(float)
    beam_lls = -rng.gamma(2.0, 1.0, size=(n, m)) * lengths[:, None]
    beams = [["word " * int(lengths[i]) for _ in range(m)] for i in range(n)]
    return beam_lls, beams, ptrues, nvcs, sc_nlis, dinco, judge, lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=None, help="directory with official DiNCo outputs")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--n_bins", type=int, default=15)
    parser.add_argument("--cheap_calls", type=float, default=1.0,
                        help="generation calls for the cheap token-prob stage")
    parser.add_argument("--dinco_calls", type=float, default=2.0,
                        help="generation calls for one full DiNCo question")
    parser.add_argument("--n_thresholds", type=int, default=21)
    parser.add_argument("--demo", action="store_true", help="run on synthetic arrays")
    args = parser.parse_args()

    if args.demo:
        out_dir = args.out_dir or os.path.join(os.environ.get("TEMP", "."), "b_analysis_demo")
        print("DEMO ONLY: synthetic arrays, not experimental results")
        beam_lls, _beams, ptrues, nvcs, sc_nlis, dinco, judge, lengths = make_demo()
    else:
        if not args.results:
            raise SystemExit("--results is required unless --demo is used")
        out_dir = args.out_dir or os.path.join("results", "B", "analysis")
        beam_lls = as_numpy(load_tensor(os.path.join(args.results, "beam_lls_cleaned.pth")))
        ptrues = as_numpy(load_tensor(os.path.join(args.results, "ptrues.pth")))
        nvcs = as_numpy(load_tensor(os.path.join(args.results, "nvcs.pth")))
        sc_nlis = as_numpy(load_tensor(os.path.join(args.results, "sc_nlis.pth")))
        dinco = as_numpy(load_tensor(os.path.join(args.results, "dinco_confs.pth")))
        judge = as_numpy(load_tensor(os.path.join(args.results, "judge-probs.pt")))
        lengths = load_answers_and_lengths(args.results)
        if lengths is None:
            raise FileNotFoundError("beam_strs_cleaned.pkl is needed for answer lengths")

    os.makedirs(out_dir, exist_ok=True)

    n = len(dinco)
    for name, arr in [("ptrues", ptrues), ("nvcs", nvcs), ("sc_nlis", sc_nlis),
                      ("beam_lls", beam_lls), ("judge", judge), ("lengths", lengths)]:
        if len(arr) != n:
            raise ValueError(f"{name} has {len(arr)} rows, dinco has {n}")

    if judge.ndim != 2 or judge.shape[1] < 2:
        raise ValueError("judge-probs.pt must have shape [n, 2] with Yes/No columns")
    correct = (judge[:, 0] > judge[:, 1]).astype(int)

    # Official code computes SC but does not save sc_confs.pth; recompute it.
    sc = np.mean(np.concatenate([sc_nlis, np.ones((n, 1))], axis=1) > 0.9, axis=1)
    verbalized = np.clip(ptrues[:, 0], 0.0, 1.0)
    nvc = np.clip(nvcs, 0.0, 1.0)
    sc = np.clip(sc, 0.0, 1.0)
    dinco = np.clip(dinco, 0.0, 1.0)

    # Length-normalised sequence probability of the main answer.
    token_prob = np.exp(np.clip(beam_lls[:, 0] / lengths, -50.0, 0.0))
    token_prob = np.clip(token_prob, 0.0, 1.0)

    methods = [
        ("Verbalized", verbalized, 2.0),
        ("Self-consistency", sc, 2.0),
        ("DiNCo (NVC only)", nvc, 2.0),
        ("DiNCo + SC", dinco, 2.0),
        ("Token-prob", token_prob, 1.0),
    ]

    metric_rows = []
    for name, conf, calls in methods:
        metric_rows.append({
            "Method": name,
            "Acc": float(correct.mean()),
            "ECE": ece(correct, conf, args.n_bins),
            "Brier": brier(correct, conf),
            "AUROC": safe_auc(correct, conf),
            "AUPRC": safe_ap(correct, conf),
            "SelAcc@60": selective_accuracy(correct, conf, 0.60),
            "SelAcc@80": selective_accuracy(correct, conf, 0.80),
            "RiskCovAUC": risk_coverage_auc(correct, conf),
            "CallsPerQuestion": calls,
        })

    # Cost model: the cheap beam-search stage is shared with full DiNCo, so a
    # question that escalates only pays the extra sampling/NLI part.
    cascade_rows = []
    thresholds = np.linspace(0.0, 1.0, args.n_thresholds)
    for tau in thresholds:
        use_dinco = token_prob < tau
        conf = np.where(use_dinco, dinco, token_prob)
        share = float(use_dinco.mean())
        calls = args.cheap_calls + max(0.0, args.dinco_calls - args.cheap_calls) * share
        cascade_rows.append({
            "threshold": float(tau),
            "share_to_dinco": share,
            "calls_per_question": calls,
            "calls_saved_vs_dinco": float(1.0 - calls / args.dinco_calls),
            "Acc": float(correct.mean()),
            "ECE": ece(correct, conf, args.n_bins),
            "Brier": brier(correct, conf),
            "AUROC": safe_auc(correct, conf),
            "SelAcc@60": selective_accuracy(correct, conf, 0.60),
            "SelAcc@80": selective_accuracy(correct, conf, 0.80),
        })

    metric_path = os.path.join(out_dir, "b_metrics.csv")
    with open(metric_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)

    cascade_path = os.path.join(out_dir, "b_cascade.csv")
    with open(cascade_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cascade_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cascade_rows)

    summary = {
        "results_dir": os.path.abspath(args.results) if args.results else "DEMO (synthetic)",
        "demo": bool(args.demo),
        "n": n,
        "accuracy": float(correct.mean()),
        "n_bins": args.n_bins,
        "cheap_calls": args.cheap_calls,
        "dinco_calls": args.dinco_calls,
        "metrics": metric_rows,
        "cascade": cascade_rows,
    }
    with open(os.path.join(out_dir, "b_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved {metric_path}")
    print(f"Saved {cascade_path}")
    print(f"Saved {os.path.join(out_dir, 'b_summary.json')}")


if __name__ == "__main__":
    main()
