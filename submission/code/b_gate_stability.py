"""B: repeated-holdout check for the cascade gate v2.

Compares the calibrated cheap gates against calibrated DiNCo over ten 50/50
stratified splits. Reports mean/std and paired t-tests. This is a verification
script for ``b_cascade_v2.py``.

Usage:

    python b_gate_stability.py --results results/triviaqa/Qwen3-4B-Instruct-2507-1000
"""

import argparse

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from b_analysis import brier, ece, safe_auc
from b_cascade_v2 import gate_predictions, isotonic_fit_predict, load_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    data = load_features(args.results)
    y = data["y"]
    features = data["features"]
    raw = data["raw"]
    n = data["n"]

    names = ["token_prob", "ptrue", "logistic", "logistic_no_ptrue"]
    rows = {name: {"ece": [], "brier": [], "auroc": []} for name in names}
    rows["DiNCo"] = {"ece": [], "brier": [], "auroc": []}
    rows["raw_token"] = {"ece": [], "brier": [], "auroc": []}
    per_seed = {name: {"ece": [], "brier": [], "auroc": []} for name in names}
    per_seed["DiNCo"] = {"ece": [], "brier": [], "auroc": []}

    for seed in range(args.repeats):
        idx = np.arange(n)
        train, test = train_test_split(idx, test_size=0.5, stratify=y, random_state=seed)
        _, gates_test = gate_predictions(features, train, test, y)
        dinco_test = isotonic_fit_predict(raw["DiNCo"][train], y[train], raw["DiNCo"][test])
        for name in names:
            conf = gates_test[name]
            vals = {
                "ece": ece(y[test], conf),
                "brier": brier(y[test], conf),
                "auroc": safe_auc(y[test], conf),
            }
            for k, v in vals.items():
                rows[name][k].append(v)
                per_seed[name][k].append(v)
        vals = {
            "ece": ece(y[test], dinco_test),
            "brier": brier(y[test], dinco_test),
            "auroc": safe_auc(y[test], dinco_test),
        }
        for k, v in vals.items():
            rows["DiNCo"][k].append(v)
            per_seed["DiNCo"][k].append(v)
        conf = raw["Token-prob"][test]
        rows["raw_token"]["ece"].append(ece(y[test], conf))
        rows["raw_token"]["brier"].append(brier(y[test], conf))
        rows["raw_token"]["auroc"].append(safe_auc(y[test], conf))

    for name, values in rows.items():
        print(name, {k: f"{np.mean(v):.4f} +/- {np.std(v):.4f}" for k, v in values.items()})

    for name in names:
        print("diff", name, "minus DiNCo")
        for k in ["ece", "brier", "auroc"]:
            diff = np.asarray(per_seed[name][k]) - np.asarray(per_seed["DiNCo"][k])
            _, p = stats.ttest_rel(per_seed[name][k], per_seed["DiNCo"][k])
            wins = int((diff < 0).sum()) if k != "auroc" else int((diff > 0).sum())
            print(f"  {k}: {diff.mean():+.4f} +/- {diff.std():.4f}, wins {wins}/{args.repeats}, p={p:.4f}")


if __name__ == "__main__":
    main()
