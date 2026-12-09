"""B: held-out validation for the calibrated cheap gate.

Strict protocol used for the B claim:

    dev  = TriviaQA validation, 1000 questions (already used for exploration)
    test = TriviaQA rc.nocontext train split, 1000 disjoint questions

Everything (gate features, logistic model, isotonic calibrators) is fitted on
dev only. Test is evaluated once. The script also reports a label-count
learning curve, a feature ablation (including expensive NVC/SC features), an
alias-label check, and paired bootstrap intervals against calibrated DiNCo.

Usage:

    python b_gate_validate.py \
        --dev_results results/triviaqa/Qwen3-4B-Instruct-2507-1000 \
        --test_results results/triviaqa/Qwen3-4B-train-1000 \
        --dev_data data/triviaqa_validation.parquet \
        --test_data data/triviaqa_train.parquet \
        --out_dir outputs/gate_validate
"""

import argparse
import csv
import json
import os
import pickle
import re

import numpy as np

from b_analysis import (
    brier,
    ece,
    risk_coverage_auc,
    safe_ap,
    safe_auc,
    selective_accuracy,
)
from b_cascade_v2 import isotonic_fit_predict, load_features


def load_main_answers(results_dir):
    path = os.path.join(results_dir, "beam_strs_cleaned.pkl")
    with open(path, "rb") as f:
        beams = pickle.load(f)
    return [str(b[0]) if b else "" for b in beams]


def load_rows(path, n_qst, seed=17):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(table))[:n_qst]
    return table.take(order).to_pylist()


def normalize_answer(s):
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def alias_labels(rows, main_answers):
    labels = []
    for row, main in zip(rows, main_answers):
        ans = row.get("answer") or {}
        aliases = []
        for key in ("aliases", "normalized_aliases"):
            aliases.extend(ans.get(key) or [])
        for key in ("value", "normalized_value"):
            if ans.get(key):
                aliases.append(ans[key])
        gold = {normalize_answer(a) for a in aliases if str(a).strip()}
        labels.append(int(normalize_answer(main) in gold))
    return np.asarray(labels, dtype=int)


def build_X(features, columns):
    return np.column_stack([features[c] for c in columns])


def fit_logistic(X_dev, y_dev, X_test):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = 5 if len(y_dev) >= 100 else 3
    try:
        model = CalibratedClassifierCV(estimator=base, method="isotonic", cv=cv)
    except TypeError:
        model = CalibratedClassifierCV(base_estimator=base, method="isotonic", cv=cv)
    model.fit(X_dev, y_dev)
    return np.clip(model.predict_proba(X_test)[:, 1], 0.0, 1.0)


def metrics(y, conf):
    return {
        "ECE": ece(y, conf),
        "Brier": brier(y, conf),
        "AUROC": safe_auc(y, conf),
        "AUPRC": safe_ap(y, conf),
        "SelAcc@60": selective_accuracy(y, conf, 0.60),
        "SelAcc@80": selective_accuracy(y, conf, 0.80),
        "RiskCovAUC": risk_coverage_auc(y, conf),
    }


def bootstrap_ci(y, conf, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    values = {"ECE": [], "Brier": [], "AUROC": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        values["ECE"].append(ece(y[idx], conf[idx]))
        values["Brier"].append(brier(y[idx], conf[idx]))
        values["AUROC"].append(safe_auc(y[idx], conf[idx]))
    out = {}
    for key, vals in values.items():
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        out[key] = (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975)))
    return out


def paired_bootstrap(y, conf_a, conf_b, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = {"ECE": [], "Brier": [], "AUROC": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs["ECE"].append(ece(y[idx], conf_a[idx]) - ece(y[idx], conf_b[idx]))
        diffs["Brier"].append(brier(y[idx], conf_a[idx]) - brier(y[idx], conf_b[idx]))
        auc_a = safe_auc(y[idx], conf_a[idx])
        auc_b = safe_auc(y[idx], conf_b[idx])
        if np.isfinite(auc_a) and np.isfinite(auc_b):
            diffs["AUROC"].append(auc_a - auc_b)
    out = {}
    for key, vals in diffs.items():
        vals = np.asarray(vals, dtype=float)
        mean = float(np.mean(vals))
        lo = float(np.quantile(vals, 0.025))
        hi = float(np.quantile(vals, 0.975))
        p = 2.0 * min(float((vals <= 0).mean()), float((vals >= 0).mean()))
        point = metrics(y, conf_a)[key] - metrics(y, conf_b)[key]
        out[key] = {"mean": mean, "point": point, "lo": lo, "hi": hi, "p": min(1.0, p)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev_results", required=True)
    parser.add_argument("--test_results", required=True)
    parser.add_argument("--dev_data", required=True)
    parser.add_argument("--test_data", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_qst", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    dev = load_features(args.dev_results)
    test = load_features(args.test_results)
    y_dev, y_test = dev["y"], test["y"]
    f_dev, f_test = dev["features"], test["features"]
    f_dev["nvc"] = dev["raw"]["NVC"]
    f_test["nvc"] = test["raw"]["NVC"]
    f_dev["sc"] = dev["raw"]["Self-consistency"]
    f_test["sc"] = test["raw"]["Self-consistency"]

    sets = {
        "gate_cheap": ["token_prob", "margin", "ptrue", "log_len"],
        "gate_no_ptrue": ["token_prob", "margin", "log_len"],
        "gate_plus_nvc": ["token_prob", "margin", "ptrue", "log_len", "nvc"],
        "gate_plus_sc": ["token_prob", "margin", "ptrue", "log_len", "sc"],
        "gate_plus_both": ["token_prob", "margin", "ptrue", "log_len", "nvc", "sc"],
    }

    confs = {
        "Verbalized_raw": test["raw"]["Verbalized"],
        "SC_raw": test["raw"]["Self-consistency"],
        "NVC_raw": test["raw"]["NVC"],
        "DiNCo_raw": test["raw"]["DiNCo"],
        "Token_raw": test["raw"]["Token-prob"],
        "Token_cal": isotonic_fit_predict(
            dev["raw"]["Token-prob"], y_dev, test["raw"]["Token-prob"]
        ),
        "Ptrue_cal": isotonic_fit_predict(
            dev["raw"]["Verbalized"], y_dev, test["raw"]["Verbalized"]
        ),
        "DiNCo_cal": isotonic_fit_predict(
            dev["raw"]["DiNCo"], y_dev, test["raw"]["DiNCo"]
        ),
    }
    for name, cols in sets.items():
        confs[name] = fit_logistic(build_X(f_dev, cols), y_dev, build_X(f_test, cols))

    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for name, conf in confs.items():
        row = {"method": name}
        row.update(metrics(y_test, conf))
        ci = bootstrap_ci(y_test, conf, args.n_boot, args.seed)
        row.update({
            "ECE_lo": ci["ECE"][0], "ECE_hi": ci["ECE"][1],
            "Brier_lo": ci["Brier"][0], "Brier_hi": ci["Brier"][1],
            "AUROC_lo": ci["AUROC"][0], "AUROC_hi": ci["AUROC"][1],
        })
        rows.append(row)

    with open(os.path.join(args.out_dir, "b_gate_validate.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    paired_rows = []
    for name in sets:
        diffs = paired_bootstrap(y_test, confs[name], confs["DiNCo_cal"], args.n_boot, args.seed)
        row = {"method": name, "baseline": "DiNCo_cal"}
        for key, val in diffs.items():
            row.update({f"{key}_diff": val["point"], f"{key}_bootstrap_mean": val["mean"], f"{key}_lo": val["lo"],
                        f"{key}_hi": val["hi"], f"{key}_p": val["p"]})
        paired_rows.append(row)
    with open(os.path.join(args.out_dir, "b_gate_paired.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        writer.writeheader()
        writer.writerows(paired_rows)

    from sklearn.model_selection import StratifiedShuffleSplit

    curve = []
    for n_labels in (25, 50, 100, 200, 400, 800, 1000):
        for rep in range(args.repeats):
            if n_labels >= len(y_dev):
                subset = np.arange(len(y_dev))
            else:
                splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_labels, random_state=rep)
                subset, _ = next(splitter.split(np.zeros(len(y_dev)), y_dev))
            X_dev = build_X(f_dev, sets["gate_cheap"])[subset]
            y_sub = y_dev[subset]
            gate_conf = fit_logistic(X_dev, y_sub, build_X(f_test, sets["gate_cheap"]))
            dinco_conf = isotonic_fit_predict(
                dev["raw"]["DiNCo"][subset], y_sub, test["raw"]["DiNCo"]
            )
            curve.append({
                "n_labels": n_labels,
                "repeat": rep,
                "gate_ECE": ece(y_test, gate_conf),
                "gate_Brier": brier(y_test, gate_conf),
                "gate_AUROC": safe_auc(y_test, gate_conf),
                "dinco_ECE": ece(y_test, dinco_conf),
                "dinco_Brier": brier(y_test, dinco_conf),
                "dinco_AUROC": safe_auc(y_test, dinco_conf),
            })
    with open(os.path.join(args.out_dir, "b_gate_learning_curve.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve[0].keys()))
        writer.writeheader()
        writer.writerows(curve)

    test_rows = load_rows(args.test_data, args.n_qst, args.seed)
    main_answers = load_main_answers(args.test_results)
    y_alias = alias_labels(test_rows, main_answers)
    alias_rows = []
    for name in ("gate_cheap", "DiNCo_cal", "Token_cal"):
        conf = confs[name]
        alias_rows.append({
            "method": name,
            "judge_acc": float(y_test.mean()),
            "alias_acc": float(y_alias.mean()),
            "agreement": float((y_test == y_alias).mean()),
            "alias_ECE": ece(y_alias, conf),
            "alias_Brier": brier(y_alias, conf),
            "alias_AUROC": safe_auc(y_alias, conf),
        })
    with open(os.path.join(args.out_dir, "b_gate_alias.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(alias_rows[0].keys()))
        writer.writeheader()
        writer.writerows(alias_rows)

    cascade_rows = []
    gate_test = confs["gate_cheap"]
    gate_dev = fit_logistic(build_X(f_dev, sets["gate_cheap"]), y_dev, build_X(f_dev, sets["gate_cheap"]))
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        if share <= 0.0:
            tau = -1.0
        elif share >= 1.0:
            tau = 2.0
        else:
            tau = float(np.quantile(gate_dev, share))
        use = gate_test < tau
        conf = np.where(use, confs["DiNCo_cal"], gate_test)
        row = {"share_target": share, "share_to_dinco": float(use.mean()),
               "calls": 1.0 + float(use.mean())}
        row.update(metrics(y_test, conf))
        cascade_rows.append(row)
    with open(os.path.join(args.out_dir, "b_gate_cascade_test.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cascade_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cascade_rows)

    with open(os.path.join(args.out_dir, "b_gate_validate.json"), "w", encoding="utf-8") as f:
        json.dump({
            "dev_results": os.path.abspath(args.dev_results),
            "test_results": os.path.abspath(args.test_results),
            "n_dev": int(len(y_dev)),
            "n_test": int(len(y_test)),
            "test_judge_acc": float(y_test.mean()),
            "test_alias_acc": float(y_alias.mean()),
            "methods": rows,
            "paired": paired_rows,
            "alias": alias_rows,
            "cascade": cascade_rows,
        }, f, indent=2)

    print("saved", os.path.join(args.out_dir, "b_gate_validate.csv"))
    for row in rows:
        if row["method"] in ("gate_cheap", "DiNCo_cal", "Token_cal", "Verbalized_raw"):
            print(row["method"], {k: round(row[k], 4) for k in ("ECE", "Brier", "AUROC")})
    for row in paired_rows:
        if row["method"] == "gate_cheap":
            print("paired gate vs DiNCo", {k: round(row[k], 4) for k in row if k.endswith("_diff")})


if __name__ == "__main__":
    main()
