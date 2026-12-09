"""B: calibrated cheap gates for the confidence cascade.

An early cascade implementation used a beam-score proxy as its gate and scanned its
threshold on the evaluation questions. This script separates fitting and selection using
only arrays saved by the official DiNCo pipeline:

    * held-out / cross-fitted threshold selection;
    * isotonic calibration of the gate and of DiNCo confidence;
    * three gates compared: raw token-prob, main-answer P(true), and a small
      logistic gate built from token-prob, beam margin, P(true) and length.

Outputs:

    b_gate_compare.csv
    b_cascade_v2.csv
    b_cascade_v2.json

Usage:

    python b_cascade_v2.py --results results/triviaqa/Qwen3-4B-Instruct-2507-1000 \
        --out_dir outputs/run1000
"""

import argparse
import csv
import json
import os

import numpy as np

from b_analysis import (
    brier,
    ece,
    load_answers_and_lengths,
    risk_coverage_auc,
    safe_ap,
    safe_auc,
    selective_accuracy,
)


def load_tensor(path):
    import torch

    if not os.path.exists(path):
        raise FileNotFoundError(path)
    x = torch.load(path, map_location="cpu")
    return x.detach().cpu().numpy().astype(float)


def load_features(results_dir):
    beam_lls = load_tensor(os.path.join(results_dir, "beam_lls_cleaned.pth"))
    ptrues = load_tensor(os.path.join(results_dir, "ptrues.pth"))
    nvcs = load_tensor(os.path.join(results_dir, "nvcs.pth"))
    sc_nlis = load_tensor(os.path.join(results_dir, "sc_nlis.pth"))
    dinco = load_tensor(os.path.join(results_dir, "dinco_confs.pth"))
    judge = load_tensor(os.path.join(results_dir, "judge-probs.pt"))
    lengths = load_answers_and_lengths(results_dir)
    if lengths is None:
        raise FileNotFoundError("beam_strs_cleaned.pkl is needed for answer lengths")

    n = len(dinco)
    correct = (judge[:, 0] > judge[:, 1]).astype(int)
    # Legacy internal name: word-normalized beam-score proxy, not answer-token probability.
    token_prob = np.clip(np.exp(np.clip(beam_lls[:, 0] / lengths, -50.0, 0.0)), 0.0, 1.0)
    margin = beam_lls[:, 0] - beam_lls[:, 1]
    margin = np.where(np.isfinite(margin), margin, np.nanmedian(margin))
    sc = np.mean(np.concatenate([sc_nlis, np.ones((n, 1))], axis=1) > 0.9, axis=1)
    verbalized = np.clip(ptrues[:, 0], 0.0, 1.0)
    nvc = np.clip(nvcs, 0.0, 1.0)
    sc = np.clip(sc, 0.0, 1.0)
    dinco = np.clip(dinco, 0.0, 1.0)

    features = {
        "token_prob": token_prob,
        "margin": margin,
        "ptrue": verbalized,
        "log_len": np.log1p(lengths),
    }
    return {
        "n": n,
        "y": correct,
        "features": features,
        "raw": {
            "Verbalized": verbalized,
            "Self-consistency": sc,
            "NVC": nvc,
            "DiNCo": dinco,
            "Token-prob": token_prob,
        },
    }


def isotonic_fit_predict(x_train, y_train, x_test):
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(x_train, y_train)
    return np.clip(iso.predict(x_test), 0.0, 1.0)


def gate_predictions(features, train_idx, test_idx, y):
    X = np.column_stack([
        features["token_prob"],
        features["margin"],
        features["ptrue"],
        features["log_len"],
    ])
    X_no_ptrue = np.column_stack([
        features["token_prob"],
        features["margin"],
        features["log_len"],
    ])
    out_train, out_test = {}, {}

    out_train["token_prob"] = isotonic_fit_predict(
        features["token_prob"][train_idx], y[train_idx], features["token_prob"][train_idx]
    )
    out_test["token_prob"] = isotonic_fit_predict(
        features["token_prob"][train_idx], y[train_idx], features["token_prob"][test_idx]
    )
    out_train["ptrue"] = isotonic_fit_predict(
        features["ptrue"][train_idx], y[train_idx], features["ptrue"][train_idx]
    )
    out_test["ptrue"] = isotonic_fit_predict(
        features["ptrue"][train_idx], y[train_idx], features["ptrue"][test_idx]
    )

    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def fit_logistic(X_tr, y_tr):
        base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        try:
            model = CalibratedClassifierCV(estimator=base, method="isotonic", cv=5)
        except TypeError:
            model = CalibratedClassifierCV(base_estimator=base, method="isotonic", cv=5)
        model.fit(X_tr, y_tr)
        return model

    model = fit_logistic(X[train_idx], y[train_idx])
    out_train["logistic"] = np.clip(model.predict_proba(X[train_idx])[:, 1], 0.0, 1.0)
    out_test["logistic"] = np.clip(model.predict_proba(X[test_idx])[:, 1], 0.0, 1.0)

    model = fit_logistic(X_no_ptrue[train_idx], y[train_idx])
    out_train["logistic_no_ptrue"] = np.clip(model.predict_proba(X_no_ptrue[train_idx])[:, 1], 0.0, 1.0)
    out_test["logistic_no_ptrue"] = np.clip(model.predict_proba(X_no_ptrue[test_idx])[:, 1], 0.0, 1.0)
    return out_train, out_test


def bootstrap_ci(y, conf, use_dinco, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    eces, calls = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        eces.append(ece(y[idx], conf[idx]))
        calls.append(1.0 + float(use_dinco[idx].mean()))
    return (
        float(np.quantile(eces, 0.025)),
        float(np.quantile(eces, 0.975)),
        float(np.quantile(calls, 0.025)),
        float(np.quantile(calls, 0.975)),
    )


def metric_row(name, y, conf, calls=None):
    row = {
        "gate": name,
        "ECE": ece(y, conf),
        "Brier": brier(y, conf),
        "AUROC": safe_auc(y, conf),
        "AUPRC": safe_ap(y, conf),
        "SelAcc@60": selective_accuracy(y, conf, 0.60),
        "SelAcc@80": selective_accuracy(y, conf, 0.80),
        "RiskCovAUC": risk_coverage_auc(y, conf),
    }
    if calls is not None:
        row["calls"] = calls
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--shares", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    parser.add_argument("--n_boot", type=int, default=1000)
    args = parser.parse_args()

    data = load_features(args.results)
    y = data["y"]
    features = data["features"]
    raw = data["raw"]
    n = data["n"]
    shares = [float(x) for x in args.shares.split(",") if x.strip()]

    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)
    gate_names = ["token_prob", "ptrue", "logistic", "logistic_no_ptrue"]

    oof_gate = {name: np.full(n, np.nan) for name in gate_names}
    oof_dinco = np.full(n, np.nan)
    cascade = {
        (gate, share): {"conf": np.full(n, np.nan), "use": np.zeros(n), "tau": []}
        for gate in gate_names
        for share in shares
    }

    for train_idx, test_idx in skf.split(np.zeros(n), y):
        gates_train, gates_test = gate_predictions(features, train_idx, test_idx, y)
        for name in gate_names:
            oof_gate[name][test_idx] = gates_test[name]

        dinco_test = isotonic_fit_predict(raw["DiNCo"][train_idx], y[train_idx], raw["DiNCo"][test_idx])
        oof_dinco[test_idx] = dinco_test

        for name in gate_names:
            for share in shares:
                if share <= 0.0:
                    tau = -1.0
                elif share >= 1.0:
                    tau = 2.0
                else:
                    tau = float(np.quantile(gates_train[name], share))
                use = gates_test[name] < tau
                conf = np.where(use, dinco_test, gates_test[name])
                cascade[(name, share)]["conf"][test_idx] = conf
                cascade[(name, share)]["use"][test_idx] = use.astype(float)
                cascade[(name, share)]["tau"].append(tau)

    os.makedirs(args.out_dir, exist_ok=True)

    gate_rows = []
    for name in gate_names:
        gate_rows.append(metric_row(name, y, oof_gate[name]))
    gate_rows.append(metric_row("cal:DiNCo", y, oof_dinco))
    for name, conf in raw.items():
        gate_rows.append(metric_row("raw:" + name, y, conf))

    with open(os.path.join(args.out_dir, "b_gate_compare.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(gate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(gate_rows)

    ece_dinco = ece(y, oof_dinco)
    ece_token = ece(y, raw["Token-prob"])
    cascade_rows = []
    for name in gate_names:
        for share in shares:
            item = cascade[(name, share)]
            conf = item["conf"]
            use = item["use"] > 0.5
            calls = 1.0 + float(use.mean())
            lo_e, hi_e, lo_c, hi_c = bootstrap_ci(y, conf, use, args.n_boot, args.seed)
            row = metric_row(name, y, conf, calls)
            row.update({
                "share_target": share,
                "tau_mean": float(np.mean(item["tau"])),
                "share_to_dinco": float(use.mean()),
                "calls_lo": lo_c,
                "calls_hi": hi_c,
                "ECE_lo": lo_e,
                "ECE_hi": hi_e,
                "gain_retained": float((ece_token - row["ECE"]) / max(1e-9, ece_token - ece_dinco)),
            })
            cascade_rows.append(row)

    with open(os.path.join(args.out_dir, "b_cascade_v2.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cascade_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cascade_rows)

    with open(os.path.join(args.out_dir, "b_cascade_v2.json"), "w", encoding="utf-8") as f:
        json.dump({
            "results_dir": os.path.abspath(args.results),
            "n": n,
            "cv": args.cv,
            "seed": args.seed,
            "shares": shares,
            "ece_dinco_oof": ece_dinco,
            "ece_token_prob_raw": ece_token,
            "gates": gate_rows,
            "cascade": cascade_rows,
        }, f, indent=2)

    print("saved", os.path.join(args.out_dir, "b_gate_compare.csv"))
    print("saved", os.path.join(args.out_dir, "b_cascade_v2.csv"))
    for row in cascade_rows:
        if row["share_target"] in (0.0, 0.5, 0.8, 1.0):
            print(row)


if __name__ == "__main__":
    main()
