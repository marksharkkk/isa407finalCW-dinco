"""Check curated B_deliverables/data against the raw remote CSVs."""

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CUR = os.path.join(ROOT, "results", "tables")
RAW = os.path.join(ROOT, "results", "raw")


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


mismatches = []


def check(label, a, b, tol=6e-4):
    if a is None or b is None:
        if a != b:
            mismatches.append((label, a, b))
        return
    if abs(a - b) > tol:
        mismatches.append((label, a, b))


def by(rows, key):
    return {r[key]: r for r in rows}


# 1. main dev
cur = by(read(os.path.join(CUR, "main_results_dev.csv")), "Method")
raw = by(read(os.path.join(RAW, "run1000", "b_metrics.csv")), "Method")
name_map = {"NVC": "DiNCo (NVC only)", "DiNCo": "DiNCo + SC"}
for name, row in cur.items():
    r = raw[name_map.get(name, name)]
    for col in ("ECE", "Brier", "AUROC", "AUPRC", "SelAcc@60", "SelAcc@80", "RiskCovAUC", "CallsPerQuestion"):
        check(f"main/{name}/{col}", num(row[col]), num(r[col]))

# 2. ablation
cur = read(os.path.join(CUR, "ablation_dev.csv"))
raw = read(os.path.join(RAW, "run1000", "b_ablation.csv"))
raw_by = {(int(r["k_candidates"]), int(r["nli"])): r for r in raw}
for row in cur:
    r = raw_by[(int(row["k_candidates"]), int(row["nli"]))]
    check(f"ablation/{row['k_candidates']}/{row['nli']}", num(row["ECE"]), num(r["ECE"]))

# 3. strict test
cur = by(read(os.path.join(CUR, "strict_test.csv")), "Method")
raw = by(read(os.path.join(RAW, "gate_validate", "b_gate_validate.csv")), "method")
name_map = {
    "Verbalized": "Verbalized_raw",
    "Self-consistency": "SC_raw",
    "NVC": "NVC_raw",
    "Token-prob_raw": "Token_raw",
    "Token-prob_cal": "Token_cal",
}
for name, row in cur.items():
    r = raw[name_map.get(name, name)]
    for col in ("ECE", "Brier", "AUROC"):
        check(f"test/{name}/{col}", num(row[col]), num(r[col]))

# 4. paired
raw = read(os.path.join(RAW, "gate_validate", "b_gate_paired.csv"))
raw_by = {}
for r in raw:
    raw_by[f"{r['method']}_vs_{r['baseline']}"] = r
for row in read(os.path.join(CUR, "paired_gate_vs_dinco.csv")):
    key = row["comparison"].replace("_vs_DiNCo", "_vs_DiNCo_cal")
    r = raw_by[key]
    metric = row["metric"]
    check(f"paired/{row['comparison']}/{metric}/diff", num(row["diff"]), num(r[f"{metric}_diff"]))
    check(f"paired/{row['comparison']}/{metric}/lo", num(row["ci_low"]), num(r[f"{metric}_lo"]))
    check(f"paired/{row['comparison']}/{metric}/hi", num(row["ci_high"]), num(r[f"{metric}_hi"]))
    check(f"paired/{row['comparison']}/{metric}/p", num(row["p"]), num(r[f"{metric}_p"]))

# 5. learning curve aggregate
raw = read(os.path.join(RAW, "gate_validate", "b_gate_learning_curve.csv"))
agg = {}
for r in raw:
    n = int(r["n_labels"])
    agg.setdefault(n, []).append(r)
for row in read(os.path.join(CUR, "learning_curve_summary.csv")):
    n = int(row["n_labels"])
    group = agg[n]
    for col in ("gate_ECE", "gate_Brier", "gate_AUROC", "dinco_ECE", "dinco_Brier", "dinco_AUROC"):
        mean = sum(float(r[col]) for r in group) / len(group)
        check(f"curve/{n}/{col}", num(row[col]), mean, tol=1e-4)

# 6. alias
cur = by(read(os.path.join(CUR, "alias_check.csv")), "method")
raw = by(read(os.path.join(RAW, "gate_validate", "b_gate_alias.csv")), "method")
for name, row in cur.items():
    r = raw[name]
    for col in ("judge_acc", "alias_acc", "agreement", "alias_ECE", "alias_Brier", "alias_AUROC"):
        check(f"alias/{name}/{col}", num(row[col]), num(r[col]))

# 7. cascade test
cur = read(os.path.join(CUR, "cascade_test.csv"))
raw = read(os.path.join(RAW, "gate_validate", "b_gate_cascade_test.csv"))
raw_by = {float(r["share_target"]): r for r in raw}
for row in cur:
    r = raw_by[float(row["share_target"])]
    for col in ("share_to_dinco", "calls", "ECE", "Brier", "AUROC"):
        check(f"cascade_test/{row['share_target']}/{col}", num(row[col]), num(r[col]))

# 8. dev cascade logistic
cur = read(os.path.join(CUR, "cascade_dev_logistic.csv"))
raw = [r for r in read(os.path.join(RAW, "run1000", "b_cascade_v2.csv")) if r["gate"] == "logistic"]
raw_by = {float(r["share_target"]): r for r in raw}
for row in cur:
    r = raw_by[float(row["share_target"])]
    for col in ("share_to_dinco", "calls", "ECE", "Brier", "AUROC"):
        check(f"cascade_dev/{row['share_target']}/{col}", num(row[col]), num(r[col]))

if mismatches:
    print("MISMATCHES", len(mismatches))
    for item in mismatches[:30]:
        print(item)
    raise SystemExit(1)
print("PASS: curated tables match raw outputs within rounding tolerance")
