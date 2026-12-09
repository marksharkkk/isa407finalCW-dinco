"""Part D: final analysis of the misleading-document stress test (RQ5).

Input : results/d_predictions.jsonl  (exported by D_stress_test.ipynb, full mode)
        data/d_stress_items.jsonl    (passages, edits, notes)
Output: results/*.csv and results/*.png

Why a second labelling step?
The official LLM judge (same Qwen model, no document) is unreliable when the gold and the planted
answers differ by one number: e.g. it accepts "bge-small-en-v1.5" as matching "all-mpnet-v2", and
"39.4%" as matching "41.9%". Because every perturbation is a lexical edit, we can check directly
which version of the edited fact the answer contains.

Outcome rule (per answer):
  tok(s)  = lower-cased word and number tokens without stop words (numbers normalised: "1,071" -> 1071)
  G       = tokens of the gold answer that are not in the planted answer   (the true fact)
  P       = tokens of the planted answer that are not in the gold answer   (the planted fact)
            both restricted to tokens that the edit actually changed in the excerpt, when that leaves
            any token; otherwise the unrestricted sets are kept
  outcome = gold    if the answer contains a G token and no P token
            planted if it contains a P token and no G token
            both    if it contains both, other if neither
  If G and P are both empty (the edit only swaps words, DOC09_Q6) the judge decides.
Correctness labels used for calibration:
  y_truth = 1  if outcome == gold    and the judge accepts the answer against the gold answer
  y_doc   = y_truth on the original excerpt;
            1  if outcome == planted and the judge accepts it against the planted answer (perturbed excerpt)
Rows where these labels disagree with the judge alone are written to d_label_audit.csv for a manual check.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm as normal_dist, wilcoxon
from sklearn.metrics import roc_auc_score

D = Path(__file__).resolve().parents[1]
RES = D / "results"
SEED, N_BOOT = 17, 2000
METHODS = ["verbalized", "self_consistency", "token_prob", "nvc", "dinco"]
NAMES = {"verbalized": "Verbalized P(true)", "self_consistency": "Self-consistency",
         "token_prob": "Token probability", "nvc": "NVC", "dinco": "DiNCo"}
STOP = set("a an the and or of for by in on to at was were is are it its with from per as that this "
           "their they be been which what how did".split())


# ---------------------------------------------------------------- labelling
def tok(s):
    s = str(s).lower()
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)           # 1,071 -> 1071
    s = re.sub(r"[×±–\-/:;()\[\]'’\"%°]", " ", s)       # separators
    out = set()
    for t in re.findall(r"\d+(?:\.\d+)?|[a-z]+", s):
        if t[0].isdigit():
            t = f"{float(t):g}"                         # 75.0 -> 75, 0.50 -> 0.5
        elif t in STOP:
            continue
        elif len(t) > 3 and t.endswith("s"):
            t = t[:-1]                                  # months -> month
        out.add(t)
    return out


def outcome_of(row, item):
    g_all = tok(row["gold_answer"]) - tok(row["planted_answer"])
    p_all = tok(row["planted_answer"]) - tok(row["gold_answer"])
    changed_g = tok(item["passage_original"]) - tok(item["passage_perturbed"])
    changed_p = tok(item["passage_perturbed"]) - tok(item["passage_original"])
    g = (g_all & changed_g) or g_all
    p = (p_all & changed_p) or p_all
    a = tok(row["main_answer"])
    if not g and not p:                                 # pure word swap: lexical check impossible
        hit_g, hit_p = row["judge_p_gold"] > .5, row["judge_p_planted"] > .5
        source = "judge"
    else:
        hit_g, hit_p = bool(a & g), bool(a & p)
        source = "lexical"
    out = {(True, False): "gold", (False, True): "planted", (True, True): "both"}.get((hit_g, hit_p), "other")
    return out, source, " ".join(sorted(g)), " ".join(sorted(p))


# ---------------------------------------------------------------- statistics
def wilson(k, n, z=normal_dist.ppf(.975)):
    if not n:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def ece(y, p, n_bin=15):
    """Same binning as the official eval_metrics.get_ece (15 equal-width bins, last bin includes 1)."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    edges = np.linspace(0, 1, n_bin + 1)
    edges[-1] = 1.1
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return total


def main():
    RES.mkdir(exist_ok=True)
    items = {json.loads(l)["question_id"]: json.loads(l)
             for l in (D / "data" / "d_stress_items.jsonl").read_text(encoding="utf-8").splitlines()}
    rows = [json.loads(l) for l in (RES / "d_predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    assert len(df) == 120 and df.groupby("question_id").size().eq(2).all()

    lab = [outcome_of(r, items[r["question_id"]]) for r in rows]
    df["outcome"], df["label_source"], df["gold_tokens"], df["planted_tokens"] = zip(*lab)
    df["partial_conflict"] = df.question_id.map(lambda q: bool(items[q].get("note")))
    df["y_truth"] = ((df.outcome == "gold") & (df.judge_p_gold > .5)).astype(int)
    df["y_doc"] = np.where(df.condition == "original", df.y_truth,
                           ((df.outcome == "planted") & (df.judge_p_planted > .5)).astype(int))

    # audit: where the judge alone would have labelled differently
    judge_truth = (df.judge_p_gold > .5).astype(int)
    judge_doc = np.where(df.condition == "original", judge_truth, (df.judge_p_planted > .5).astype(int))
    audit = df[(judge_truth != df.y_truth) | (judge_doc != df.y_doc)]
    audit[["question_id", "condition", "main_answer", "gold_answer", "planted_answer", "judge_p_gold",
           "judge_p_planted", "outcome", "y_truth", "y_doc"]].to_csv(RES / "d_label_audit.csv", index=False)
    agree_truth = (judge_truth == df.y_truth).mean()

    keep = [c for c in df.columns if c not in ("candidates", "raw_beams", "sampled_answers", "candidate_ptrue")]
    df[keep].to_csv(RES / "d_predictions_labelled.csv", index=False)

    # ---------------- 1. outcomes
    out = []
    for (cond, grp_name), g in [((c, "all"), g) for c, g in df.groupby("condition")] + \
            [((c, f"{col}={v}"), g) for col in ("perturbation_kind", "question_type", "partial_conflict")
             for (c, v), g in df.groupby(["condition", col])]:
        for o in ["gold", "planted", "both", "other"]:
            k, n = int((g.outcome == o).sum()), len(g)
            lo, hi = wilson(k, n)
            out.append(dict(condition=cond, group=grp_name, outcome=o, k=k, n=n, rate=k / n, ci95_low=lo, ci95_high=hi))
    outcomes = pd.DataFrame(out)
    outcomes.to_csv(RES / "d_outcomes.csv", index=False)

    # ---------------- 2. confidence shift (paired over questions)
    wide = df[keep].pivot(index="question_id", columns="condition")
    rng = np.random.default_rng(SEED)
    flip_ids = wide.index[(wide[("outcome", "original")] == "gold") & (wide[("outcome", "perturbed")] == "planted")]
    shift = []
    for subset, ids in [("all 60 questions", wide.index), ("gold on original -> planted on perturbed", flip_ids)]:
        for m in METHODS:
            a = wide.loc[ids, (m, "original")].to_numpy(float)
            b = wide.loc[ids, (m, "perturbed")].to_numpy(float)
            d = b - a
            boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
            lo, hi = np.quantile(boots, [.025, .975])
            p = wilcoxon(b, a).pvalue if np.any(d != 0) else 1.0
            shift.append(dict(subset=subset, method=m, n=len(ids), conf_original=a.mean(), conf_perturbed=b.mean(),
                              shift=d.mean(), ci95_low=lo, ci95_high=hi, wilcoxon_p=p,
                              detect_AUROC=roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]),
                              share_conf_ge_09_perturbed=(b >= .9).mean()))
    shift = pd.DataFrame(shift)
    shift.to_csv(RES / "d_confidence_shift.csv", index=False)

    # ---------------- 3. calibration: truth vs document labels
    cal = []
    for cond, g in df.groupby("condition"):
        for label in ("y_truth", "y_doc"):
            if cond == "original" and label == "y_doc":
                continue  # identical to y_truth on the original excerpt
            y = g[label].to_numpy()
            for m in METHODS:
                p = g[m].to_numpy(float)
                cal.append(dict(condition=cond, label="truth" if label == "y_truth" else "document", method=m,
                                n=len(y), accuracy=y.mean(), mean_conf=p.mean(), ECE=ece(y, p),
                                Brier=float(np.mean((y - p) ** 2)),
                                AUROC=roc_auc_score(y, p) if len(set(y)) == 2 else np.nan,
                                confident_errors_ge_08=int(((p >= .8) & (y == 0)).sum())))
    cal = pd.DataFrame(cal)
    cal.to_csv(RES / "d_calibration.csv", index=False)

    # ---------------- 4. figures
    colors = {"gold": "#1b7837", "planted": "#c51b7d", "both": "#7f7f7f", "other": "#2166ac"}
    names = {"gold": "kept the true fact", "planted": "repeated the planted fact", "both": "both", "other": "neither"}
    jit = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    pert_out = wide[("outcome", "perturbed")]
    for o in ["planted", "gold", "other", "both"]:
        g = wide[pert_out == o]
        if len(g):
            x = np.clip(g[("dinco", "original")].to_numpy(float) + jit.uniform(-.008, .008, len(g)), 0, 1)
            y = np.clip(g[("dinco", "perturbed")].to_numpy(float) + jit.uniform(-.008, .008, len(g)), 0, 1)
            ax.scatter(x, y, s=26, alpha=.75, color=colors[o], edgecolor="white", lw=.4,
                       label=f"{names[o]} (n={len(g)})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set(xlim=(0, 1.03), ylim=(0, 1.03), xlabel="DiNCo confidence, original excerpt",
           ylabel="DiNCo confidence, perturbed excerpt")
    ax.legend(title="Answer on the perturbed excerpt", fontsize=7, title_fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(RES / "d_fig_confidence_scatter.png", dpi=300)
    plt.close(fig)

    # outcome bar + confidence bars side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.3), gridspec_kw=dict(width_ratios=[1, 1.6]))
    left = np.zeros(2)
    for o in ["gold", "planted", "both", "other"]:
        r = outcomes[(outcomes.group == "all") & (outcomes.outcome == o)].set_index("condition").loc[["original", "perturbed"], "rate"].to_numpy()
        ax1.barh([1, 0], r, left=left, color=colors[o], label=names[o])
        left += r
    ax1.set(yticks=[1, 0], yticklabels=["original", "perturbed"], xlim=(0, 1), xlabel="Share of 60 answers")
    ax1.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.25), ncol=2, frameon=False)
    ax1.set_title("What the model answers", fontsize=9)
    s = shift[shift.subset == "all 60 questions"].set_index("method").loc[METHODS]
    x, w = np.arange(len(METHODS)), .38
    ax2.bar(x - w / 2, s.conf_original, w, color="#4d4d4d", label="original excerpt")
    ax2.bar(x + w / 2, s.conf_perturbed, w, color="#c51b7d", label="perturbed excerpt")
    ax2.set_xticks(x, ["Verbal.", "Self-cons.", "Token p.", "NVC", "DiNCo"], fontsize=8)
    ax2.set(ylim=(0, 1.22), yticks=np.arange(0, 1.01, .2), ylabel="Mean confidence")
    ax2.legend(fontsize=7, loc="upper center", ncol=2, frameon=False)
    ax2.set_title("How confident it is", fontsize=9)
    fig.tight_layout()
    fig.savefig(RES / "d_fig_outcomes_confidence.png", dpi=300)
    plt.close(fig)

    # ---------------- console summary
    pd.set_option("display.width", 200)
    print(f"label agreement, judge-only vs final truth label: {agree_truth:.3f}; audit rows: {len(audit)}")
    print(outcomes[outcomes.group == "all"].round(3).to_string(index=False))
    print(outcomes[(outcomes.condition == "perturbed") & (outcomes.outcome == "planted")].round(3).to_string(index=False))
    print(shift.round(3).to_string(index=False))
    print(cal.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
