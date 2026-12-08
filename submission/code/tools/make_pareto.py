"""Build the B cost-calibration Pareto figure from recorded result CSVs."""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")


def read_csv(name):
    with open(os.path.join(DATA, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def curve(rows):
    x = [float(r["calls"]) for r in rows]
    y = [float(r["ECE"]) for r in rows]
    return x, y


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
})

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
panels = [
    ("Development (validation, n=1000)", "cascade_dev_logistic.csv",
     dict(verbalized=0.2673, sc=0.2763, dinco=0.0405)),
    ("Held-out test (train split, n=1000)", "cascade_test.csv",
     dict(verbalized=0.3022, sc=0.2860, dinco=0.0275)),
]

for ax, (title, filename, refs) in zip(axes, panels):
    rows = read_csv(filename)
    x, y = curve(rows)
    ax.plot(x, y, color="#2F6DB3", marker="o", markersize=3.5, linewidth=1.6,
            label="Calibrated gate cascade")
    ax.axhline(refs["dinco"], color="#B03A2E", linestyle="--", linewidth=1.0)
    ax.scatter([1.98], [refs["dinco"]], marker="*", s=90, color="#B03A2E",
               zorder=5, label="Full DiNCo (calibrated)")
    ax.scatter([2.04, 2.04], [refs["verbalized"], refs["sc"]], marker="s",
               s=22, facecolor="white", edgecolor="#6E6E6E", linewidth=1.0,
               zorder=4, label="Verbalized / SC (raw)")
    ax.annotate("gate only", (x[0], y[0]), textcoords="offset points",
                xytext=(4, 7), fontsize=7.5, color="#2F6DB3")
    ax.annotate("full DiNCo", (x[-1], y[-1]), textcoords="offset points",
                xytext=(-30, 8), fontsize=7.5, color="#B03A2E")
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("Generation calls per question")
    ax.set_xlim(0.9, 2.15)
    ax.set_ylim(0.0, 0.32)
    ax.set_xticks([1.0, 1.25, 1.5, 1.75, 2.0])

axes[0].set_ylabel("ECE (15 bins, lower is better)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
           fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))

os.makedirs(FIG, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"cost_calibration_pareto.{ext}"),
                dpi=300, bbox_inches="tight")
print("saved", os.path.join(FIG, "cost_calibration_pareto.png"))
print("saved", os.path.join(FIG, "cost_calibration_pareto.pdf"))
