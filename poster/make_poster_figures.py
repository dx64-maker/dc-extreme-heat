"""
poster/make_poster_figures.py -- print-quality figures for the 24x36 in poster.

Reads only files written by run_pipeline.py (outputs/ and data/processed/),
so it never retrains anything. Run after the pipeline:

    python poster/make_poster_figures.py      -> poster/figures/*.png (300 dpi)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "poster" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# colour follows the entity (validated categorical slots 1-3 + neutral grey for the
# naive reference); every bar also carries a printed value label.
C = {"random_forest": "#257de0", "logistic_regression": "#f47230",
     "persistence": "#00b894", "seasonal_baseline": "#9c9c9c"}
NAME = {"random_forest": "Random forest", "logistic_regression": "Logistic regression",
        "persistence": "Persistence rule", "seasonal_baseline": "Seasonal baseline"}
ORDER = ["random_forest", "logistic_regression", "persistence", "seasonal_baseline"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 17, "axes.titlesize": 19,
    "axes.labelsize": 17, "xtick.labelsize": 15, "ytick.labelsize": 15,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 15, "savefig.dpi": 300,
})
W = 8.2  # inches = one poster column

metrics = pd.read_csv(OUT / "metrics_test.csv").set_index("model")
onset = pd.read_csv(OUT / "metrics_onset_test.csv").set_index("model")
ci = pd.read_csv(OUT / "bootstrap_ci_test.csv")
cal = pd.read_csv(OUT / "calibration_brier.csv")
imp = pd.read_csv(OUT / "rf_permutation_importance.csv")
pred = pd.read_csv(OUT / "predictions_test.csv", parse_dates=["date"])
table = pd.read_csv(ROOT / "data" / "processed" / "model_table.csv", parse_dates=["date"])
summary = json.loads((OUT / "run_summary.json").read_text())
thr_c, thr_f = summary["extreme_threshold_C"], summary["extreme_threshold_F"]


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. data overview --------------------------------------------------------------
per_year = table.groupby(table.date.dt.year)["y"].sum()
split = table.groupby(table.date.dt.year)["split"].first()
sc = {"train": "#9fb7d9", "val": "#5b8ed6", "test": "#1f4e9c"}
fig, ax = plt.subplots(figsize=(W, 3.5))
ax.bar(per_year.index, per_year.values, color=[sc[split[y]] for y in per_year.index],
       width=0.8, edgecolor="white", linewidth=1)
ax.set_ylabel("Extreme days\n(May–Sep)")
ax.grid(axis="x", visible=False)
ax.set_xlim(1989.2, 2025.8)
from matplotlib.patches import Patch
n_ev = table.groupby("split")["y"].sum()
ax.legend(handles=[Patch(color=sc["train"], label=f"Train 1990–2015 ({n_ev['train']} events)"),
                   Patch(color=sc["val"], label=f"Validation 2016–20 ({n_ev['val']})"),
                   Patch(color=sc["test"], label=f"Test 2021–25 ({n_ev['test']})")],
          loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=12.5, handlelength=1.2,
          columnspacing=1.0, borderaxespad=0.2)
save(fig, "p_data.png")

# 2. headline: AP and F1 with 95% block-bootstrap intervals -------------------------
fig, axes = plt.subplots(1, 2, figsize=(W, 4.0), sharey=True)
ypos = np.arange(len(ORDER))[::-1]
for ax, met, title in [(axes[0], "AP", "Average precision"), (axes[1], "F1", "F1 at frozen threshold")]:
    for y, m in zip(ypos, ORDER):
        val = metrics.loc[m, met]
        r = ci[(ci.model_or_difference == m) & (ci.metric == met)].iloc[0]
        ax.barh(y, val, color=C[m], height=0.62)
        ax.errorbar(val, y, xerr=[[val - r.ci_low], [r.ci_high - val]], fmt="none",
                    ecolor=INK, elinewidth=1.6, capsize=5)
        ax.text(r.ci_high + 0.02, y, f"{val:.2f}", va="center", fontsize=15, color=INK)
    ax.set_xlim(0, 1)
    ax.set_title(title, loc="left", color=INK)
    ax.grid(axis="y", visible=False)
axes[0].axvline(metrics.loc["random_forest", "event_rate"], color=INK2, ls=":", lw=1.5)
axes[0].set_yticks(ypos, [NAME[m] for m in ORDER])
fig.tight_layout(w_pad=1.5)
save(fig, "p_main.png")

# 3. precision-recall curves ---------------------------------------------------------
y = pred["y"].to_numpy()
fig, ax = plt.subplots(figsize=(W, 4.6))
for m in ["random_forest", "logistic_regression", "seasonal_baseline"]:
    p, r, _ = precision_recall_curve(y, pred[f"prob_{m}"])
    ax.step(r, p, where="post", color=C[m], lw=2.2,
            label=f"{NAME[m]} (AP {average_precision_score(y, pred[f'prob_{m}']):.2f})")
pp = metrics.loc["persistence"]
ax.plot(pp.recall, pp.precision, "o", ms=13, color=C["persistence"], mec="white", mew=2,
        label=f"Persistence rule (P {pp.precision:.2f}, R {pp.recall:.2f})")
ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.02), ylim=(0, 1.05))
ax.legend(loc="upper right", fontsize=14)
save(fig, "p_pr.png")

# 4. all events vs onset events (recall) --------------------------------------------
fig, ax = plt.subplots(figsize=(W, 3.9))
x = np.arange(len(ORDER))
w = 0.36
for i, m in enumerate(ORDER):
    a, o = metrics.loc[m], onset.loc[m]
    ax.bar(i - w / 2 - 0.01, a.recall, w, color=C[m])
    ax.bar(i + w / 2 + 0.01, o.recall, w, color=C[m], hatch="///", edgecolor="white", alpha=0.55)
    ax.text(i - w / 2 - 0.01, a.recall + 0.02, f"{int(a.TP)}/{int(a.TP + a.FN)}", ha="center", fontsize=14)
    ax.text(i + w / 2 + 0.01, o.recall + 0.02, f"{int(o.TP)}/{int(o.TP + o.FN)}", ha="center", fontsize=14)
ax.set_xticks(x, [NAME[m].replace(" ", "\n", 1) for m in ORDER], fontsize=14)
ax.set_ylabel("Recall (events caught)")
ax.set_ylim(0, 1.0)
ax.grid(axis="x", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#8a8a8a", label="All 29 test events"),
                   Patch(facecolor="#c8c8c8", hatch="///", edgecolor="white",
                         label="14 onset events (day before not extreme)")],
          loc="upper left", fontsize=13, ncol=1)
save(fig, "p_onset.png")

# 5. calibration: Brier before/after ------------------------------------------------
t = cal[cal.split == "test"].set_index("model")
rows = [("Random forest\n(raw, class-weighted)", t.loc["random_forest", "brier_raw"], C["random_forest"], 0.45),
        ("Logistic regression\n(raw, class-weighted)", t.loc["logistic_regression", "brier_raw"], C["logistic_regression"], 0.45),
        ("Seasonal baseline", metrics.loc["seasonal_baseline", "Brier"], C["seasonal_baseline"], 1),
        ("Persistence rule", metrics.loc["persistence", "Brier"], C["persistence"], 1),
        ("Logistic regression\n(Platt-calibrated)", t.loc["logistic_regression", "brier_calibrated"], C["logistic_regression"], 1),
        ("Random forest\n(Platt-calibrated)", t.loc["random_forest", "brier_calibrated"], C["random_forest"], 1)]
fig, ax = plt.subplots(figsize=(W, 3.3))
for i, (lab, v, c, a) in enumerate(rows):
    ax.barh(i, v, color=c, alpha=a, height=0.65)
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=15)
ax.set_yticks(range(len(rows)), [r[0].replace("\n", " ") for r in rows], fontsize=13)
ax.set_xlabel("Brier score on test (lower is better)")
ax.set_xlim(0, 0.12)
ax.grid(axis="y", visible=False)
save(fig, "p_brier.png")

# 6. random-forest permutation importance --------------------------------------------
pretty = {"tmax_lag1": "Max temp, yesterday", "tmin_lag1": "Min temp, yesterday",
          "tmax_max7": "Max temp, past 7-day peak", "prcp_sum7": "Rain, past 7 days",
          "tmax_lag2": "Max temp, 2 days ago", "dtr_lag1": "Day–night range, yesterday",
          "tmax_mean7": "Max temp, 7-day mean", "tmin_mean7": "Min temp, 7-day mean",
          "doy_cos": "Season (day of year, cos)", "doy_sin": "Season (day of year, sin)",
          "tmax_change1": "Max temp change, yesterday", "n_extreme7": "Extreme days, past 7",
          "prcp_lag1": "Rain, yesterday", "tmax_lag3": "Max temp, 3 days ago"}
top = imp.head(8).iloc[::-1]
fig, ax = plt.subplots(figsize=(W, 4.2))
ax.barh([pretty.get(f, f) for f in top.feature], top.importance_mean, color=C["random_forest"],
        xerr=top.importance_std, error_kw=dict(ecolor=INK2, elinewidth=1.3, capsize=4), height=0.62)
ax.set_xlabel("Drop in validation AP when feature is shuffled")
ax.grid(axis="y", visible=False)
save(fig, "p_importance.png")

print("poster figures written to", FIG)
