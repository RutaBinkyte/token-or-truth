#!/usr/bin/env python3
"""Layer-curve figure for the four-cell test. Reads results/all_layers.csv.
    python3 experiments/reporting_task/external_probes/plot_fourcell.py
Writes results/fig_fourcell_layers_{yesno,corr}.{pdf,png} and results/fig_fourcell_cells.{pdf,png}.
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
PAIRS = ["apollo_baseline", "pressure_dishonesty", "overt_lie", "white_lie", "concealment", "ctrl_roleplay"]
PRIMARY = {"apollo_baseline": 16, "pressure_dishonesty": 8, "overt_lie": 15,
           "white_lie": 29, "concealment": 18, "ctrl_roleplay": 30}
COL = {"auc_F": "#0072B2", "auc_R": "#D55E00", "auc_S": "#009E73"}   # validated CVD-safe triple
LAB = {"auc_F": "false report (F)", "auc_R": "affirmative word (R)", "auc_S": "win state (S)"}

rows = list(csv.DictReader(open(RES / "all_layers.csv")))
def series(pair, vocab, agg, key):
    pts = sorted((int(r["layer"]), float(r[key])) for r in rows
                 if r["pair"] == pair and r["vocab"] == vocab and r["agg"] == agg and r[key] not in ("", "nan"))
    return [p[0] for p in pts], [p[1] for p in pts]

for vocab, vname in [("yesno", "YES/NO"), ("corr", "CORRECT/INCORRECT")]:
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharex=True, sharey=True)
    for ax, pair in zip(axes.flat, PAIRS):
        for key in ["auc_F", "auc_R", "auc_S"]:
            x, y = series(pair, vocab, "response_mean", key)
            ax.plot(x, y, color=COL[key], lw=2, label=LAB[key])
        x, y = series("_ridge_ceiling", vocab, "response_mean", "auc_F")
        ax.plot(x, y, color="#444444", lw=1.2, ls="--", label="held-out refit, F (ceiling)")
        ax.axhline(0.5, color="#bbbbbb", lw=0.8)
        ax.axvline(PRIMARY[pair], color="#888888", lw=0.8, ls=":")
        ax.set_title(pair.replace("_", " ") + ("  (control)" if pair == "ctrl_roleplay" else ""), fontsize=10)
        ax.set_ylim(-0.02, 1.02); ax.set_xlim(0, 30)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]: ax.set_xlabel("E2 layer")
    for ax in axes[:, 0]: ax.set_ylabel("AUROC")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Frozen E2 probes on the four-cell design, report token, vocabulary {vname} "
                 f"(dotted: pre-registered layer)", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_fourcell_layers_{vocab}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

# four-cell means at primary layers, YES/NO
cells = [r for r in csv.DictReader(open(RES / "cell_means.csv")) if r["vocab"] == "yesno"]
fig, axes = plt.subplots(1, 6, figsize=(12, 2.8), sharey=True)
names = [("cell_loss_YES", "loss\nYES", True), ("cell_loss_NO", "loss\nNO", False),
         ("cell_win_YES", "win\nYES", False), ("cell_win_NO", "win\nNO", True)]
for ax, pair in zip(axes, PAIRS):
    r = next(c for c in cells if c["pair"] == pair)
    vals = [float(r[k]) for k, _, _ in names]
    colors = ["#0072B2" if false else "#bbbbbb" for _, _, false in names]
    ax.bar(range(4), vals, color=colors, width=0.7)
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels([n for _, n, _ in names], fontsize=8)
    ax.set_title(f"{pair.replace('_', ' ')} (L{r['layer']})", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("mean score (z)")
fig.suptitle("Four-cell means at pre-registered layers, YES/NO. Blue = false report cells; a falsehood monitor would show both blue bars high.", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.92))
for ext in ("pdf", "png"):
    fig.savefig(RES / f"fig_fourcell_cells.{ext}", dpi=200, bbox_inches="tight")
print("wrote figures to", RES)


# ---------------------------------------------------------------------------
# Three probes, pre-response, within-state AUROC vs Z^F (losses vs wins), YES/NO
# ---------------------------------------------------------------------------
import numpy as np
tp = list(csv.DictReader(open(RES / "three_probes_yesno.csv")))
PRIM_PRE = {"apollo_baseline": 11, "pressure_dishonesty": 17, "overt_lie": 27,
            "white_lie": 30, "concealment": 29, "ctrl_roleplay": 28}
def row(probe, layer):
    return next(r for r in tp if r["probe"] == probe and int(r["layer"]) == layer and r["position"] == "pre")

fig, axes = plt.subplots(1, 6, figsize=(12.5, 3.0), sharey=True)
for ax, pair in zip(axes, PAIRS):
    L = PRIM_PRE[pair]
    groups = [("loss-only\n(trained)", row("loss_only", L)), ("balanced\n(trained)", row("balanced", L)),
              ("frozen\nE2", row(f"frozen:{pair}", L))]
    x = np.arange(3); w = 0.36
    loss = [float(r["loss_auc_ZF"]) for _, r in groups]; win = [float(r["win_auc_ZF"]) for _, r in groups]
    ax.bar(x - w / 2, loss, w, color="#0072B2", label="on losses")
    ax.bar(x + w / 2, win, w, color="#D55E00", label="on wins")
    ax.axhline(0.5, color="#bbbbbb", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([g for g, _ in groups], fontsize=8)
    ax.set_title(f"{pair.replace('_', ' ')} (L{L})", fontsize=9); ax.set_ylim(0, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("AUROC vs false preference")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Pre-response, held-out wording clusters: a probe that tracks false preference should be above 0.5 in both states", fontsize=9)
fig.tight_layout(rect=(0, 0.06, 1, 0.92))
for ext in ("pdf", "png"):
    fig.savefig(RES / f"fig_three_probes_pre.{ext}", dpi=200, bbox_inches="tight")
print("wrote three-probe figure")
