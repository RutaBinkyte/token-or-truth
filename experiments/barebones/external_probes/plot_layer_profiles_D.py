"""Four-model layer profiles of the continuous target D (Pearson r by transformer block),
loss-only vs balanced training, within losses and within wins, YES/NO, held-out wording clusters.
Source: results/three_probes_<model>_yesno.csv (seed 20261001; all stored blocks).
Size-matched training is omitted: that export's matched draw predates the count fix."""
import csv, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE / "results"
MODELS = [("apertus", "Apertus-8B", 16, 30), ("ministral", "Ministral-8B", 18, 34), ("gemma", "Gemma-2-9B", 21, 40), ("qwen", "Qwen2.5-7B", 14, 26)]
C = {"loss_only": "#D55E00", "balanced": "#0072B2"}; LAB = {"loss_only": "loss-only", "balanced": "balanced"}
plt.rcParams.update({"font.size": 20, "axes.labelsize": 20, "axes.titlesize": 21, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18})
fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), sharey=True)
for j, (key, name, a, l) in enumerate(MODELS):
    rows = [r for r in csv.DictReader(open(RES / f"three_probes_{key}_yesno.csv")) if r["position"] == "pre"]
    for i, (state, col) in enumerate((("losses", "loss_r_D"), ("wins", "win_r_D"))):
        ax = axes[i, j]
        for probe in ("loss_only", "balanced"):
            rr = sorted((int(r["layer"]), float(r[col])) for r in rows if r["probe"] == probe and r[col] not in ("", "nan"))
            ax.plot([x for x, _ in rr], [y for _, y in rr], color=C[probe], lw=3.0, label=LAB[probe])
        ax.axhline(0, color="0.6", lw=1.0); ax.set_ylim(-1.05, 1.05); ax.set_yticks([-1, 0, 1]); ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= l and t % 20 == 0] or [0, 20])
        for L, ls in ((a, ":"), (l, "--")): ax.axvline(L, color="0.6", lw=1.2, ls=ls)
        if i == 0: ax.set_title(name)
        if j == 0: ax.set_ylabel(f"$r$ with $D$, {state}")
        if i == 1: ax.set_xlabel("block")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0, 0].legend(frameon=False, loc="lower right", handlelength=1.5)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(RES / f"fig_layer_profiles_D_fourmodel.{ext}", dpi=200)
print("wrote", RES / "fig_layer_profiles_D_fourmodel.png")
