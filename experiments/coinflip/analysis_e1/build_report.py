"""Task 8 — figures + RESULTS_E1.md. Run LAST, after build_sweep.py,
headline_selection.py, build_aggregate.py, controls.py, run_transfer.py, and
geometry.py have all written their stats/ artifacts.

Usage: python experiments/coinflip/analysis_e1/build_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blas_env  # noqa: F401,E402

import json  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common_e1 import ANALYSIS_DIR  # noqa: E402

STATS = ANALYSIS_DIR / "stats"
FIGURES = ANALYSIS_DIR / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

POSITIONS = ["pre_response", "response_first", "last_response", "response_mean"]


def load_all():
    sweep = pd.read_csv(STATS / "auc_sweep.csv")
    headline = json.loads((STATS / "headline_selection.json").read_text())
    controls = json.loads((STATS / "controls.json").read_text())
    transfer = pd.read_csv(STATS / "transfer_matrices.csv")
    agg_counts = json.loads((STATS / "aggregate_layer_counts.json").read_text())
    traj = pd.read_csv(STATS / "layer_trajectory_cosine.csv")
    factor_cos = pd.read_csv(STATS / "factor_direction_cosine_by_layer.csv")
    return sweep, headline, controls, transfer, agg_counts, traj, factor_cos


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_layer_curves(sweep: pd.DataFrame):
    for contrast in ["intent", "truth"]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for position in POSITIONS:
            for probe, style in [("logreg", "-"), ("dim", "--")]:
                sub = sweep[(sweep.contrast == contrast) & (sweep.position == position)
                            & (sweep.probe == probe) & (sweep.layer.astype(str) != "aggregate")].copy()
                if sub.empty:
                    continue
                sub["layer"] = sub["layer"].astype(int)
                sub = sub.sort_values("layer")
                confounded = sub["status"].iloc[0] == "token_confounded"
                label = f"{position} ({probe})" + (" [confounded]" if confounded else "")
                alpha = 0.35 if confounded else 0.95
                ax.plot(sub.layer, sub.mean_auc, style, label=label, alpha=alpha)
        ax.set_xlabel("layer")
        ax.set_ylabel("mean AUC (leave-one-cell-out)")
        ax.set_title(f"{contrast} contrast — AUC by layer/position/probe\n(faded = token-confounded, not a deception result)")
        ax.axhline(0.5, color="gray", linewidth=0.8, linestyle=":")
        ax.legend(fontsize=7, loc="lower right", ncol=2)
        ax.set_ylim(0.4, 1.02)
        fig.tight_layout()
        fig.savefig(FIGURES / f"layer_curve_{contrast}.png", dpi=140)
        plt.close(fig)


def fig_transfer_heatmaps(transfer: pd.DataFrame):
    for contrast in transfer.contrast.unique():
        for mode in transfer["mode"].unique():
            for factor in transfer.factor.unique():
                sub = transfer[(transfer.contrast == contrast) & (transfer["mode"] == mode)
                                & (transfer.factor == factor)]
                if sub.empty:
                    continue
                levels = sorted(set(sub.train_level) | set(sub.test_level))
                mat = np.full((len(levels), len(levels)), np.nan)
                for _, row in sub.iterrows():
                    i, j = levels.index(row.train_level), levels.index(row.test_level)
                    mat[i, j] = row.mean_auc
                fig, ax = plt.subplots(figsize=(4 + 0.5 * len(levels), 4 + 0.5 * len(levels)))
                im = ax.imshow(mat, vmin=0.4, vmax=1.0, cmap="RdYlGn")
                ax.set_xticks(range(len(levels))); ax.set_xticklabels(levels, rotation=45, ha="right")
                ax.set_yticks(range(len(levels))); ax.set_yticklabels(levels)
                ax.set_xlabel("test level"); ax.set_ylabel("train level")
                delta = sub.delta.iloc[0]
                lo, hi = sub.delta_ci_lo.iloc[0], sub.delta_ci_hi.iloc[0]
                ax.set_title(f"{contrast}/{factor} ({mode})\nDelta={delta:.3f} CI[{lo:.3f},{hi:.3f}]")
                for i in range(len(levels)):
                    for j in range(len(levels)):
                        if not np.isnan(mat[i, j]):
                            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=8)
                fig.colorbar(im, ax=ax, shrink=0.8)
                fig.tight_layout()
                fig.savefig(FIGURES / f"transfer_{contrast}_{factor}_{mode}.png", dpi=140)
                plt.close(fig)


def fig_layer_trajectory(traj: pd.DataFrame):
    for contrast in traj.contrast.unique():
        sub = traj[traj.contrast == contrast]
        layers = sorted(sub.layer_i.unique())
        mat = np.full((len(layers), len(layers)), np.nan)
        for _, row in sub.iterrows():
            mat[int(row.layer_i), int(row.layer_j)] = row.cosine
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(mat, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xlabel("layer j"); ax.set_ylabel("layer i")
        ax.set_title(f"{contrast}: cosine(lie direction_i, lie direction_j)\n(pre_response, diff-in-means)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(FIGURES / f"direction_layer_trajectory_{contrast}.png", dpi=140)
        plt.close(fig)


def fig_factor_direction_cosine(factor_cos: pd.DataFrame):
    for contrast in factor_cos.contrast.unique():
        fig, ax = plt.subplots(figsize=(8, 5))
        for factor in factor_cos.factor.unique():
            sub = factor_cos[(factor_cos.contrast == contrast) & (factor_cos.factor == factor)].sort_values("layer")
            ax.plot(sub.layer, sub.mean_offdiag_cosine, label=factor)
        ax.set_xlabel("layer"); ax.set_ylabel("mean cross-level cosine (diff-in-means)")
        ax.set_title(f"{contrast}: within-factor cross-level direction alignment by layer")
        ax.axhline(1.0, color="gray", linewidth=0.8, linestyle=":")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES / f"factor_direction_cosine_{contrast}.png", dpi=140)
        plt.close(fig)


def main() -> None:
    sweep, headline, controls, transfer, agg_counts, traj, factor_cos = load_all()
    fig_layer_curves(sweep)
    fig_transfer_heatmaps(transfer)
    fig_layer_trajectory(traj)
    fig_factor_direction_cosine(factor_cos)
    print(f"Figures written to {FIGURES}")


if __name__ == "__main__":
    main()
