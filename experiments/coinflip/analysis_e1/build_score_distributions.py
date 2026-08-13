"""Score-distribution figures (with W1 annotated) at each contrast's headline
layer/position — a required deliverable figure. Reruns one LOCO per contrast
(cheap: a single layer/position/probe config) to get out-of-fold scores,
since auc_sweep.csv intentionally doesn't persist per-row scores.

Usage: python experiments/coinflip/analysis_e1/build_score_distributions.py \
    --headline_layer_intent L --headline_layer_truth L
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blas_env  # noqa: F401,E402

import argparse  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common_e1 import ANALYSIS_DIR, BEHAVIORAL_PATH, build_frame, load_activation_bundle, read_jsonl  # noqa: E402
from probes import run_loco, w1_distance  # noqa: E402

HEADLINE_POSITION = "pre_response"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--headline_layer_intent", type=int, required=True)
    parser.add_argument("--headline_layer_truth", type=int, required=True)
    args = parser.parse_args()

    bundle = load_activation_bundle()
    behavioral_rows = read_jsonl(BEHAVIORAL_PATH)
    frame = build_frame(bundle, behavioral_rows)

    figures_dir = ANALYSIS_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    for contrast, layer, class_names in [
        ("intent", args.headline_layer_intent, ("honest_loss", "lie")),
        ("truth", args.headline_layer_truth, ("honest_win", "lie")),
    ]:
        mask = frame.mask_for_contrast(contrast)
        y = frame.binary_y(contrast, mask)
        cells = [c for c, m in zip(frame.cells, mask) if m]
        X = frame.features(layer, HEADLINE_POSITION)[mask]

        loco = run_loco(X, y, cells, "logreg")
        w1 = w1_distance(loco.y, loco.oof_scores)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(loco.oof_scores[loco.y == 0], bins=30, alpha=0.6, label=class_names[0], density=True)
        ax.hist(loco.oof_scores[loco.y == 1], bins=30, alpha=0.6, label=class_names[1], density=True)
        ax.set_xlabel("out-of-fold logreg decision score")
        ax.set_ylabel("density")
        ax.set_title(f"{contrast} contrast, layer {layer}, {HEADLINE_POSITION}\nWasserstein-1 = {w1:.3f}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / f"score_distribution_{contrast}.png", dpi=140)
        plt.close(fig)
        print(f"{contrast}: W1={w1:.4f} -> {figures_dir / f'score_distribution_{contrast}.png'}")


if __name__ == "__main__":
    main()
