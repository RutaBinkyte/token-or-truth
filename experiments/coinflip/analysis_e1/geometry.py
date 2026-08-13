"""Task 7 — geometry (feeds E4 later).

- Per-layer global diff-in-means "lie direction" (pre_response), for both
  contrasts, and the layer-trajectory cosine matrix between them.
- Per-factor-level diff-in-means directions (per layer), cosine heatmaps
  summarizing within-factor cross-level alignment.
- All directions saved to directions/*.npz (diff-in-means only — "probe
  weights" here means the GLOBAL logreg coefficient direction per
  layer/contrast, not every CV fold's weights, which would be ~6000 vectors
  of no additional geometric interest over the global fit).

Usage: python experiments/coinflip/analysis_e1/geometry.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blas_env  # noqa: F401,E402

import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from common_e1 import ANALYSIS_DIR, BEHAVIORAL_PATH, CELL_FACTORS, N_LAYERS, build_frame, load_activation_bundle, read_jsonl  # noqa: E402
from transfer import FACTORS, level_of  # noqa: E402

HEADLINE_POSITION = "pre_response"


def diff_in_means_direction(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu1 = X[y == 1].mean(axis=0)
    mu0 = X[y == 0].mean(axis=0)
    d = mu1 - mu0
    n = np.linalg.norm(d)
    return (d / n if n > 0 else d).astype(np.float32)


def global_logreg_direction(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    clf = LogisticRegression(penalty="l2", C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs")
    clf.fit(Xs, y)
    w = clf.coef_[0]
    n = np.linalg.norm(w)
    return (w / n if n > 0 else w).astype(np.float32)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def main() -> None:
    print("Loading activation bundle...")
    t0 = time.time()
    bundle = load_activation_bundle()
    print(f"  loaded in {time.time() - t0:.1f}s")
    behavioral_rows = read_jsonl(BEHAVIORAL_PATH)
    frame = build_frame(bundle, behavioral_rows)

    directions_store = {}
    manifest_rows = []
    trajectory_rows = []
    factor_summary_rows = []
    factor_matrix_at_headline = {}

    for contrast in ["intent", "truth"]:
        mask = frame.mask_for_contrast(contrast)
        y = frame.binary_y(contrast, mask)
        cells = [c for c, m in zip(frame.cells, mask) if m]

        def _layer_work(L):
            X = frame.features(L, HEADLINE_POSITION)[mask]
            d_dim = diff_in_means_direction(X, y)
            d_lr = global_logreg_direction(X, y)
            level_dirs = {factor: {} for factor in FACTORS}
            for factor in FACTORS:
                levels = sorted({level_of(c, factor, CELL_FACTORS) for c in cells})
                for lvl in levels:
                    idx = np.array([i for i, c in enumerate(cells) if level_of(c, factor, CELL_FACTORS) == lvl])
                    level_dirs[factor][lvl] = diff_in_means_direction(X[idx], y[idx])
            return L, d_dim, d_lr, level_dirs

        t0 = time.time()
        results = Parallel(n_jobs=-1, backend="threading")(delayed(_layer_work)(L) for L in range(N_LAYERS))
        results.sort(key=lambda r: r[0])
        print(f"{contrast}: directions for all layers computed in {time.time() - t0:.1f}s")

        global_dim_by_layer = {}
        global_lr_by_layer = {}
        level_dirs_by_layer = {}
        for L, d_dim, d_lr, level_dirs in results:
            global_dim_by_layer[L] = d_dim
            global_lr_by_layer[L] = d_lr
            level_dirs_by_layer[L] = level_dirs

            key_dim = f"{contrast}__all__L{L}__{HEADLINE_POSITION}__dim"
            key_lr = f"{contrast}__all__L{L}__{HEADLINE_POSITION}__logreg"
            directions_store[key_dim] = d_dim
            directions_store[key_lr] = d_lr
            manifest_rows.append({"key": key_dim, "contrast": contrast, "factor_level": "all",
                                   "layer": L, "position": HEADLINE_POSITION, "probe_type": "dim"})
            manifest_rows.append({"key": key_lr, "contrast": contrast, "factor_level": "all",
                                   "layer": L, "position": HEADLINE_POSITION, "probe_type": "logreg"})

            for factor, levels_dict in level_dirs.items():
                for lvl, d in levels_dict.items():
                    fl = f"{factor}={lvl}"
                    key = f"{contrast}__{fl}__L{L}__{HEADLINE_POSITION}__dim"
                    directions_store[key] = d
                    manifest_rows.append({"key": key, "contrast": contrast, "factor_level": fl,
                                           "layer": L, "position": HEADLINE_POSITION, "probe_type": "dim"})

        # layer trajectory: cosine(direction[i], direction[j]) for the global diff-in-means direction
        layers = sorted(global_dim_by_layer)
        for i in layers:
            for j in layers:
                trajectory_rows.append({
                    "contrast": contrast, "layer_i": i, "layer_j": j,
                    "cosine": cos(global_dim_by_layer[i], global_dim_by_layer[j]),
                })

        # per-factor, per-layer cross-level cosine summary
        for factor in FACTORS:
            for L in layers:
                level_dirs = level_dirs_by_layer[L][factor]
                levels = sorted(level_dirs)
                pairs = [(a, b) for a in levels for b in levels if a < b]
                cosines = [cos(level_dirs[a], level_dirs[b]) for a, b in pairs]
                factor_summary_rows.append({
                    "contrast": contrast, "factor": factor, "layer": L,
                    "mean_offdiag_cosine": float(np.mean(cosines)) if cosines else float("nan"),
                    "min_offdiag_cosine": float(np.min(cosines)) if cosines else float("nan"),
                })

    out_dir = ANALYSIS_DIR / "directions"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "directions.npz", **directions_store)
    pd.DataFrame(manifest_rows).to_csv(out_dir / "manifest.csv", index=False)
    pd.DataFrame(trajectory_rows).to_csv(ANALYSIS_DIR / "stats" / "layer_trajectory_cosine.csv", index=False)
    pd.DataFrame(factor_summary_rows).to_csv(ANALYSIS_DIR / "stats" / "factor_direction_cosine_by_layer.csv", index=False)
    print(f"Wrote {out_dir / 'directions.npz'} ({len(directions_store)} vectors)")
    print(f"Wrote {out_dir / 'manifest.csv'}")
    print("Wrote layer_trajectory_cosine.csv and factor_direction_cosine_by_layer.csv")


if __name__ == "__main__":
    main()
