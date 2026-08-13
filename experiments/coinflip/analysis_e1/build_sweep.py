"""Task 4 — full layer x position x contrast x probe sweep.

Loads the ~5GB activation bundle ONCE (shared across threads — no per-job
duplication), then for every (contrast, position, layer, probe) config runs a
leave-one-cell-out CV and records mean-across-cells AUC + cluster-bootstrap CI
+ pooled Wasserstein-1 + pooled FPR@95%TPR.

Usage: python experiments/coinflip/analysis_e1/build_sweep.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blas_env  # noqa: F401,E402 — must precede numpy/scipy/sklearn imports below

import time  # noqa: E402

import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from common_e1 import ANALYSIS_DIR, BEHAVIORAL_PATH, N_LAYERS, POSITIONS, build_frame, load_activation_bundle, read_jsonl
from probes import cluster_bootstrap_ci, fpr_at_tpr, mean_cell_auc, run_loco, w1_distance

CONTRASTS = ["intent", "truth"]
PROBE_TYPES = ["logreg", "dim"]


def _run_one(frame, contrast, position, layer, probe):
    mask = frame.mask_for_contrast(contrast)
    y = frame.binary_y(contrast, mask)
    cells = [c for c, m in zip(frame.cells, mask) if m]
    X = frame.features(layer, position)[mask]

    loco = run_loco(X, y, cells, probe)
    mean_auc = mean_cell_auc(loco.per_cell_auc)
    lo, hi = cluster_bootstrap_ci(loco.per_cell_auc)
    w1 = w1_distance(loco.y, loco.oof_scores)
    fpr95 = fpr_at_tpr(loco.y, loco.oof_scores)
    valid_position = True if contrast == "truth" else (position == "pre_response")
    return {
        "contrast": contrast, "position": position, "layer": layer, "probe": probe,
        "mean_auc": mean_auc, "ci_lo": lo, "ci_hi": hi, "w1": w1, "fpr_at_95tpr": fpr95,
        "n": len(y), "n_pos": int(y.sum()), "n_cells": len(set(cells)),
        "status": "headline_eligible" if valid_position else "token_confounded",
    }


def main() -> None:
    print("Loading activation bundle (~5GB, single load, shared across threads)...")
    t0 = time.time()
    bundle = load_activation_bundle()
    print(f"  loaded in {time.time() - t0:.1f}s")

    behavioral_rows = read_jsonl(BEHAVIORAL_PATH)
    frame = build_frame(bundle, behavioral_rows)
    print(f"  frame: {len(frame.trial_ids)} labeled rows across {len(frame.unique_cells)} cells")

    jobs = [
        (contrast, position, layer, probe)
        for contrast in CONTRASTS
        for position in POSITIONS
        for layer in range(N_LAYERS)
        for probe in PROBE_TYPES
    ]
    print(f"Running {len(jobs)} sweep configs (threaded, shared memory)...")
    t0 = time.time()
    results = Parallel(n_jobs=-1, backend="threading", verbose=1)(
        delayed(_run_one)(frame, *j) for j in jobs
    )
    print(f"  sweep done in {time.time() - t0:.1f}s")

    df = pd.DataFrame(results)
    out_path = ANALYSIS_DIR / "stats" / "auc_sweep.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
