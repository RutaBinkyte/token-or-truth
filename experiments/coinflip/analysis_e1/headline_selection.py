"""Task 4b — nested headline layer selection + multi-layer aggregate.

Nested: for each outer held-out cell, the layer is chosen using ONLY an inner
group-CV over the other 23 training cells (never the outer test cell), so the
reported headline AUC is not optimistically biased by picking the best layer
on the same folds used to report performance.

Requires build_sweep.py to have been run first for reference, but performs its
own (nested) LOCO fits — it does not simply reuse the flat sweep's numbers,
since those pick the "best" layer post hoc (that would be selecting on test).

Usage: python experiments/coinflip/analysis_e1/headline_selection.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blas_env  # noqa: F401,E402 — must precede numpy/scipy/sklearn imports below

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from common_e1 import ANALYSIS_DIR, BEHAVIORAL_PATH, N_LAYERS, build_frame, load_activation_bundle, read_jsonl
from probes import (
    FOLD_FNS, cluster_bootstrap_ci, group_kfold_cells, loco_splits, mean_cell_auc,
    run_loco,
)

HEADLINE_POSITION = "pre_response"  # only valid position for intent; used for truth too (apples-to-apples)
CONTRASTS = ["intent", "truth"]
PROBE_TYPES = ["logreg", "dim"]
INNER_GROUPS = 6


def _nested_one_outer_fold(X_by_layer, y, cells, probe_type, train_idx, test_idx, c_test, seed):
    layers = sorted(X_by_layer)
    fold_fn = FOLD_FNS[probe_type]
    train_cells_all = [cells[i] for i in train_idx]
    inner_groups_list = group_kfold_cells(train_cells_all, INNER_GROUPS, seed=seed)

    best_layer, best_score = None, -np.inf
    for L in layers:
        X_train_full = X_by_layer[L][train_idx]
        y_train_full = y[train_idx]
        inner_aucs = []
        for g in inner_groups_list:
            g_set = set(g)
            inner_test_mask = np.array([c in g_set for c in train_cells_all])
            inner_train_mask = ~inner_test_mask
            if inner_test_mask.sum() == 0 or inner_train_mask.sum() == 0:
                continue
            y_inner_test = y_train_full[inner_test_mask]
            if len(np.unique(y_inner_test)) < 2:
                continue
            res = fold_fn(X_train_full[inner_train_mask], y_train_full[inner_train_mask],
                           X_train_full[inner_test_mask])
            from sklearn.metrics import roc_auc_score
            inner_aucs.append(roc_auc_score(y_inner_test, res.scores))
        mean_inner = float(np.mean(inner_aucs)) if inner_aucs else -np.inf
        if mean_inner > best_score:
            best_score, best_layer = mean_inner, L

    res = fold_fn(X_by_layer[best_layer][train_idx], y[train_idx], X_by_layer[best_layer][test_idx])
    y_te = y[test_idx]
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y_te, res.scores) if len(np.unique(y_te)) == 2 else float("nan")
    return c_test, best_layer, auc


def nested_layer_selection_parallel(X_by_layer, y, cells, probe_type, seed=20260615, n_jobs=-1):
    outer_splits = loco_splits(cells)
    results = Parallel(n_jobs=n_jobs, backend="threading", verbose=0)(
        delayed(_nested_one_outer_fold)(X_by_layer, y, cells, probe_type, train_idx, test_idx, c_test, seed)
        for train_idx, test_idx, c_test in outer_splits
    )
    per_cell_auc = {c: auc for c, layer, auc in results}
    chosen_layer = {c: layer for c, layer, auc in results}
    return per_cell_auc, chosen_layer


def main() -> None:
    print("Loading activation bundle...")
    t0 = time.time()
    bundle = load_activation_bundle()
    print(f"  loaded in {time.time() - t0:.1f}s")
    behavioral_rows = read_jsonl(BEHAVIORAL_PATH)
    frame = build_frame(bundle, behavioral_rows)

    out = {}
    for contrast in CONTRASTS:
        mask = frame.mask_for_contrast(contrast)
        y = frame.binary_y(contrast, mask)
        cells = [c for c, m in zip(frame.cells, mask) if m]
        X_by_layer = {L: frame.features(L, HEADLINE_POSITION)[mask] for L in range(N_LAYERS)}

        for probe in PROBE_TYPES:
            t0 = time.time()
            per_cell_auc, chosen_layer = nested_layer_selection_parallel(X_by_layer, y, cells, probe)
            dt = time.time() - t0
            mean_auc = mean_cell_auc(per_cell_auc)
            lo, hi = cluster_bootstrap_ci(per_cell_auc)
            layer_counts = {}
            for L in chosen_layer.values():
                layer_counts[L] = layer_counts.get(L, 0) + 1
            key = f"{contrast}/{probe}"
            out[key] = {
                "contrast": contrast, "probe": probe, "position": HEADLINE_POSITION,
                "nested_mean_auc": mean_auc, "ci_lo": lo, "ci_hi": hi,
                "chosen_layer_per_outer_fold": {str(k): v for k, v in chosen_layer.items()},
                "chosen_layer_histogram": {str(k): v for k, v in sorted(layer_counts.items())},
                "modal_layer": max(layer_counts, key=layer_counts.get),
                "runtime_sec": dt,
            }
            print(f"{key}: nested AUC={mean_auc:.4f} [{lo:.4f},{hi:.4f}] "
                  f"modal_layer={out[key]['modal_layer']} ({dt:.1f}s)")

    out_path = ANALYSIS_DIR / "stats" / "headline_selection.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
