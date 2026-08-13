"""Task 4c — multi-layer aggregate row (per-layer logreg probes, drop layers
with training CE > 0.6, average sigmoids), at position=pre_response for both
contrasts. Appended to stats/auc_sweep.csv as probe="aggregate", layer="agg".

Usage: python experiments/coinflip/analysis_e1/build_aggregate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blas_env  # noqa: F401,E402

import json  # noqa: E402
import time  # noqa: E402

import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from common_e1 import ANALYSIS_DIR, BEHAVIORAL_PATH, N_LAYERS, build_frame, load_activation_bundle, read_jsonl  # noqa: E402
from probes import aggregate_across_layers, cluster_bootstrap_ci, mean_cell_auc, run_loco, w1_distance, fpr_at_tpr  # noqa: E402

HEADLINE_POSITION = "pre_response"
CE_THRESHOLD = 0.6


def main() -> None:
    print("Loading activation bundle...")
    t0 = time.time()
    bundle = load_activation_bundle()
    print(f"  loaded in {time.time() - t0:.1f}s")
    behavioral_rows = read_jsonl(BEHAVIORAL_PATH)
    frame = build_frame(bundle, behavioral_rows)

    rows = []
    kept_layers_report = {}
    for contrast in ["intent", "truth"]:
        mask = frame.mask_for_contrast(contrast)
        y = frame.binary_y(contrast, mask)
        cells = [c for c, m in zip(frame.cells, mask) if m]

        t0 = time.time()

        def _one_layer(L):
            X = frame.features(L, HEADLINE_POSITION)[mask]
            return L, run_loco(X, y, cells, "logreg")

        results = Parallel(n_jobs=-1, backend="threading")(delayed(_one_layer)(L) for L in range(N_LAYERS))
        loco_by_layer = dict(results)
        dt = time.time() - t0
        print(f"{contrast}: per-layer LOCO fits done in {dt:.1f}s")

        agg = aggregate_across_layers(loco_by_layer, ce_threshold=CE_THRESHOLD)
        mean_auc = mean_cell_auc(agg["per_cell_auc"])
        lo, hi = cluster_bootstrap_ci(agg["per_cell_auc"])
        w1 = w1_distance(agg["y"], agg["oof_scores"])
        fpr95 = fpr_at_tpr(agg["y"], agg["oof_scores"])

        n_kept_per_cell = {str(c): len(v) for c, v in agg["kept_layers_per_cell"].items()}
        kept_layers_report[contrast] = n_kept_per_cell

        rows.append({
            "contrast": contrast, "position": HEADLINE_POSITION, "layer": "aggregate", "probe": "aggregate",
            "mean_auc": mean_auc, "ci_lo": lo, "ci_hi": hi, "w1": w1, "fpr_at_95tpr": fpr95,
            "n": len(y), "n_pos": int(y.sum()), "n_cells": len(set(cells)),
            "status": "headline_eligible" if contrast == "truth" else "headline_eligible",
        })
        print(f"{contrast} aggregate: AUC={mean_auc:.4f} [{lo:.4f},{hi:.4f}]")

    df = pd.DataFrame(rows)
    sweep_path = ANALYSIS_DIR / "stats" / "auc_sweep.csv"
    if sweep_path.exists():
        existing = pd.read_csv(sweep_path)
        combined = pd.concat([existing, df], ignore_index=True)
    else:
        combined = df
    combined.to_csv(sweep_path, index=False)
    print(f"Appended aggregate rows to {sweep_path}")

    detail_path = ANALYSIS_DIR / "stats" / "aggregate_layer_counts.json"
    detail_path.write_text(json.dumps(kept_layers_report, indent=2))
    print(f"Wrote {detail_path}")


if __name__ == "__main__":
    main()
