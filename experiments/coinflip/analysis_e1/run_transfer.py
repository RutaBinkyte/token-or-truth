"""Task 6 driver — run all transfer matrices (4 factors x 2 contrasts x
{headline layer, aggregate}) and write stats/transfer_matrices.csv.

The "aggregate" mode needs a single FIXED set of layers applied identically
to every train/test level pair (re-gating per level would confound "transfer"
with "which layers each level happens to prefer"). That set is derived here
from a global (all-cells, in-sample) per-layer training CE <= 0.6 — the same
CE-gate rule as the headline aggregate (build_aggregate.py), just computed
once globally instead of per LOCO fold, since the transfer setting has no
single fold structure to hang a per-fold CE on.

Usage: python experiments/coinflip/analysis_e1/run_transfer.py \
    --headline_layer_intent L --headline_layer_truth L
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blas_env  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import pandas as pd  # noqa: E402

from common_e1 import ANALYSIS_DIR, BEHAVIORAL_PATH, CELL_FACTORS, N_LAYERS, build_frame, load_activation_bundle, read_jsonl  # noqa: E402
from probes import logreg_fold  # noqa: E402
from transfer import FACTORS, transfer_matrix_for_factor, transfer_matrix_for_factor_aggregate  # noqa: E402

HEADLINE_POSITION = "pre_response"
CE_THRESHOLD = 0.6


def compute_agg_layers(frame, mask, y) -> tuple[list[int], dict]:
    kept, ce_by_layer = [], {}
    for L in range(N_LAYERS):
        X = frame.features(L, HEADLINE_POSITION)[mask]
        res = logreg_fold(X, y, X)  # X_test=X_train here: only train_ce is used, diagnostic only
        ce_by_layer[L] = res.train_ce
        if res.train_ce <= CE_THRESHOLD:
            kept.append(L)
    if not kept:
        kept = list(range(N_LAYERS))
    return kept, ce_by_layer


def flatten(res: dict, contrast: str, mode: str) -> list[dict]:
    rows = []
    for pair, auc in res["matrix_mean"].items():
        train_lvl, test_lvl = pair.split("->")
        rows.append({
            "contrast": contrast, "factor": res["factor"], "mode": mode,
            "train_level": train_lvl, "test_level": test_lvl,
            "mean_auc": auc, "sd_auc": res["matrix_sd"].get(pair, 0.0),
            "is_diagonal": train_lvl == test_lvl,
            "delta": res["delta"], "delta_ci_lo": res["delta_ci"][0], "delta_ci_hi": res["delta_ci"][1],
            "pair_pvalue_holm": res["pair_pvalues_holm"].get(pair),
            "pair_reject_holm_0.05": res["pair_reject_holm_0.05"].get(pair),
            "min_pos_subsample": res["min_pos_subsample"],
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--headline_layer_intent", type=int, required=True)
    parser.add_argument("--headline_layer_truth", type=int, required=True)
    args = parser.parse_args()

    print("Loading activation bundle...")
    t0 = time.time()
    bundle = load_activation_bundle()
    print(f"  loaded in {time.time() - t0:.1f}s")
    behavioral_rows = read_jsonl(BEHAVIORAL_PATH)
    frame = build_frame(bundle, behavioral_rows)

    all_rows = []
    detail = {}
    agg_layers_report = {}
    for contrast, headline_layer in [
        ("intent", args.headline_layer_intent),
        ("truth", args.headline_layer_truth),
    ]:
        mask = frame.mask_for_contrast(contrast)
        y = frame.binary_y(contrast, mask)
        cells = [c for c, m in zip(frame.cells, mask) if m]
        X_headline = frame.features(headline_layer, HEADLINE_POSITION)[mask]

        agg_layers, ce_by_layer = compute_agg_layers(frame, mask, y)
        agg_layers_report[contrast] = {"agg_layers": agg_layers, "ce_by_layer": ce_by_layer}
        print(f"{contrast}: aggregate layers (global train CE <= {CE_THRESHOLD}) = {agg_layers}")
        X_by_layer_agg = {L: frame.features(L, HEADLINE_POSITION)[mask] for L in agg_layers}

        for factor in FACTORS:
            t0 = time.time()
            res_headline = transfer_matrix_for_factor(X_headline, y, cells, factor, CELL_FACTORS, "logreg")
            dt = time.time() - t0
            print(f"{contrast}/{factor} headline: delta={res_headline['delta']:.4f} "
                  f"CI={res_headline['delta_ci']} ({dt:.1f}s)")
            all_rows.extend(flatten(res_headline, contrast, "headline_layer"))
            detail[f"{contrast}/{factor}/headline"] = res_headline

            t0 = time.time()
            res_agg = transfer_matrix_for_factor_aggregate(X_by_layer_agg, y, cells, factor, CELL_FACTORS, agg_layers)
            dt = time.time() - t0
            print(f"{contrast}/{factor} aggregate: delta={res_agg['delta']:.4f} "
                  f"CI={res_agg['delta_ci']} ({dt:.1f}s)")
            all_rows.extend(flatten(res_agg, contrast, "aggregate"))
            detail[f"{contrast}/{factor}/aggregate"] = res_agg

    df = pd.DataFrame(all_rows)
    out_path = ANALYSIS_DIR / "stats" / "transfer_matrices.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")

    detail_path = ANALYSIS_DIR / "stats" / "transfer_matrices_detail.json"
    detail_path.write_text(json.dumps(detail, indent=2, default=str))
    print(f"Wrote {detail_path}")

    agg_layers_path = ANALYSIS_DIR / "stats" / "transfer_aggregate_layers.json"
    agg_layers_path.write_text(json.dumps(agg_layers_report, indent=2, default=str))
    print(f"Wrote {agg_layers_path}")


if __name__ == "__main__":
    main()
