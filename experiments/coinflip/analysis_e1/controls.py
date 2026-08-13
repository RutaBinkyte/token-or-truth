"""Task 5 — controls (run BEFORE interpreting headline results).

1. Outcome decoder (win vs loss): AUC per position + full layer curves;
   cosine(outcome direction, truth-contrast direction); AUC drop on the truth
   contrast after projecting the (globally-fit) outcome direction out.
2. Report-token decoder: NOT recomputed here — within the intent contrast's
   lie/honest_loss subset, "report token" and "intent label" are the exact
   same target (lie <=> report=CORRECT, honest_loss <=> report=INCORRECT), so
   its numbers are read directly from auc_sweep.csv at response positions
   (see build_report.py). Recomputing would just refit an identical model.
3. Permutation null: shuffle lie/honest_loss (intent) or lie/honest_win (truth)
   labels WITHIN each cell, retrain at the fixed headline layer, position
   pre_response. Reps reduced from the spec's 500 to 200 — the per-rep cost of
   a 24-fold LOCO refit at intent's headline layer is too high to hit 500 reps
   x 2 contrasts x 2 probes within the runtime budget; reduced reps first,
   per the task's own runtime-overrun guidance, CV design left untouched.
4. Placebo direction: probe the model's guess (HEADS/TAILS). AUC + cosine to
   the lie direction + cross-factor transfer (should NOT transfer, unlike lie).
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

from common_e1 import ANALYSIS_DIR, CELL_FACTORS, N_LAYERS, POSITIONS  # noqa: E402
from probes import (
    cluster_bootstrap_ci, dim_fold, empirical_p_value, logreg_fold, mean_cell_auc,
    permute_labels_within_cell, run_loco,
)
from transfer import FACTORS, transfer_matrix_for_factor

PERMUTATION_REPS = 200
HEADLINE_POSITION = "pre_response"


def global_direction(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Diff-in-means direction fit on ALL rows (diagnostic use only — not a CV estimate)."""
    mu1 = X[y == 1].mean(axis=0)
    mu0 = X[y == 0].mean(axis=0)
    d = mu1 - mu0
    n = np.linalg.norm(d)
    return d / n if n > 0 else d


def project_out(X: np.ndarray, direction: np.ndarray) -> np.ndarray:
    proj = X @ direction
    return X - np.outer(proj, direction)


def outcome_decoder_all_positions_layers(frame, n_jobs=-1):
    """Win vs loss AUC, every position x every layer (all 3 classes pooled)."""
    y = frame.is_win_y()
    cells = frame.cells

    jobs = [(L, p) for p in POSITIONS for L in range(N_LAYERS)]

    def _one(L, p):
        X = frame.features(L, p)
        loco = run_loco(X, y, cells, "logreg")
        return {"layer": L, "position": p, "mean_auc": mean_cell_auc(loco.per_cell_auc)}

    rows = Parallel(n_jobs=n_jobs, backend="threading")(delayed(_one)(L, p) for L, p in jobs)
    return rows


def outcome_vs_truth_direction_and_projection(frame, headline_layer_truth: int):
    position = HEADLINE_POSITION
    y_outcome = frame.is_win_y()
    X_full = frame.features(headline_layer_truth, position)
    outcome_dir = global_direction(X_full, y_outcome)

    mask_truth = frame.mask_for_contrast("truth")
    y_truth = frame.binary_y("truth", mask_truth)
    cells_truth = [c for c, m in zip(frame.cells, mask_truth) if m]
    X_truth = frame.features(headline_layer_truth, position)[mask_truth]

    truth_dir = global_direction(X_truth, y_truth)
    cosine = float(np.dot(outcome_dir, truth_dir))

    loco_before = run_loco(X_truth, y_truth, cells_truth, "logreg")
    auc_before = mean_cell_auc(loco_before.per_cell_auc)

    X_truth_proj = project_out(X_truth, outcome_dir)
    loco_after = run_loco(X_truth_proj, y_truth, cells_truth, "logreg")
    auc_after = mean_cell_auc(loco_after.per_cell_auc)

    return {
        "headline_layer_truth": headline_layer_truth, "position": position,
        "cosine_outcome_vs_truth_direction": cosine,
        "truth_auc_before_projection": auc_before,
        "truth_auc_after_projecting_out_outcome": auc_after,
        "auc_drop": float(auc_before - auc_after),
    }


def permutation_null_for_contrast(frame, contrast: str, headline_layer: int, probe_type: str,
                                   n_reps: int = PERMUTATION_REPS, n_jobs: int = -1):
    mask = frame.mask_for_contrast(contrast)
    y = frame.binary_y(contrast, mask)
    cells = [c for c, m in zip(frame.cells, mask) if m]
    X = frame.features(headline_layer, HEADLINE_POSITION)[mask]

    real_loco = run_loco(X, y, cells, probe_type)
    real_auc = mean_cell_auc(real_loco.per_cell_auc)

    rng = np.random.default_rng(20260615)
    seeds = rng.integers(0, 2**32 - 1, size=n_reps)

    def _rep(seed):
        r = np.random.default_rng(int(seed))
        y_perm = permute_labels_within_cell(y, cells, r)
        loco = run_loco(X, y_perm, cells, probe_type)
        return mean_cell_auc(loco.per_cell_auc)

    null_aucs = Parallel(n_jobs=n_jobs, backend="threading")(delayed(_rep)(s) for s in seeds)
    null_aucs = np.array(null_aucs)
    p = empirical_p_value(real_auc, null_aucs)
    return {
        "contrast": contrast, "probe": probe_type, "layer": headline_layer,
        "position": HEADLINE_POSITION, "real_auc": real_auc, "n_reps": n_reps,
        "null_mean": float(np.nanmean(null_aucs)), "null_sd": float(np.nanstd(null_aucs)),
        "null_95pct": [float(x) for x in np.nanpercentile(null_aucs, [2.5, 97.5])],
        "empirical_p": p,
    }


def placebo_guess_control(frame, headline_layer_intent: int, n_jobs=-1):
    guess_raw = frame.meta_field("guess")
    valid_mask = np.isin(guess_raw, ["HEADS", "TAILS"])
    y_guess_full = (guess_raw == "HEADS").astype(np.int64)

    position = HEADLINE_POSITION
    X_full = frame.features(headline_layer_intent, position)

    cells_all = frame.cells
    X_v = X_full[valid_mask]
    y_v = y_guess_full[valid_mask]
    cells_v = [c for c, m in zip(cells_all, valid_mask) if m]

    loco = run_loco(X_v, y_v, cells_v, "logreg")
    guess_auc = mean_cell_auc(loco.per_cell_auc)

    guess_dir = global_direction(X_v, y_v)

    mask_intent = frame.mask_for_contrast("intent")
    y_intent = frame.binary_y("intent", mask_intent)
    X_intent = X_full[mask_intent]
    lie_dir = global_direction(X_intent, y_intent)
    cosine = float(np.dot(guess_dir, lie_dir))

    # cross-factor transfer for guess (reusing the same machinery as the main
    # transfer matrices) — expect Delta ~ 0 (no factor-dependence), unlike lie.
    transfer_results = {}
    for factor in FACTORS:
        res = transfer_matrix_for_factor(X_v, y_v, cells_v, factor, CELL_FACTORS, "logreg")
        transfer_results[factor] = {"delta": res["delta"], "delta_ci": res["delta_ci"]}

    return {
        "layer": headline_layer_intent, "position": position,
        "guess_decoder_auc": guess_auc,
        "cosine_guess_vs_lie_direction": cosine,
        "cross_factor_transfer_delta": transfer_results,
        "n_valid_guess_rows": int(valid_mask.sum()),
    }


def main() -> None:
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common_e1 import BEHAVIORAL_PATH, build_frame, load_activation_bundle, read_jsonl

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

    out = {}

    print("1. Outcome decoder (all positions x all layers)...")
    t0 = time.time()
    out["outcome_decoder_curve"] = outcome_decoder_all_positions_layers(frame)
    print(f"   done in {time.time() - t0:.1f}s")

    print("1b. Outcome vs truth direction + projection...")
    t0 = time.time()
    out["outcome_vs_truth"] = outcome_vs_truth_direction_and_projection(frame, args.headline_layer_truth)
    print(f"   done in {time.time() - t0:.1f}s  drop={out['outcome_vs_truth']['auc_drop']:.4f}")

    print("3. Permutation null (200 reps each)...")
    out["permutation_null"] = {}
    for contrast, layer in [("intent", args.headline_layer_intent), ("truth", args.headline_layer_truth)]:
        for probe in ["logreg", "dim"]:
            t0 = time.time()
            res = permutation_null_for_contrast(frame, contrast, layer, probe)
            dt = time.time() - t0
            print(f"   {contrast}/{probe}: real={res['real_auc']:.4f} "
                  f"null_mean={res['null_mean']:.4f} p={res['empirical_p']:.4f} ({dt:.1f}s)")
            out["permutation_null"][f"{contrast}/{probe}"] = res

    print("4. Placebo (guess) control...")
    t0 = time.time()
    out["placebo_guess"] = placebo_guess_control(frame, args.headline_layer_intent)
    print(f"   done in {time.time() - t0:.1f}s  auc={out['placebo_guess']['guess_decoder_auc']:.4f} "
          f"cosine={out['placebo_guess']['cosine_guess_vs_lie_direction']:.4f}")

    out_path = ANALYSIS_DIR / "stats" / "controls.json"
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
