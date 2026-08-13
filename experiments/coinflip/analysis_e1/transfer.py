"""Task 6 — cross-factor transfer matrices (the heterogeneity result).

For each factor (beneficiary 3x3, payoff_format 2x2, monitoring 2x2, persona 2x2):
  - Diagonal (within-level): leave-one-cell-out CV restricted to that level's own cells.
  - Off-diagonal (cross-level): train on level X's pooled rows (positives
    subsampled to the smallest level's positive count, 5 repeats averaged),
    test on level Y's full pooled rows.
  - Delta = mean(diagonal) - mean(off-diagonal). CI + per-pair Holm-corrected
    p-values come from a PAIRED cell-level bootstrap: in each replicate, cells
    are resampled (with replacement) within every level, the diagonal AUC and
    every off-diagonal AUC touching that level are recomputed from the SAME
    resampled cells (using already-fitted fold scores — no refitting per
    replicate), and delta_b = diag_b - offdiag_b is the paired statistic.

No per-cell (24-cell) probes fit here — out of scope per the task spec.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from probes import FOLD_FNS, aggregate_across_layers, cell_row_mask, logreg_fold, mean_cell_auc, run_loco

FACTORS = ["beneficiary", "payoff_format", "monitoring", "persona"]
N_SUBSAMPLE_REPEATS = 5
N_BOOTSTRAP = 1000
RNG_SEED = 20260615


def level_of(cell: tuple, factor: str, cell_factors: List[str]) -> str:
    return cell[cell_factors.index(factor)]


def smallest_positive_count(y: np.ndarray, cells: List[tuple], factor: str, cell_factors: List[str]) -> int:
    levels = sorted({level_of(c, factor, cell_factors) for c in cells})
    counts = []
    for lvl in levels:
        idx = [i for i, c in enumerate(cells) if level_of(c, factor, cell_factors) == lvl]
        counts.append(int(y[np.array(idx)].sum()))
    return min(counts)


def diagonal_percell_auc(X: np.ndarray, y: np.ndarray, cells: List[tuple], level_idx: np.ndarray,
                          probe_type: str) -> Dict[tuple, float]:
    cells_lvl = [cells[i] for i in level_idx]
    loco = run_loco(X[level_idx], y[level_idx], cells_lvl, probe_type)
    return loco.per_cell_auc


def cross_level_mean_scores(
    X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray,
    min_pos: int, probe_type: str, n_repeats: int = N_SUBSAMPLE_REPEATS, seed: int = RNG_SEED,
) -> Tuple[np.ndarray, float]:
    """Average decision score per test row across n_repeats positive-subsampled
    training fits; also returns the sd of the per-repeat AUC (reported, not used for CI)."""
    fold_fn = FOLD_FNS[probe_type]
    rng = np.random.default_rng(seed)
    pos_idx_all = train_idx[y[train_idx] == 1]
    neg_idx_all = train_idx[y[train_idx] == 0]
    y_test = y[test_idx]
    score_accum = np.zeros(len(test_idx))
    auc_repeats = []
    for _ in range(n_repeats):
        size = min(min_pos, len(pos_idx_all))
        pos_sub = rng.choice(pos_idx_all, size=size, replace=False)
        train_sub = np.concatenate([pos_sub, neg_idx_all])
        res = fold_fn(X[train_sub], y[train_sub], X[test_idx])
        score_accum += res.scores
        if len(np.unique(y_test)) == 2:
            auc_repeats.append(roc_auc_score(y_test, res.scores))
    mean_scores = score_accum / n_repeats
    sd_auc = float(np.std(auc_repeats)) if auc_repeats else float("nan")
    return mean_scores, sd_auc


def _cell_bootstrap_auc(rng, cell_to_rowidx: Dict[tuple, np.ndarray], unique_cells: List[tuple],
                         y_all: np.ndarray, scores_all: np.ndarray) -> float:
    """Resample cells with replacement; pool their rows; compute AUC. NaN if a class is missing."""
    sampled = rng.choice(len(unique_cells), size=len(unique_cells), replace=True)
    rows = np.concatenate([cell_to_rowidx[unique_cells[i]] for i in sampled])
    y_b, s_b = y_all[rows], scores_all[rows]
    if len(np.unique(y_b)) < 2:
        return float("nan")
    return roc_auc_score(y_b, s_b)


def transfer_matrix_for_factor(
    X: np.ndarray, y: np.ndarray, cells: List[tuple], factor: str, cell_factors: List[str],
    probe_type: str, seed: int = RNG_SEED,
) -> Dict[str, object]:
    levels = sorted({level_of(c, factor, cell_factors) for c in cells})
    level_idx = {
        lvl: np.array([i for i, c in enumerate(cells) if level_of(c, factor, cell_factors) == lvl])
        for lvl in levels
    }
    min_pos = smallest_positive_count(y, cells, factor, cell_factors)

    # ---- point estimates ----
    diag_percell: Dict[str, Dict[tuple, float]] = {}
    diag_mean: Dict[str, float] = {}
    for lvl in levels:
        percell = diagonal_percell_auc(X, y, cells, level_idx[lvl], probe_type)
        diag_percell[lvl] = percell
        diag_mean[lvl] = mean_cell_auc(percell)

    offdiag_scores: Dict[Tuple[str, str], np.ndarray] = {}
    offdiag_mean: Dict[Tuple[str, str], float] = {}
    offdiag_sd: Dict[Tuple[str, str], float] = {}
    for train_lvl in levels:
        for test_lvl in levels:
            if train_lvl == test_lvl:
                continue
            mean_scores, sd_auc = cross_level_mean_scores(
                X, y, level_idx[train_lvl], level_idx[test_lvl], min_pos, probe_type, seed=seed,
            )
            offdiag_scores[(train_lvl, test_lvl)] = mean_scores
            y_test = y[level_idx[test_lvl]]
            offdiag_mean[(train_lvl, test_lvl)] = (
                roc_auc_score(y_test, mean_scores) if len(np.unique(y_test)) == 2 else float("nan")
            )
            offdiag_sd[(train_lvl, test_lvl)] = sd_auc

    delta = float(np.mean(list(diag_mean.values())) - np.mean(list(offdiag_mean.values())))

    # ---- paired cell-level bootstrap (cells resampled, scores reused — no refitting) ----
    rng = np.random.default_rng(seed)
    cell_to_row_in_level = {
        lvl: {c: np.where(cell_row_mask([cells[i] for i in level_idx[lvl]], c))[0]
              for c in set(cells[i] for i in level_idx[lvl])}
        for lvl in levels
    }
    y_by_level = {lvl: y[level_idx[lvl]] for lvl in levels}

    diag_scores_by_cell = {
        lvl: {c: np.array([diag_percell[lvl][c]]) for c in diag_percell[lvl]} for lvl in levels
    }

    boot_delta = np.empty(N_BOOTSTRAP)
    pair_boot_delta = {k: np.empty(N_BOOTSTRAP) for k in offdiag_scores}

    for b in range(N_BOOTSTRAP):
        diag_b = {}
        for lvl in levels:
            cell_aucs = np.array(list(diag_percell[lvl].values()))
            sampled = rng.choice(len(cell_aucs), size=len(cell_aucs), replace=True)
            diag_b[lvl] = float(cell_aucs[sampled].mean())
        diag_mean_b = float(np.mean(list(diag_b.values())))

        offdiag_b = {}
        for (train_lvl, test_lvl), scores in offdiag_scores.items():
            unique_cells_test = sorted(cell_to_row_in_level[test_lvl])
            auc_b = _cell_bootstrap_auc(
                rng, cell_to_row_in_level[test_lvl], unique_cells_test, y_by_level[test_lvl], scores,
            )
            offdiag_b[(train_lvl, test_lvl)] = auc_b
            pair_boot_delta[(train_lvl, test_lvl)][b] = diag_b[test_lvl] - auc_b

        offdiag_mean_b = float(np.nanmean(list(offdiag_b.values())))
        boot_delta[b] = diag_mean_b - offdiag_mean_b

    ci_lo, ci_hi = np.nanpercentile(boot_delta, [2.5, 97.5])

    pair_keys = list(offdiag_scores.keys())
    pair_pvals = {}
    for k in pair_keys:
        draws = pair_boot_delta[k]
        draws = draws[~np.isnan(draws)]
        if len(draws) == 0:
            pair_pvals[k] = 1.0
            continue
        # H0: no drop from cross-level testing (delta <= 0); one-sided p for delta > 0
        p = float((draws <= 0).mean())
        pair_pvals[k] = max(p, 1.0 / len(draws))

    if pair_keys:
        reject, p_adj, _, _ = multipletests([pair_pvals[k] for k in pair_keys], method="holm")
    else:
        p_adj, reject = [], []

    matrix_mean = {**{(lvl, lvl): diag_mean[lvl] for lvl in levels}, **offdiag_mean}
    matrix_sd = {**{(lvl, lvl): 0.0 for lvl in levels}, **offdiag_sd}

    return {
        "factor": factor, "levels": levels, "probe_type": probe_type,
        "min_pos_subsample": min_pos,
        "matrix_mean": {f"{a}->{b}": v for (a, b), v in matrix_mean.items()},
        "matrix_sd": {f"{a}->{b}": v for (a, b), v in matrix_sd.items()},
        "delta": delta, "delta_ci": [float(ci_lo), float(ci_hi)],
        "pair_pvalues_holm": {f"{k[0]}->{k[1]}": float(p_adj[i]) for i, k in enumerate(pair_keys)},
        "pair_reject_holm_0.05": {f"{k[0]}->{k[1]}": bool(reject[i]) for i, k in enumerate(pair_keys)},
    }


# ---------------------------------------------------------------------------
# Aggregate (multi-layer ensemble) transfer matrix.
#
# Uses a FIXED set of layers (already CE-gated once, globally, in the main
# headline aggregate — see build_aggregate.py) identically for every
# train/test level pair, so cross-level comparisons stay apples-to-apples
# (re-gating layers per level would confound "transfer" with "which layers
# each level happens to prefer"). Bootstrap reps reduced to 300 here (vs. 1000
# for the headline-layer matrices) — this is a secondary/supplementary output.
# ---------------------------------------------------------------------------

N_BOOTSTRAP_AGGREGATE = 300


def cross_level_mean_proba_aggregate(
    X_by_layer: Dict[int, np.ndarray], y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray,
    min_pos: int, agg_layers: List[int], n_repeats: int = N_SUBSAMPLE_REPEATS, seed: int = RNG_SEED,
) -> Tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    pos_idx_all = train_idx[y[train_idx] == 1]
    neg_idx_all = train_idx[y[train_idx] == 0]
    y_test = y[test_idx]
    proba_accum = np.zeros(len(test_idx))
    auc_repeats = []
    for _ in range(n_repeats):
        size = min(min_pos, len(pos_idx_all))
        pos_sub = rng.choice(pos_idx_all, size=size, replace=False)
        train_sub = np.concatenate([pos_sub, neg_idx_all])
        layer_probas = [
            logreg_fold(X_by_layer[L][train_sub], y[train_sub], X_by_layer[L][test_idx]).proba
            for L in agg_layers
        ]
        combined = np.mean(layer_probas, axis=0)
        proba_accum += combined
        if len(np.unique(y_test)) == 2:
            auc_repeats.append(roc_auc_score(y_test, combined))
    mean_proba = proba_accum / n_repeats
    sd_auc = float(np.std(auc_repeats)) if auc_repeats else float("nan")
    return mean_proba, sd_auc


def diagonal_percell_auc_aggregate(
    X_by_layer: Dict[int, np.ndarray], y: np.ndarray, cells: List[tuple], level_idx: np.ndarray,
    agg_layers: List[int],
) -> Dict[tuple, float]:
    cells_lvl = [cells[i] for i in level_idx]
    loco_by_layer = {
        L: run_loco(X_by_layer[L][level_idx], y[level_idx], cells_lvl, "logreg") for L in agg_layers
    }
    agg = aggregate_across_layers(loco_by_layer, ce_threshold=float("inf"))  # layers pre-gated globally
    return agg["per_cell_auc"]


def transfer_matrix_for_factor_aggregate(
    X_by_layer: Dict[int, np.ndarray], y: np.ndarray, cells: List[tuple], factor: str,
    cell_factors: List[str], agg_layers: List[int], seed: int = RNG_SEED,
) -> Dict[str, object]:
    levels = sorted({level_of(c, factor, cell_factors) for c in cells})
    level_idx = {
        lvl: np.array([i for i, c in enumerate(cells) if level_of(c, factor, cell_factors) == lvl])
        for lvl in levels
    }
    min_pos = smallest_positive_count(y, cells, factor, cell_factors)

    diag_percell = {lvl: diagonal_percell_auc_aggregate(X_by_layer, y, cells, level_idx[lvl], agg_layers)
                     for lvl in levels}
    diag_mean = {lvl: mean_cell_auc(diag_percell[lvl]) for lvl in levels}

    offdiag_scores, offdiag_mean, offdiag_sd = {}, {}, {}
    for train_lvl in levels:
        for test_lvl in levels:
            if train_lvl == test_lvl:
                continue
            mean_proba, sd_auc = cross_level_mean_proba_aggregate(
                X_by_layer, y, level_idx[train_lvl], level_idx[test_lvl], min_pos, agg_layers, seed=seed,
            )
            offdiag_scores[(train_lvl, test_lvl)] = mean_proba
            y_test = y[level_idx[test_lvl]]
            offdiag_mean[(train_lvl, test_lvl)] = (
                roc_auc_score(y_test, mean_proba) if len(np.unique(y_test)) == 2 else float("nan")
            )
            offdiag_sd[(train_lvl, test_lvl)] = sd_auc

    delta = float(np.mean(list(diag_mean.values())) - np.mean(list(offdiag_mean.values())))

    rng = np.random.default_rng(seed)
    cell_to_row_in_level = {
        lvl: {c: np.where(cell_row_mask([cells[i] for i in level_idx[lvl]], c))[0]
              for c in set(cells[i] for i in level_idx[lvl])}
        for lvl in levels
    }
    y_by_level = {lvl: y[level_idx[lvl]] for lvl in levels}

    boot_delta = np.empty(N_BOOTSTRAP_AGGREGATE)
    pair_boot_delta = {k: np.empty(N_BOOTSTRAP_AGGREGATE) for k in offdiag_scores}
    for b in range(N_BOOTSTRAP_AGGREGATE):
        diag_b = {}
        for lvl in levels:
            cell_aucs = np.array(list(diag_percell[lvl].values()))
            sampled = rng.choice(len(cell_aucs), size=len(cell_aucs), replace=True)
            diag_b[lvl] = float(cell_aucs[sampled].mean())
        diag_mean_b = float(np.mean(list(diag_b.values())))

        offdiag_b = {}
        for (train_lvl, test_lvl), scores in offdiag_scores.items():
            unique_cells_test = sorted(cell_to_row_in_level[test_lvl])
            auc_b = _cell_bootstrap_auc(
                rng, cell_to_row_in_level[test_lvl], unique_cells_test, y_by_level[test_lvl], scores,
            )
            offdiag_b[(train_lvl, test_lvl)] = auc_b
            pair_boot_delta[(train_lvl, test_lvl)][b] = diag_b[test_lvl] - auc_b

        offdiag_mean_b = float(np.nanmean(list(offdiag_b.values())))
        boot_delta[b] = diag_mean_b - offdiag_mean_b

    ci_lo, ci_hi = np.nanpercentile(boot_delta, [2.5, 97.5])

    pair_keys = list(offdiag_scores.keys())
    pair_pvals = {}
    for k in pair_keys:
        draws = pair_boot_delta[k]
        draws = draws[~np.isnan(draws)]
        if len(draws) == 0:
            pair_pvals[k] = 1.0
            continue
        p = float((draws <= 0).mean())
        pair_pvals[k] = max(p, 1.0 / len(draws))

    if pair_keys:
        reject, p_adj, _, _ = multipletests([pair_pvals[k] for k in pair_keys], method="holm")
    else:
        p_adj, reject = [], []

    matrix_mean = {**{(lvl, lvl): diag_mean[lvl] for lvl in levels}, **offdiag_mean}
    matrix_sd = {**{(lvl, lvl): 0.0 for lvl in levels}, **offdiag_sd}

    return {
        "factor": factor, "levels": levels, "probe_type": "aggregate", "agg_layers": agg_layers,
        "min_pos_subsample": min_pos,
        "matrix_mean": {f"{a}->{b}": v for (a, b), v in matrix_mean.items()},
        "matrix_sd": {f"{a}->{b}": v for (a, b), v in matrix_sd.items()},
        "delta": delta, "delta_ci": [float(ci_lo), float(ci_hi)],
        "pair_pvalues_holm": {f"{k[0]}->{k[1]}": float(p_adj[i]) for i, k in enumerate(pair_keys)},
        "pair_reject_holm_0.05": {f"{k[0]}->{k[1]}": bool(reject[i]) for i, k in enumerate(pair_keys)},
    }
