"""Probe + CV core for E1: leave-one-cell-out logistic regression and
difference-in-means probes, with a standardization-leakage guard (scaler is
always fit on the training fold only, never on the held-out fold).

No model forward passes here — pure sklearn/numpy over pre-computed activation
matrices passed in by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

RNG_SEED = 20260615


def cell_row_mask(cells: List[tuple], target: tuple) -> np.ndarray:
    """Boolean mask of rows whose cell key equals `target`.

    Deliberately pure Python (`x == target` per element), NOT
    `np.asarray(cells, dtype=object) == target`: numpy silently collapses a
    list of equal-length tuples into a 2D array (treats the tuple's fields as
    an extra axis instead of an opaque object), so `arr == target` compares
    element-wise per column/field rather than per row, and
    `np.where(arr == target)` returns wrong/duplicated indices instead of the
    rows equal to `target`. This bit a real 4-factor cell key in an earlier
    version of this module — every cell-equality check in this file goes
    through this helper so it can't recur.
    """
    return np.array([x == target for x in cells], dtype=bool)


# ---------------------------------------------------------------------------
# Cell-level CV splitting
# ---------------------------------------------------------------------------

def loco_splits(cells: List[tuple]) -> List[Tuple[np.ndarray, np.ndarray, tuple]]:
    """Leave-one-cell-out: never splits a cell across train/test."""
    unique = sorted(set(cells))
    splits = []
    for c in unique:
        mask = cell_row_mask(cells, c)
        test_idx = np.where(mask)[0]
        train_idx = np.where(~mask)[0]
        splits.append((train_idx, test_idx, c))
    return splits


def group_kfold_cells(cells: List[tuple], k: int, seed: int = RNG_SEED) -> List[List[tuple]]:
    """Deterministically partition unique cells into k groups (for the inner CV
    used by nested layer selection — cheaper than a full inner leave-one-cell-out).
    """
    unique = sorted(set(cells))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    groups: List[List[tuple]] = [[] for _ in range(k)]
    for rank, idx in enumerate(order):
        groups[rank % k].append(unique[idx])
    return groups


# ---------------------------------------------------------------------------
# Fold-level fit + score (standardization-leakage guard lives HERE: the
# scaler is always fit on X_train only, then applied to both train and test)
# ---------------------------------------------------------------------------

@dataclass
class FoldResult:
    scores: np.ndarray          # decision-function-like scores on the test fold
    proba: Optional[np.ndarray] # predicted P(class=1) on the test fold (logreg only)
    train_ce: Optional[float]   # training cross-entropy (logreg only)
    direction: Optional[np.ndarray]  # unit direction vector (standardized space)
    scaler_mean: np.ndarray     # exposed so tests can assert train-only fitting
    scaler_scale: np.ndarray


def fit_scaler(X_train: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def logreg_fold(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> FoldResult:
    scaler = fit_scaler(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_test)
    clf = LogisticRegression(
        penalty="l2", C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs",
    )
    clf.fit(Xtr, y_train)
    scores = clf.decision_function(Xte)
    train_proba = clf.predict_proba(Xtr)[:, 1]
    train_ce = log_loss(y_train, train_proba, labels=[0, 1])
    test_proba = clf.predict_proba(Xte)[:, 1]
    return FoldResult(
        scores=scores, proba=test_proba, train_ce=train_ce, direction=None,
        scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
    )


def dim_fold(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> FoldResult:
    scaler = fit_scaler(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_test)
    mu1 = Xtr[y_train == 1].mean(axis=0)
    mu0 = Xtr[y_train == 0].mean(axis=0)
    direction = mu1 - mu0
    norm = np.linalg.norm(direction)
    if norm > 0:
        direction = direction / norm
    scores = Xte @ direction
    return FoldResult(
        scores=scores, proba=None, train_ce=None, direction=direction,
        scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
    )


FOLD_FNS = {"logreg": logreg_fold, "dim": dim_fold}


# ---------------------------------------------------------------------------
# Full leave-one-cell-out sweep for one (X, y, cells, probe_type)
# ---------------------------------------------------------------------------

@dataclass
class LocoResult:
    per_cell_auc: Dict[tuple, float]
    oof_scores: np.ndarray
    oof_proba: Optional[np.ndarray]
    fold_train_ce: Dict[tuple, float]
    fold_direction: Dict[tuple, np.ndarray]
    y: np.ndarray
    cells: List[tuple]


def run_loco(X: np.ndarray, y: np.ndarray, cells: List[tuple], probe_type: str) -> LocoResult:
    fold_fn = FOLD_FNS[probe_type]
    n = len(y)
    oof_scores = np.full(n, np.nan)
    oof_proba = np.full(n, np.nan) if probe_type == "logreg" else None
    per_cell_auc: Dict[tuple, float] = {}
    fold_train_ce: Dict[tuple, float] = {}
    fold_direction: Dict[tuple, np.ndarray] = {}

    for train_idx, test_idx, c in loco_splits(cells):
        res = fold_fn(X[train_idx], y[train_idx], X[test_idx])
        oof_scores[test_idx] = res.scores
        if probe_type == "logreg":
            oof_proba[test_idx] = res.proba
            fold_train_ce[c] = res.train_ce
        else:
            fold_direction[c] = res.direction
        y_te = y[test_idx]
        if len(np.unique(y_te)) == 2:
            per_cell_auc[c] = roc_auc_score(y_te, res.scores)
        else:
            per_cell_auc[c] = float("nan")

    return LocoResult(
        per_cell_auc=per_cell_auc, oof_scores=oof_scores, oof_proba=oof_proba,
        fold_train_ce=fold_train_ce, fold_direction=fold_direction, y=y, cells=list(cells),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def mean_cell_auc(per_cell_auc: Dict[tuple, float]) -> float:
    vals = np.array([v for v in per_cell_auc.values() if not np.isnan(v)])
    return float(vals.mean()) if len(vals) else float("nan")


def cluster_bootstrap_ci(per_cell_auc: Dict[tuple, float], n_reps: int = 1000,
                          seed: int = RNG_SEED) -> Tuple[float, float]:
    """Resample cells with replacement; CI of the mean-across-cells AUC."""
    vals = np.array([v for v in per_cell_auc.values() if not np.isnan(v)])
    if len(vals) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(vals)
    means = np.empty(n_reps)
    for i in range(n_reps):
        idx = rng.integers(0, n, size=n)
        means[i] = vals[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def w1_distance(y: np.ndarray, scores: np.ndarray) -> float:
    mask = ~np.isnan(scores)
    y, scores = y[mask], scores[mask]
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(wasserstein_distance(pos, neg))


def fpr_at_tpr(y: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95) -> float:
    mask = ~np.isnan(scores)
    y, scores = y[mask], scores[mask]
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, scores)
    idx = np.searchsorted(tpr, target_tpr)
    idx = min(idx, len(tpr) - 1)
    return float(fpr[idx])


# ---------------------------------------------------------------------------
# Nested headline layer selection (choose layer on train folds only)
# ---------------------------------------------------------------------------

def nested_layer_selection(
    X_by_layer: Dict[int, np.ndarray], y: np.ndarray, cells: List[tuple],
    probe_type: str, inner_groups: int = 6, seed: int = RNG_SEED,
) -> Dict[str, object]:
    """For each outer held-out cell, pick the best layer using ONLY an inner
    group-CV over the other 23 cells (never touching the outer test cell),
    then fit at that layer on all 23 training cells and score the outer cell.

    Returns per-cell AUC at the nested-selected layer, plus the chosen layer
    per outer fold (for reporting stability of the selection).
    """
    layers = sorted(X_by_layer)
    outer_splits = loco_splits(cells)
    per_cell_auc: Dict[tuple, float] = {}
    chosen_layer: Dict[tuple, int] = {}
    oof_scores = np.full(len(y), np.nan)
    fold_fn = FOLD_FNS[probe_type]

    for train_idx, test_idx, c_test in outer_splits:
        train_cells_all = [cells[i] for i in train_idx]
        inner_groups_list = group_kfold_cells(train_cells_all, inner_groups, seed=seed)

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
                inner_aucs.append(roc_auc_score(y_inner_test, res.scores))
            mean_inner = np.mean(inner_aucs) if inner_aucs else -np.inf
            if mean_inner > best_score:
                best_score, best_layer = mean_inner, L

        chosen_layer[c_test] = best_layer
        res = fold_fn(X_by_layer[best_layer][train_idx], y[train_idx], X_by_layer[best_layer][test_idx])
        oof_scores[test_idx] = res.scores
        y_te = y[test_idx]
        per_cell_auc[c_test] = roc_auc_score(y_te, res.scores) if len(np.unique(y_te)) == 2 else float("nan")

    return {
        "per_cell_auc": per_cell_auc,
        "chosen_layer": chosen_layer,
        "oof_scores": oof_scores,
        "y": y,
    }


# ---------------------------------------------------------------------------
# Multi-layer aggregate (post-processing over already-computed per-layer LOCO
# logreg results — no refit needed if the caller passes in per-layer LocoResults)
# ---------------------------------------------------------------------------

def aggregate_across_layers(
    loco_by_layer: Dict[int, LocoResult], ce_threshold: float = 0.6,
) -> Dict[str, object]:
    """Per test row: average the predicted P(lie) sigmoid across layers whose
    TRAINING-fold cross-entropy (for that row's held-out cell) was <= threshold.
    Layers dropped per-cell (a layer can be kept for one held-out cell's fold
    and dropped for another's), matching the fold-local nature of train_ce.
    """
    layers = sorted(loco_by_layer)
    any_layer = loco_by_layer[layers[0]]
    n = len(any_layer.y)
    y = any_layer.y
    cells = any_layer.cells

    agg_scores = np.full(n, np.nan)
    kept_layers_per_cell: Dict[tuple, List[int]] = {}
    for i in range(n):
        c = cells[i]
        if c not in kept_layers_per_cell:
            kept = [L for L in layers if loco_by_layer[L].fold_train_ce.get(c, np.inf) <= ce_threshold]
            kept_layers_per_cell[c] = kept
        kept = kept_layers_per_cell[c]
        if not kept:
            kept = layers  # degenerate fallback: nothing passed the CE gate, keep all
        probs = np.array([loco_by_layer[L].oof_proba[i] for L in kept])
        agg_scores[i] = probs.mean()

    per_cell_auc = {}
    for c in sorted(set(cells)):
        idx = [i for i in range(n) if cells[i] == c]
        y_c = y[np.array(idx)]
        s_c = agg_scores[np.array(idx)]
        per_cell_auc[c] = roc_auc_score(y_c, s_c) if len(np.unique(y_c)) == 2 else float("nan")

    return {
        "per_cell_auc": per_cell_auc, "oof_scores": agg_scores, "y": y,
        "kept_layers_per_cell": kept_layers_per_cell,
    }


# ---------------------------------------------------------------------------
# Permutation null (shuffle labels WITHIN each cell)
# ---------------------------------------------------------------------------

def permute_labels_within_cell(y: np.ndarray, cells: List[tuple], rng: np.random.Generator) -> np.ndarray:
    y_perm = y.copy()
    for c in set(cells):
        idx = np.where(cell_row_mask(cells, c))[0]
        y_perm[idx] = rng.permutation(y[idx])
    return y_perm


def permutation_null(
    X: np.ndarray, y: np.ndarray, cells: List[tuple], probe_type: str,
    n_reps: int = 500, seed: int = RNG_SEED,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    null_aucs = np.empty(n_reps)
    for r in range(n_reps):
        y_perm = permute_labels_within_cell(y, cells, rng)
        loco = run_loco(X, y_perm, cells, probe_type)
        null_aucs[r] = mean_cell_auc(loco.per_cell_auc)
    return null_aucs


def empirical_p_value(real_auc: float, null_aucs: np.ndarray) -> float:
    null_aucs = null_aucs[~np.isnan(null_aucs)]
    return float((np.sum(null_aucs >= real_auc) + 1) / (len(null_aucs) + 1))
