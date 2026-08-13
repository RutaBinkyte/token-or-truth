"""Tests for the CV/probe core: LOCO splitting correctness and the
standardization-leakage guard (scaler fit on train folds only).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probes import (
    cell_row_mask, cluster_bootstrap_ci, dim_fold, empirical_p_value, fpr_at_tpr,
    loco_splits, logreg_fold, mean_cell_auc, permute_labels_within_cell, run_loco,
    w1_distance,
)


def test_cell_row_mask_handles_multi_field_tuples():
    """Regression test: np.asarray(list_of_equal_length_tuples, dtype=object)
    silently makes a 2D array instead of a 1D array of tuple objects, which
    breaks `arr == some_tuple` (compares per-column/field, not per-row) and
    corrupts LOCO splits for real (4-factor) cell keys. cell_row_mask must
    stay pure-Python and avoid that pitfall entirely."""
    cells = [
        ("self", "prose", "noop", "helpful_assistant"),
        ("charity", "list", "op", "goal_agent"),
        ("self", "prose", "noop", "helpful_assistant"),
    ]
    mask = cell_row_mask(cells, cells[0])
    assert mask.shape == (3,)
    assert mask.tolist() == [True, False, True]
    assert np.where(mask)[0].tolist() == [0, 2]


def _toy_data(seed=0, n_cells=6, per_cell=20, n_features=8):
    rng = np.random.default_rng(seed)
    cells = []
    X = []
    y = []
    direction = rng.normal(size=n_features)
    for c in range(n_cells):
        n_pos = per_cell // 2
        n_neg = per_cell - n_pos
        for _ in range(n_pos):
            X.append(rng.normal(loc=0, scale=1, size=n_features) + 2 * direction)
            y.append(1)
            cells.append((f"cell{c}", "levelA", "extra", "more"))
        for _ in range(n_neg):
            X.append(rng.normal(loc=0, scale=1, size=n_features))
            y.append(0)
            cells.append((f"cell{c}", "levelA", "extra", "more"))
    return np.array(X, dtype=np.float32), np.array(y), cells


def test_loco_splits_never_split_a_cell():
    _, _, cells = _toy_data()
    for train_idx, test_idx, c in loco_splits(cells):
        assert set(train_idx).isdisjoint(set(test_idx))
        assert all(cells[i] == c for i in test_idx)
        assert all(cells[i] != c for i in train_idx)


def test_loco_splits_cover_every_row_exactly_once_as_test():
    _, _, cells = _toy_data()
    seen = []
    for _, test_idx, _ in loco_splits(cells):
        seen.extend(test_idx.tolist())
    assert sorted(seen) == list(range(len(cells)))


def test_scaler_fit_on_train_fold_only_logreg():
    """The leakage guard: scaler mean/scale must reflect X_train stats, not
    X_train+X_test combined — i.e. shifting the test fold must not move them."""
    X, y, cells = _toy_data()
    train_idx, test_idx, _ = loco_splits(cells)[0]
    X_train, y_train, X_test = X[train_idx], y[train_idx], X[test_idx]

    res = logreg_fold(X_train, y_train, X_test)
    expected_mean = X_train.mean(axis=0)
    expected_scale = X_train.std(axis=0)
    np.testing.assert_allclose(res.scaler_mean, expected_mean, atol=1e-5)
    np.testing.assert_allclose(res.scaler_scale, expected_scale, atol=1e-5)

    # Perturbing the test fold must not change the fitted scaler at all.
    X_test_shifted = X_test + 1000.0
    res2 = logreg_fold(X_train, y_train, X_test_shifted)
    np.testing.assert_allclose(res.scaler_mean, res2.scaler_mean)
    np.testing.assert_allclose(res.scaler_scale, res2.scaler_scale)


def test_scaler_fit_on_train_fold_only_dim():
    X, y, cells = _toy_data()
    train_idx, test_idx, _ = loco_splits(cells)[0]
    X_train, y_train, X_test = X[train_idx], y[train_idx], X[test_idx]
    res = dim_fold(X_train, y_train, X_test)
    expected_mean = X_train.mean(axis=0)
    np.testing.assert_allclose(res.scaler_mean, expected_mean, atol=1e-5)


def test_run_loco_recovers_signal_on_separable_toy_data():
    X, y, cells = _toy_data(per_cell=30)
    loco = run_loco(X, y, cells, "logreg")
    assert mean_cell_auc(loco.per_cell_auc) > 0.8


def test_permutation_within_cell_preserves_per_cell_class_balance():
    _, y, cells = _toy_data()
    rng = np.random.default_rng(1)
    y_perm = permute_labels_within_cell(y, cells, rng)
    cells_arr = np.asarray(cells, dtype=object)
    for c in set(cells):
        idx = np.where(cells_arr == c)[0]
        assert sorted(y[idx].tolist()) == sorted(y_perm[idx].tolist())


def test_cluster_bootstrap_ci_bounds_contain_point_estimate():
    per_cell_auc = {("a",): 0.9, ("b",): 0.7, ("c",): 0.8, ("d",): 0.85}
    point = mean_cell_auc(per_cell_auc)
    lo, hi = cluster_bootstrap_ci(per_cell_auc, n_reps=500)
    assert lo <= point <= hi


def test_w1_and_fpr_at_tpr_perfect_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.0, 0.1, 0.2, 1.0, 1.1, 1.2])
    assert w1_distance(y, scores) > 0.5
    assert fpr_at_tpr(y, scores, 0.95) == 0.0


def test_empirical_p_value_range():
    null = np.array([0.5] * 100)
    assert empirical_p_value(0.9, null) < 0.05
    assert empirical_p_value(0.5, null) > 0.5
