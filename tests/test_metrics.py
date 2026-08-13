"""Unit tests for src/utils/metrics.py"""

import numpy as np
import pytest
from bbd.metrics import fit_predict_loso, balanced_accuracy, auroc


class TestFitPredictLoso:
    def _make_data(self, n=40):
        rng = np.random.default_rng(0)
        X_pos = rng.normal(1.0, 0.3, (n // 2, 5))
        X_neg = rng.normal(-1.0, 0.3, (n // 2, 5))
        X = np.vstack([X_pos, X_neg])
        y = np.array([1] * (n // 2) + [0] * (n // 2))
        groups = np.array([f"s{i % 4:02d}" for i in range(n)])
        return X, y, groups

    def test_returns_arrays(self):
        X, y, groups = self._make_data()
        preds, scores = fit_predict_loso(X, y, groups)
        assert preds.shape == y.shape
        assert scores.shape == y.shape

    def test_separable_high_accuracy(self):
        X, y, groups = self._make_data()
        preds, scores = fit_predict_loso(X, y, groups)
        ba = balanced_accuracy(y, preds)
        assert ba > 0.7

    def test_scores_in_range(self):
        X, y, groups = self._make_data()
        _, scores = fit_predict_loso(X, y, groups)
        assert (scores >= 0.0).all() and (scores <= 1.0).all()


class TestBalancedAccuracy:
    def test_perfect(self):
        y = np.array([0, 0, 1, 1])
        preds = np.array([0, 0, 1, 1])
        assert balanced_accuracy(y, preds) == pytest.approx(1.0)

    def test_chance(self):
        y = np.array([0, 0, 1, 1])
        preds = np.array([1, 1, 0, 0])
        assert balanced_accuracy(y, preds) == pytest.approx(0.0)

    def test_imbalanced(self):
        y = np.array([0, 0, 0, 0, 1])
        preds = np.array([0, 0, 0, 0, 1])
        assert balanced_accuracy(y, preds) == pytest.approx(1.0)


class TestAuroc:
    def test_perfect(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        assert auroc(y, scores) == pytest.approx(1.0)

    def test_random(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 100)
        scores = rng.uniform(0, 1, 100)
        auc = auroc(y, scores)
        assert 0.0 <= auc <= 1.0

    def test_single_class_returns_nan(self):
        y = np.array([1, 1, 1])
        scores = np.array([0.9, 0.8, 0.7])
        assert np.isnan(auroc(y, scores))
