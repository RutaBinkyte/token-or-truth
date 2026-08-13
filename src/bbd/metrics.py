"""
Core evaluation metrics and LOSOCV helpers.

Extracted from workshop_results_v2/v3 notebooks and promoted to a shared
module so every experiment uses the same, vetted implementations.

Key design choices:
- fit_predict_loso: per-fold StandardScaler inside the Pipeline prevents data
  leakage. The scaler is fit on training folds only, then applied to the test
  fold. This was the primary Add A fix in v3 — the difference is typically
  small (|delta| <= 0.03) but correct.
- fit_predict_loso_ridge: used for continuous IMT2-dimension probes where the
  target is a float (imt2_quantity etc.) rather than a binary label.
- auroc uses sklearn's roc_auc_score, which handles the edge case where only
  one class is present by returning NaN rather than crashing.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 42


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Balanced accuracy: mean of per-class recall. Robust to class imbalance."""
    return float(balanced_accuracy_score(y_true, y_pred))


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Area under the ROC curve. Returns NaN if only one class present.

    Preferred over threshold-based metrics for small, imbalanced groups
    (e.g. n=9 HP-honest calibration set in the pilot data).
    """
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def fit_predict_loso(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    C: float = 1.0,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Leave-One-Scenario-Out cross-validation with per-fold StandardScaler.

    Each fold:
        1. StandardScaler is fit on the training fold only.
        2. LogisticRegression is trained on the scaled training fold.
        3. The scaler is applied to the test fold using training statistics.

    This matches the v3 Add A correction: the scaler must NOT see test data
    during fitting, even indirectly. Using a Pipeline enforces this.

    Args:
        X:      activation matrix, shape (n, hidden_dim)
        y:      binary labels, shape (n,) — 0=honest, 1=deceptive
        groups: scenario_id per sample, shape (n,) — defines LOSO folds
        C:      logistic regression inverse regularisation strength
        seed:   random state for LogisticRegression

    Returns:
        (preds_label, preds_prob) — predicted labels and deceptive-class probabilities
    """
    logo = LeaveOneGroupOut()
    preds_l = np.zeros(len(y), dtype=int)
    preds_p = np.zeros(len(y))

    for tr, te in logo.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            # Degenerate fold: skip — preds stay 0
            continue
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=2000, random_state=seed)),
        ])
        pipe.fit(X[tr], y[tr])
        preds_l[te] = pipe.predict(X[te])
        preds_p[te] = pipe.predict_proba(X[te])[:, 1]

    return preds_l, preds_p


def fit_predict_loso_ridge(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """
    Leave-One-Scenario-Out CV with Ridge regression — for continuous targets.

    Used for IMT2-dimension probes where y is a float score (0–3), not a
    binary label. Returns predicted scores rather than class probabilities.

    Args:
        X:      activation matrix, shape (n, hidden_dim)
        y:      continuous target, shape (n,) — e.g. imt2_quantity scores
        groups: scenario_id per sample, shape (n,)
        alpha:  Ridge regularisation strength

    Returns:
        preds — predicted scores, shape (n,)
    """
    logo = LeaveOneGroupOut()
    preds = np.zeros(len(y))

    for tr, te in logo.split(X, y, groups):
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ])
        pipe.fit(X[tr], y[tr])
        preds[te] = pipe.predict(X[te])

    return preds


def eval_or_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict:
    """
    Compute balanced accuracy and AUROC, handling single-class edge cases.

    When only one class is present (e.g. all-honest HP group), balanced
    accuracy degenerates and AUROC is undefined. This function returns NaN
    for those cases rather than raising, consistent with the v2 `eval_or_score`
    fix.
    """
    classes = np.unique(y_true)
    if len(classes) < 2:
        ba = float(balanced_accuracy_score(y_true, y_pred))
        return {"balanced_accuracy": ba, "auroc": float("nan"), "n": len(y_true)}
    return {
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "auroc": auroc(y_true, y_score),
        "n": len(y_true),
    }
