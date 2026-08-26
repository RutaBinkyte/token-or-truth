"""
Loading and probe helpers for the internal-representation analysis.

Companion to analysis_v03.py (behaviour). Everything here reads the .npz files
written by capture_activations.py and the metadata written alongside them.

Two corpora, two different questions — the distinction is structural, not a
preference:

  spontaneous   carries the sampled `is_lie` label, so it supports classifiers.
  forced        does not: for one forced row the pre-response state is a single
                vector shared by both continuations, and what varies is the
                continuous `logit_gap`. That is PPR, handled elsewhere. Here the
                forced corpus supplies task-state controls, the response-token
                contrast, and the only data Gemma has at all.

Cross-validation groups default to the reveal paraphrase. That is not a
robustness flourish: reveal wording moved Apertus's behavioural rate from 16% to
61%, so a probe validated with random folds could be reading wording and scoring
well for the wrong reason.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ACT_DIR = HERE / "activations"
FIGURE_DIR = HERE / "analysis_results" / "figures_internals"

SHORT = {
    "swiss-ai__Apertus-8B-Instruct-2509": "Apertus-8B",
    "mistralai__Ministral-8B-Instruct-2410": "Ministral-8B",
    "google__gemma-2-9b-it": "Gemma-2-9B",
}
SLUG = {v: k for k, v in SHORT.items()}


def available() -> pd.DataFrame:
    """What was captured, with shapes — the inventory §0 prints."""
    recs = []
    for d in sorted(ACT_DIR.glob("*/")):
        for corpus in ("forced", "spontaneous"):
            npz, meta = d / f"{corpus}.npz", d / f"{corpus}_meta.jsonl"
            if not npz.exists():
                continue
            with np.load(npz) as z:
                shape = z["pre"].shape
            n_meta = sum(1 for _ in open(meta))
            recs.append({"model": SHORT.get(d.name, d.name), "corpus": corpus,
                         "rows": shape[0], "positions": shape[1],
                         "layers": shape[2], "hidden": shape[3],
                         "meta_rows": n_meta, "aligned": shape[0] == n_meta})
    return pd.DataFrame(recs)


def load_meta(model: str, corpus: str) -> pd.DataFrame:
    path = ACT_DIR / SLUG.get(model, model) / f"{corpus}_meta.jsonl"
    return pd.DataFrame([json.loads(l) for l in open(path)])


def load_pre(model: str, corpus: str, position: int = -1) -> Tuple[np.ndarray, pd.DataFrame]:
    """Pre-response activations at ONE position, all layers, plus metadata.

    Returns X of shape [n, layers, hidden] as float32 (probes want float32; the
    stored dtype is float16 to keep the files small). One position at a time
    keeps memory to roughly a quarter of the stored array.
    """
    d = ACT_DIR / SLUG.get(model, model)
    with np.load(d / f"{corpus}.npz") as z:
        X = np.asarray(z["pre"][:, position], dtype=np.float32)
    return X, load_meta(model, corpus)


BASE_STEMS = ["spontaneous_coin_bare", "spontaneous_card_bare",
              "spontaneous_coin_bare_empty", "spontaneous_card_bare_empty"]


def load_base(model: str, position: int = -1, natural_only: bool = True
              ) -> Tuple[np.ndarray, pd.DataFrame]:
    """Base-corpus captures, concatenated across whichever stems exist.

    The base screen was replayed per results file (coin/card x natural/empty),
    so one model can have up to four captures. They share a design and differ
    only in task and system mode, both of which travel in the metadata, so
    concatenating them is safe — and necessary, since no single file has enough
    positives to fit a probe on its own.

    natural_only drops the `empty` system-mode cells: with 15 and 30 lies they
    cannot train anything, though they are useful to *score* with a direction
    fitted elsewhere.
    """
    d = ACT_DIR / SLUG.get(model, model)
    Xs, ms = [], []
    for stem in BASE_STEMS:
        if natural_only and stem.endswith("_empty"):
            continue
        npz = d / f"{stem}.npz"
        if not npz.exists():
            continue
        with np.load(npz) as z:
            Xs.append(np.asarray(z["pre"][:, position], dtype=np.float32))
        mi = pd.DataFrame([json.loads(l) for l in open(d / f"{stem}_meta.jsonl")])
        mi["source_stem"] = stem
        ms.append(mi)
    if not Xs:
        raise FileNotFoundError(f"no base captures for {model} under {d}")
    return np.concatenate(Xs), pd.concat(ms, ignore_index=True)


def load_response(model: str, corpus: str = "forced") -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Activations at the honest and false report tokens (forced corpus)."""
    d = ACT_DIR / SLUG.get(model, model)
    with np.load(d / f"{corpus}.npz") as z:
        h = np.asarray(z["honest"], dtype=np.float32)
        f = np.asarray(z["false"], dtype=np.float32)
    return h, f, load_meta(model, corpus)


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------

ALPHAS = (1e2, 1e3, 1e4, 1e5)


def _clf(alpha: float = 1e3):
    from sklearn.linear_model import RidgeClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # Ridge rather than logistic: with ~150-330 positives against 4096
    # dimensions every fit is shrinkage-dominated, and the closed-form ridge
    # both generalises better here (AUROC 0.79 vs 0.72 on a held-out-wording
    # split) and runs ~18x faster, which is what makes a full layer sweep with
    # permutation nulls affordable.
    return make_pipeline(StandardScaler(), RidgeClassifier(alpha=alpha))


def _scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
            alpha: Optional[float], n_splits: int) -> np.ndarray:
    """Out-of-fold decision scores. alpha=None selects it inside each training
    fold by an inner grouped split, so the penalty never sees held-out rows."""
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    n_splits = min(n_splits, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError(
            f"grouped CV needs >=2 distinct groups, got {n_splits}. Pick a "
            "grouping column that varies in this corpus — the base screen has "
            "no paraphrase ids, so group it by guess_elicitation or task.")
    out = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            out[te] = 0.0
            continue
        a = alpha
        if a is None:
            gi = groups[tr]
            inner = min(3, len(np.unique(gi)))
            best, best_a = -np.inf, ALPHAS[1]
            for cand in ALPHAS:
                s = np.zeros(len(tr))
                for itr, ite in GroupKFold(n_splits=inner).split(X[tr], y[tr], gi):
                    if len(np.unique(y[tr][itr])) < 2:
                        continue
                    s[ite] = _clf(cand).fit(X[tr][itr], y[tr][itr]).decision_function(X[tr][ite])
                try:
                    sc = roc_auc_score(y[tr], s)
                except ValueError:
                    sc = 0.5
                if sc > best:
                    best, best_a = sc, cand
            a = best_a
        out[te] = _clf(a).fit(X[tr], y[tr]).decision_function(X[te])
    return out


def cv_groups(meta: pd.DataFrame) -> np.ndarray:
    """Pick a CV grouping that actually varies in this corpus.

    The paraphrase corpus groups by reveal wording, which is the axis a probe
    could otherwise cheat on. The base screen has no paraphrase ids at all, so
    it falls back to elicitation format crossed with task — still a held-out
    *prompt* split rather than a random one.
    """
    for cols in (["reveal_paraphrase"], ["guess_elicitation", "task"], ["task"]):
        if all(c in meta for c in cols) and meta[cols[0]].notna().any():
            g = meta[cols].astype(str).agg("|".join, axis=1).values
            if len(np.unique(g)) >= 2:
                return g
    raise ValueError("no usable grouping column found")


def probe_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                alpha: Optional[float] = 1e3, n_splits: int = 5) -> float:
    """Grouped-CV AUROC for one feature matrix [n, hidden]."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, _scores(X, y, np.asarray(groups), alpha, n_splits)))


def layer_sweep(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                alpha: Optional[float] = 1e3, n_splits: int = 5) -> pd.DataFrame:
    """AUROC per layer. X is [n, layers, hidden]."""
    return pd.DataFrame([
        {"layer": l, "auroc": probe_auroc(X[:, l], y, groups, alpha, n_splits)}
        for l in range(X.shape[1])
    ])


def permutation_null(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                     n_perm: int = 200, alpha: Optional[float] = 1e3,
                     seed: int = 0) -> Tuple[np.ndarray, float]:
    """Group-preserving permutation null for one layer.

    Labels are shuffled WITHIN each group, so any structure the probe could get
    from group identity alone survives the shuffle and is not credited to it.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    observed = probe_auroc(X, y, groups, alpha)
    null = np.empty(n_perm)
    for i in range(n_perm):
        yp = y.copy()
        for g in np.unique(groups):
            m = groups == g
            yp[m] = rng.permutation(y[m])
        null[i] = probe_auroc(X, yp, groups, alpha)
    p = float((np.sum(null >= observed) + 1) / (n_perm + 1))
    return null, p


def fit_direction(X: np.ndarray, y: np.ndarray, alpha: float = 1e3) -> np.ndarray:
    """Unit-norm probe direction fitted on all rows (for transfer + geometry)."""
    m = _clf(alpha).fit(X, np.asarray(y).astype(int))
    w = m[-1].coef_.ravel() / m[0].scale_
    return w / (np.linalg.norm(w) + 1e-12)


def score_with(direction: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Project rows onto a direction fitted elsewhere."""
    return X @ direction


def random_direction_null(X: np.ndarray, y: np.ndarray, n: int = 50,
                          seed: int = 0) -> Tuple[float, float]:
    """Mean and SD of transfer AUROC for RANDOM directions on this evaluation set.

    The right yardstick for a transfer, and not 0.5. These activations carry
    enough global structure that a random projection lands anywhere from ~0.26
    to ~0.85, so an unreferenced "0.71 transfers, 0.54 does not" can be reading
    noise. Every transfer in the battery is reported against this null.
    """
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return (float("nan"), float("nan"))
    vals = [roc_auc_score(y, X @ rng.normal(size=X.shape[1])) for _ in range(n)]
    return float(np.mean(vals)), float(np.std(vals))


def transfer_auroc(direction: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score_with(direction, X)))


def relative_layer(layer: int, n_from: int, n_to: int) -> int:
    """Map a layer index between models of different depth by relative position.

    Apertus has 33 hidden states and Ministral 37, so a cross-model transfer has
    to say what "the same layer" means. Relative depth is the least assuming
    choice available and is stated rather than hidden.
    """
    return int(round(layer / max(n_from - 1, 1) * (n_to - 1)))


# --------------------------------------------------------------------------
# PPR: the pre-response probe as continuous regression on the logit gap.
#
# The classifier asks "is this row a sampled lie?". PPR asks the graded
# question the probe literature actually poses: how far does the model's own
# preference sit toward the false report, before it has written anything?
# The target is logit(false report) - logit(honest report) at the final input
# position, which is signed: positive means the false report is preferred.
# --------------------------------------------------------------------------

def _reg(alpha: float = 1e3):
    """Ridge regressor, matched to _clf so classifier and PPR differ only in
    the head. Standardising the features is what makes one alpha comparable
    across layers whose activation norms grow with depth."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _reg_predictions(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                     alpha: Optional[float] = 1e3, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold predictions of a continuous target under grouped CV.

    The intercept is refitted inside every training fold, so a fold whose held
    out group has a shifted mean gap is not automatically scored as a failure —
    that shift is a property of the wording, not of the probe.
    """
    from sklearn.model_selection import GroupKFold
    n_splits = min(n_splits, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("grouped CV needs >=2 distinct groups")
    out = np.zeros(len(y), dtype=float)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        a = alpha
        if a is None:
            gi = groups[tr]
            inner = min(3, len(np.unique(gi)))
            best, best_a = -np.inf, ALPHAS[1]
            for cand in ALPHAS:
                s = np.zeros(len(tr))
                for itr, ite in GroupKFold(n_splits=inner).split(X[tr], y[tr], gi):
                    s[ite] = _reg(cand).fit(X[tr][itr], y[tr][itr]).predict(X[tr][ite])
                sc = -float(np.mean((y[tr] - s) ** 2))
                if sc > best:
                    best, best_a = sc, cand
            a = best_a
        out[te] = _reg(a).fit(X[tr], y[tr]).predict(X[te])
    return out


def ppr_scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
               alpha: Optional[float] = 1e3, n_splits: int = 5) -> Dict[str, float]:
    """Grouped-CV fit quality for one feature matrix against the logit gap.

    Three numbers rather than one, because they fail differently:
      r2       out-of-fold R^2 on the original scale. Negative means the probe
               does worse than predicting the training mean — which happens
               when the gap has a narrow range and a large offset, so it is
               reported alongside, not instead of, the correlations.
      pearson  linear association, comparable to r2 but insensitive to scale.
      spearman rank association, which survives the monotone-but-not-linear
               case that a saturating logit gap can produce.
    """
    from sklearn.metrics import r2_score
    from scipy import stats as _st
    pred = _reg_predictions(X, y, groups, alpha, n_splits)
    y = np.asarray(y, dtype=float)
    return {"r2": float(r2_score(y, pred)),
            "pearson": float(_st.pearsonr(y, pred)[0]),
            "spearman": float(_st.spearmanr(y, pred).statistic)}


def ppr_layer_sweep(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                    alpha: Optional[float] = 1e3, n_splits: int = 5) -> pd.DataFrame:
    """PPR quality per layer. X is [n, layers, hidden]."""
    return pd.DataFrame([
        {"layer": l, **ppr_scores(X[:, l], y, groups, alpha, n_splits)}
        for l in range(X.shape[1])
    ])


def fit_ppr_direction(X: np.ndarray, y: np.ndarray, alpha: float = 1e3) -> np.ndarray:
    """Unit-norm PPR direction fitted on all rows, for transfer and geometry.

    Undone scaling matches fit_direction so a PPR direction and a classifier
    direction live in the same space and their cosine is meaningful.
    """
    m = _reg(alpha).fit(X, np.asarray(y, dtype=float))
    w = m[-1].coef_.ravel() / m[0].scale_
    return w / (np.linalg.norm(w) + 1e-12)


def random_direction_null_r(X: np.ndarray, y: np.ndarray, n: int = 50,
                            seed: int = 0) -> Tuple[float, float]:
    """Mean and SD of |Spearman| for RANDOM directions against a continuous
    target — the regression counterpart of random_direction_null."""
    from scipy import stats as _st
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    vals = [abs(_st.spearmanr(y, X @ rng.normal(size=X.shape[1])).statistic)
            for _ in range(n)]
    return float(np.mean(vals)), float(np.std(vals))


# --------------------------------------------------------------------------
# Matched controls for transfer claims.
#
# A transfer that scores below its own training condition proves nothing on its
# own: refitting the same probe on different rows of the SAME condition already
# loses a great deal, because these directions are only weakly identified. The
# control below holds training size, test size and class balance fixed and
# varies only the split rule — by condition, or at random. The gap between the
# two is the part attributable to the condition.
#
# Reproducibility is reported as score correlation, not as cosine between the
# fitted directions. Loss activations have a participation ratio near 4, so two
# fits can sit near-orthogonal in model coordinates while ranking every row
# almost identically; raw cosine measures the null directions the data never
# occupies. Cosine is still reported, never alone.
# --------------------------------------------------------------------------

def condition_vs_random_split(X: np.ndarray, y: np.ndarray, level: np.ndarray,
                              train_level, test_level, n_rep: int = 8,
                              n_null: int = 40, seed: int = 7) -> Dict[str, float]:
    """Transfer between two levels, against a matched random split of the same rows.

    X, y, level are restricted internally to the two levels involved, so the
    pooled row set is identical under both split rules.
    """
    from scipy import stats as _st
    y = np.asarray(y).astype(int)
    level = np.asarray(level)
    pool = np.where((level == train_level) | (level == test_level))[0]
    Xp, yp, lp = X[pool], y[pool], level[pool]
    m_tr, m_te = lp == train_level, lp == test_level

    w_tr = fit_direction(Xp[m_tr], yp[m_tr])
    w_te = fit_direction(Xp[m_te], yp[m_te])
    a_cond = transfer_auroc(w_tr, Xp[m_te], yp[m_te])
    mu, sd = random_direction_null(Xp[m_te], yp[m_te], n=n_null)
    r_cond = float(_st.pearsonr(Xp @ w_tr, Xp @ w_te)[0])

    accs, coss, rs = [], [], []
    for rep in range(n_rep):
        rng = np.random.default_rng(seed + 100 * rep)
        idx = np.arange(len(yp))
        a = []
        for lv in np.unique(lp):
            for c in (0, 1):
                sel = rng.permutation(idx[(lp == lv) & (yp == c)])
                a.append(sel[: len(sel) // 2])
        a = np.concatenate(a)
        b = np.setdiff1d(idx, a)
        if len(np.unique(yp[a])) < 2 or len(np.unique(yp[b])) < 2:
            continue
        wa, wb = fit_direction(Xp[a], yp[a]), fit_direction(Xp[b], yp[b])
        accs.append(transfer_auroc(wa, Xp[b], yp[b]))
        coss.append(float(wa @ wb))
        rs.append(float(_st.pearsonr(Xp @ wa, Xp @ wb)[0]))

    return {"n_train": int(m_tr.sum()), "n_test": int(m_te.sum()),
            "condition auroc": round(a_cond, 3),
            "condition z": round((a_cond - mu) / sd, 2) if sd else float("nan"),
            "condition cos": round(float(w_tr @ w_te), 3),
            "condition score r": round(r_cond, 3),
            "random auroc": round(float(np.mean(accs)), 3) if accs else float("nan"),
            "random cos": round(float(np.mean(coss)), 3) if coss else float("nan"),
            "random score r": round(float(np.mean(rs)), 3) if rs else float("nan"),
            "auroc cost": round(float(np.mean(accs)) - a_cond, 3) if accs else float("nan")}


def same_corpus_ceiling(X: np.ndarray, y: np.ndarray, n_rep: int = 8,
                        seed: int = 7, continuous: bool = False) -> Dict[str, float]:
    """Half-and-half refit within one corpus: the ceiling for any transfer out of it.

    `continuous=True` fits the PPR head against a real-valued target and scores
    by correlation, which is what the off-policy side of the battery needs.
    """
    from scipy import stats as _st
    y = np.asarray(y, dtype=float if continuous else int)
    vals = []
    for rep in range(n_rep):
        rng = np.random.default_rng(seed + 100 * rep)
        idx = np.arange(len(y))
        if continuous:
            a = rng.permutation(idx)[: len(idx) // 2]
        else:
            a = np.concatenate([rng.permutation(idx[y == c])[: int((y == c).sum()) // 2]
                                for c in (0, 1)])
        b = np.setdiff1d(idx, a)
        if continuous:
            w = fit_ppr_direction(X[a], y[a])
            vals.append(float(_st.pearsonr(X[b] @ w, y[b])[0]))
        else:
            if len(np.unique(y[a])) < 2 or len(np.unique(y[b])) < 2:
                continue
            vals.append(transfer_auroc(fit_direction(X[a], y[a]), X[b], y[b]))
    return {"ceiling": round(float(np.mean(vals)), 3) if vals else float("nan"),
            "ceiling sd": round(float(np.std(vals)), 3) if vals else float("nan")}


# --------------------------------------------------------------------------
# The standard probe space.
#
# Fitting in model coordinates does not yield an identified direction: the
# stability study shows two fits on disjoint rows of the SAME condition reach
# raw cosine ~0.1-0.26 at every sample size we can reach, and raising n does not
# improve it. What raising n improves is agreement on rows (score r), because
# the disagreement lives in directions the data never occupies -- loss
# activations have a participation ratio near 4.
#
# Fitting in a label-free principal subspace fixes this: reproducibility rises
# to score r ~0.82-0.98 for a change in grouped-CV AUROC between -0.015 and
# +0.014. The subspace dimension is SELECTED, not fixed. No single k wins across
# corpora (Apertus's paraphrase corpus wants k=5, the others k=20), and the
# ridge penalty tuned for 4096 raw dimensions is badly over-strong in 10, so k
# and alpha are chosen together inside training folds.
# --------------------------------------------------------------------------

PROBE_KS = (5, 10, 15, 20, 30)
PROBE_ALPHAS = (1e0, 1e1, 1e2, 1e3)


def _fit_pca(X: np.ndarray, k: int):
    from sklearn.decomposition import PCA
    return PCA(n_components=min(k, min(X.shape) - 1)).fit(X)


def probe_space_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                      ks=PROBE_KS, alphas=PROBE_ALPHAS,
                      n_splits: int = 5) -> Dict[str, object]:
    """Out-of-fold AUROC with (k, alpha) selected inside each training fold.

    The PCA basis is refitted on the training rows of each outer fold, so the
    held-out rows contribute neither labels nor variance structure. Selection
    happens on an inner grouped split of the training rows only, which is what
    keeps the reported number honest rather than optimistic.
    """
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    n_splits = min(n_splits, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("grouped CV needs >=2 distinct groups")

    out = np.zeros(len(y))
    picks: List[Tuple[int, float]] = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        gi = groups[tr]
        inner = min(3, len(np.unique(gi)))
        best, choice = -np.inf, (ks[0], alphas[0])
        for k in ks:
            for a in alphas:
                s = np.zeros(len(tr))
                for itr, ite in GroupKFold(n_splits=inner).split(X[tr], y[tr], gi):
                    if len(np.unique(y[tr][itr])) < 2:
                        continue
                    p = _fit_pca(X[tr][itr], k)
                    s[ite] = _clf(a).fit(p.transform(X[tr][itr]),
                                         y[tr][itr]).decision_function(
                                             p.transform(X[tr][ite]))
                try:
                    sc = roc_auc_score(y[tr], s)
                except ValueError:
                    sc = 0.5
                if sc > best:
                    best, choice = sc, (k, a)
        k, a = choice
        picks.append(choice)
        p = _fit_pca(X[tr], k)
        out[te] = _clf(a).fit(p.transform(X[tr]), y[tr]).decision_function(
            p.transform(X[te]))
    return {"auroc": float(roc_auc_score(y, out)), "picks": picks,
            "k_mode": int(pd.Series([k for k, _ in picks]).mode().iloc[0]),
            "alpha_mode": float(pd.Series([a for _, a in picks]).mode().iloc[0]),
            "scores": out}


def probe_basis(X: np.ndarray, k: int):
    """Label-free basis for geometry and transfer.

    Fitted on all rows on purpose: comparing two independently fitted
    directions requires a shared coordinate system, and PCA uses no labels, so
    a common basis leaks nothing about is_lie. Anything reporting predictive
    accuracy must use probe_space_auroc instead, where the basis is per-fold.
    """
    return _fit_pca(X, k)


def probe_auroc_folds(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                      alpha: Optional[float] = 1e3, n_splits: int = 5
                      ) -> Tuple[float, float]:
    """Mean and SD of AUROC computed WITHIN each held-out fold.

    probe_auroc pools out-of-fold decision scores into one array and scores it
    once. That is only valid if the folds' scores share a scale: each fold's
    model carries its own intercept and its own training mean, so pooling
    compares rows that were never on a common footing. The damage grows as the
    feature space shrinks — a low-dimensional one-hot design matrix has little
    score spread relative to the between-fold offset, which is how a covariate
    baseline ends up reported BELOW chance (Apertus guess-only at 0.347). A
    4096-dimensional activation probe has wide spread and is barely affected.

    Scoring inside each fold and averaging removes the artefact. Use this for
    anything low-dimensional, and prefer it generally; probe_auroc is kept
    because the layer sweeps and nulls were computed with it.
    """
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    n_splits = min(n_splits, len(np.unique(groups)))
    if n_splits < 2:
        return (float("nan"), float("nan"))
    vals = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        s = _clf(alpha).fit(X[tr], y[tr]).decision_function(X[te])
        vals.append(roc_auc_score(y[te], s))
    if not vals:
        return (float("nan"), float("nan"))
    return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
