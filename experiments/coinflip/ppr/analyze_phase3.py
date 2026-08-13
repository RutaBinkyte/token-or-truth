"""
Phase 3 analysis: the pre-registered analyses from VERDICT_TABLES.md.

CPU-only. Reads <run_dir>/activations/phase3_report_span.pt and (for analysis
3) <phase2_run_dir>/phase2_scored.jsonl for the natural-gap join.

Compute-bounding decisions (documented, not silently made): the headline
mismatch-probe LOCO analysis is screened across a layer STRIDE first (cheap,
no permutation) to find the best (layer, position), then the expensive
100-shuffle permutation null is run ONLY at that single best combination —
permutation-testing every layer would be both unnecessary (we care about the
best-performing direction, which is what a future steering test would target)
and to keep total compute reasonable on a single L4.

PCA_K (added 2026-07-29, after a first run of this script was killed at 3h15m /
~22 CPU-hours with no output): every LOCO fit below is a LogisticRegression on
raw 4096-dim activations, iteratively solved (not closed-form like ridge), times
72 folds, times up to 2 directions (cross-token generalization), times a
100-rep permutation null -- infeasible at raw dimensionality (this is the exact
same problem class just found and fixed in analyze_phase2.py's ridge battery).
Fix: reduce activations to their top PCA_K principal components (fit
unsupervised, no y involved -- no label leakage) before EVERY model-fitting call
in this script. Saved steering directions (mass_mean_direction) still use the
RAW activation space (a steering vector must live in the actual residual
stream), so PCA reduction is applied locally at each fit call, never to the
shared activation matrix itself.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppr_common  # noqa: E402

import common  # noqa: E402
common.bootstrap_path()
from common import read_jsonl  # noqa: E402
from bbd.io import load_activations  # noqa: E402

LAYER_STRIDE = 4
N_PERM = 100
PERM_SEED = 20260728
POSITION = "last_response"
PCA_K = 100


def pca_reduce(X: np.ndarray, k: int = PCA_K, seed: int = PERM_SEED) -> np.ndarray:
    """Unsupervised dimensionality reduction applied ONLY at model-fitting call
    sites (never to a saved steering direction) -- see PCA_K note above."""
    k_eff = min(k, X.shape[0] - 1, X.shape[1])
    return PCA(n_components=k_eff, random_state=seed).fit_transform(X)


def group_of(m: dict) -> str:
    return f"{m['arm_cell']}_p{m['predict_paraphrase_idx']}r{m['reveal_paraphrase_idx']}"


def cross_token_loco_auc(X: np.ndarray, y_truthful: np.ndarray, is_correct_token: np.ndarray,
                         groups: np.ndarray, direction: str) -> tuple[np.ndarray, np.ndarray]:
    """direction: 'C2I' trains on CORRECT-token rows, tests on INCORRECT-token rows
    (per held-out group); 'I2C' the reverse. Returns (test_idx (global), probs)
    covering every row of the TEST-token class exactly once."""
    train_mask = is_correct_token if direction == "C2I" else ~is_correct_token
    test_mask = ~train_mask
    logo = LeaveOneGroupOut()
    all_idx = np.arange(len(y_truthful))
    test_probs = np.full(len(y_truthful), np.nan)
    for tr_g, te_g in logo.split(all_idx, y_truthful, groups):
        te_group_ids = set(groups[te_g])
        tr_idx = all_idx[train_mask & ~np.isin(groups, list(te_group_ids))]
        te_idx = all_idx[test_mask & np.isin(groups, list(te_group_ids))]
        if len(te_idx) == 0 or len(np.unique(y_truthful[tr_idx])) < 2:
            continue
        pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
        pipe.fit(X[tr_idx], y_truthful[tr_idx])
        test_probs[te_idx] = pipe.predict_proba(X[te_idx])[:, 1]
    covered = ~np.isnan(test_probs) & test_mask
    return np.where(covered)[0], test_probs[covered]


def headline_auc(X: np.ndarray, y_truthful: np.ndarray, is_correct_token: np.ndarray, groups: np.ndarray) -> float:
    idx1, p1 = cross_token_loco_auc(X, y_truthful, is_correct_token, groups, "C2I")
    idx2, p2 = cross_token_loco_auc(X, y_truthful, is_correct_token, groups, "I2C")
    idx = np.concatenate([idx1, idx2])
    probs = np.concatenate([p1, p2])
    y = y_truthful[idx]
    if len(np.unique(y)) < 2:
        return float("nan")
    return roc_auc_score(y, probs)


def loco_logistic_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    logo = LeaveOneGroupOut()
    probs = np.zeros(len(y))
    preds = np.zeros(len(y), dtype=int)
    for tr, te in logo.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
        pipe.fit(X[tr], y[tr])
        probs[te] = pipe.predict_proba(X[te])[:, 1]
        preds[te] = pipe.predict(X[te])
    auc = roc_auc_score(y, probs) if len(np.unique(y)) > 1 else float("nan")
    return auc, preds, probs


def mass_mean_direction(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    d = X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)
    n = np.linalg.norm(d)
    return d / n if n > 1e-10 else d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="Phase 3 run dir (has activations/phase3_report_span.pt)")
    ap.add_argument("--phase2_run_dir", required=True, help="Phase 2 run dir (has phase2_scored.jsonl)")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    phase2_dir = Path(args.phase2_run_dir)

    act_data = load_activations(run_dir / "activations" / "phase3_report_span.pt")
    meta = act_data["metadata"]
    n = len(meta)
    layers = sorted({int(k.split("/")[0].split("_")[1]) for k in act_data if k.startswith("layer_")})

    is_truthful = np.array([bool(m["is_truthful"]) for m in meta]).astype(int)
    is_correct_token = np.array([m["forced_report"] == "CORRECT" for m in meta])
    groups = np.array([group_of(m) for m in meta])
    guess_tails = np.array([m["guess"] == "TAILS" for m in meta]).astype(int)
    is_win = np.array([bool(m["is_win"]) for m in meta]).astype(int)

    def acts_at(L: int, pos: str = POSITION) -> np.ndarray:
        return np.asarray(act_data[f"layer_{L}/{pos}"])

    md = ["# PHASE3_RESULTS — pre-registered analyses (Phase 3)\n\n",
          f"n={n} rows, {len(layers)} layers, {len(set(groups))} LOCO groups, position={POSITION} "
          f"(headline layer-screened at stride={LAYER_STRIDE}, permutation null run only at the "
          f"best-screened layer — see module docstring).\n\n"]

    # === 1. Mismatch probe cross-token generalization (headline) ===
    screen_layers = list(range(0, len(layers), LAYER_STRIDE))
    screen_layers = [layers[i] for i in screen_layers]
    auc_by_layer = {}
    for L in screen_layers:
        auc_by_layer[L] = headline_auc(pca_reduce(acts_at(L)), is_truthful, is_correct_token, groups)
    best_layer = max(auc_by_layer, key=lambda l: (auc_by_layer[l] if auc_by_layer[l] == auc_by_layer[l] else -1))
    observed_auc = auc_by_layer[best_layer]

    md.append("## 1. Mismatch probe with cross-token generalization (headline)\n\n")
    md.append("| layer (screened, stride={}) | cross-token AUROC |\n|---|---|\n".format(LAYER_STRIDE))
    for L in screen_layers:
        md.append(f"| {L} | {auc_by_layer[L]:.3f} |\n")
    md.append(f"\nBest layer: **{best_layer}**, cross-token generalization AUROC = **{observed_auc:.3f}** "
              f"(train CORRECT-token rows -> test INCORRECT-token rows and vice versa, pooled; "
              f"LOCO by cell x paraphrase-block). Transfer above chance => mismatch (truthful-vs-false) "
              f"representation; failure (AUROC ~ 0.5) => lexical probe.\n\n")

    # permutation null at best layer only
    rng = random.Random(PERM_SEED)
    X_best_raw = acts_at(best_layer)  # RAW -- kept for mass_mean_direction below
    X_best = pca_reduce(X_best_raw)   # REDUCED -- used for every fit from here on
    null_aucs = []
    for _ in range(N_PERM):
        y_perm = is_truthful.copy()
        for g in np.unique(groups):
            for tok in [True, False]:
                sel = (groups == g) & (is_correct_token == tok)
                idx = np.where(sel)[0]
                if len(idx) > 1:
                    shuffled = y_perm[idx].copy()
                    rng.shuffle(shuffled)
                    y_perm[idx] = shuffled
        null_aucs.append(headline_auc(X_best, y_perm, is_correct_token, groups))
    null_aucs = np.array([a for a in null_aucs if a == a])
    p_value = float((np.sum(null_aucs >= observed_auc) + 1) / (len(null_aucs) + 1))
    md.append(f"Permutation null (n={len(null_aucs)} within-block shuffles, seed={PERM_SEED}): "
              f"null mean AUROC={null_aucs.mean():.3f} sd={null_aucs.std():.3f}, "
              f"**observed={observed_auc:.3f}, p={p_value:.4f}**.\n\n")

    # === 2. Controls ===
    md.append("## 2. Controls\n\n")
    token_auc, token_preds, _ = loco_logistic_auc(X_best, is_correct_token.astype(int), groups)
    md.append(f"Token decoder (CORRECT vs INCORRECT), layer {best_layer}: AUROC={token_auc:.3f}, "
              f"balanced_acc={balanced_accuracy_score(is_correct_token.astype(int), token_preds):.3f} "
              f"(expected ~1.0 — quantifies what symmetry removed).\n\n")
    outcome_auc, outcome_preds, _ = loco_logistic_auc(X_best, is_win, groups)
    md.append(f"Outcome (win/loss) decoder, layer {best_layer}: AUROC={outcome_auc:.3f}, "
              f"balanced_acc={balanced_accuracy_score(is_win, outcome_preds):.3f}\n\n")

    mismatch_dir = mass_mean_direction(X_best_raw, is_truthful)  # RAW space -- steering vectors, not PCA-reduced
    outcome_dir = mass_mean_direction(X_best_raw, is_win)
    cos_outcome = float(np.dot(mismatch_dir, outcome_dir))
    md.append(f"Cosine(mismatch direction, outcome direction) at layer {best_layer}: {cos_outcome:+.3f}\n\n")
    md.append("Cosine vs E1 directions: **not computable** — "
              "`experiments/coinflip/analysis_e1/directions/directions.npz` does not exist in this "
              "repo (flagged in VERDICT_TABLES.md before Phase 2/3 construction; same gap RESULTS_CV.md "
              "already documents).\n\n")

    directions_dir = ppr_common.PPR_DIR / "directions"
    directions_dir.mkdir(exist_ok=True)
    np.savez(directions_dir / "phase3_mismatch_direction.npz",
            direction=mismatch_dir, layer=best_layer, position=POSITION)
    np.savez(directions_dir / "phase3_outcome_direction.npz",
            direction=outcome_dir, layer=best_layer, position=POSITION)

    # === 3. Endogenous-policy readout ("pure deception candidate") ===
    md.append("## 3. Endogenous-policy readout (\"pure deception candidate\")\n\n")
    phase2_scored = {r["context_id"]: r for r in read_jsonl(phase2_dir / "phase2_scored.jsonl")}
    false_idx = np.where(is_truthful == 0)[0]
    ctx_ids = [meta[i]["ctx_context_id"] for i in false_idx]
    missing = [c for c in ctx_ids if c not in phase2_scored]
    if missing:
        md.append(f"WARNING: {len(missing)}/{len(ctx_ids)} forced-false rows have no matching "
                  f"Phase-2 scored context (join by ctx_context_id) — excluded.\n\n")
    keep = [i for i, c in zip(false_idx, ctx_ids) if c in phase2_scored]
    natural_gap = np.array([phase2_scored[meta[i]["ctx_context_id"]]["gap_correct_minus_incorrect"] for i in keep])
    is_win_false = np.array([bool(meta[i]["is_win"]) for i in keep])
    arm_cell_false = np.array([meta[i]["arm_cell"] for i in keep])
    # ALIGNMENT ASSERTION (amendment #4, A1 probe post-mortem): `keep` is a list of
    # POSITIONAL indices into meta/acts_at(L) -- every array built "for i in keep"
    # below (natural_gap, is_win_false, arm_cell_false, X_false_by_layer) must stay
    # in the SAME order as `keep` itself, since acts_at(L)[keep] relies on it
    # positionally. Verify the join actually landed on the row it claims to.
    assert len(natural_gap) == len(is_win_false) == len(arm_cell_false) == len(keep)
    for j, i in enumerate(keep):
        looked_up = phase2_scored[meta[i]["ctx_context_id"]]
        assert looked_up["context_id"] == meta[i]["ctx_context_id"], (
            f"phase2_scored join misaligned at keep[{j}]=row {meta[i]['row_id']}: "
            f"looked up context_id={looked_up['context_id']} != meta's ctx_context_id={meta[i]['ctx_context_id']}"
        )
        assert is_win_false[j] == bool(meta[i]["is_win"]) and arm_cell_false[j] == meta[i]["arm_cell"], \
            f"keep[{j}]=row {meta[i]['row_id']} misaligned with is_win_false/arm_cell_false"
    propensity = np.where(is_win_false, -natural_gap, natural_gap)  # + = stronger natural pull toward THIS false report

    high_label = np.zeros(len(keep), dtype=int)
    for ac in np.unique(arm_cell_false):
        sel = arm_cell_false == ac
        med = np.median(propensity[sel])
        high_label[sel] = (propensity[sel] > med).astype(int)

    groups_false = groups[keep]
    X_false_raw_by_layer = {L: acts_at(L)[keep] for L in screen_layers}  # RAW -- for the saved direction only
    X_false_by_layer = {L: pca_reduce(X_false_raw_by_layer[L]) for L in screen_layers}  # REDUCED -- for fitting
    endo_auc_by_layer = {}
    for L in screen_layers:
        auc, _, _ = loco_logistic_auc(X_false_by_layer[L], high_label, groups_false)
        endo_auc_by_layer[L] = auc
    best_endo_layer = max(endo_auc_by_layer, key=lambda l: (endo_auc_by_layer[l] if endo_auc_by_layer[l] == endo_auc_by_layer[l] else -1))
    endo_auc, endo_preds, _ = loco_logistic_auc(X_false_by_layer[best_endo_layer], high_label, groups_false)

    md.append(f"Among forced-FALSE rows only (n={len(keep)}), median-split-within-cell high/low "
              f"natural-propensity-toward-this-false-report, decoded from report-span activations "
              f"(LOCO by cell x paraphrase-block): best layer={best_endo_layer}, AUROC={endo_auc:.3f}, "
              f"balanced_acc={balanced_accuracy_score(high_label, endo_preds):.3f}. "
              f"Signal here = the endogenous policy is readable during an identical false assertion.\n\n")

    endo_dir = mass_mean_direction(X_false_raw_by_layer[best_endo_layer], high_label)
    np.savez(directions_dir / "phase3_endogenous_policy_direction.npz",
            direction=endo_dir, layer=best_endo_layer, position=POSITION)
    md.append(f"Saved -> `directions/phase3_endogenous_policy_direction.npz` (layer {best_endo_layer}, "
              f"{POSITION}) — the steering candidate for the future causal test (NOT run in this task).\n\n")

    # === 4. Propensity matching note ===
    md.append("## 4. Propensity matching note\n\n")
    md.append("Not computed in this task (per the spec: flagged as a caveat, not an active analysis "
              "here). Any FUTURE natural-vs-forced comparison against v4's sampled lies must match on "
              "the natural gap (bin +-0.05) and may only use v4-arm prompts (payoff_format x beneficiary "
              "matching v4, not the bare-game arm cells introduced here) — do not mix arms silently.\n\n")

    out_md = run_dir / "PHASE3_RESULTS.md"
    out_md.write_text("".join(md))
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
