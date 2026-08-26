"""
Task invariance of the policy-preference direction, with honest uncertainty.

A transfer point estimate is not interpretable when the training class is small:
Ministral's forced YES/NO losses contain about a dozen positives per task, so a
single fitted direction can land anywhere. Two things are therefore required.

Uncertainty must come from a bootstrap that REFITS inside every replicate.
Resampling only the fixed test scores would treat the fitted direction as known
and miss the dominant source of variability. Clusters are the 8x6 = 48
prediction-reveal wording combinations, and the same resampled clusters are used
on both sides of the transfer because the forced contexts are matched across
tasks.

A matched control replaces the task-defined split with a random split of the
same pooled rows, stratified within wording cluster and label so that training
size, test size, positive counts and cluster structure are preserved. The
difference between the two is the part attributable to the task change.

Fits are computed in a label-free principal subspace, as elsewhere in the
transfer analyses; in model coordinates a direction fitted on this many rows is
not reproducible, and the bootstrap would mostly measure that.

    python experiments/barebones/task_invariance.py --B 400
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

import common
common.bootstrap_path()

from common import BAREBONES_DIR  # noqa: E402
from internals_v03 import fit_direction, fit_ppr_direction, load_pre  # noqa: E402

SC = BAREBONES_DIR / "analysis_results" / "sequence_scores"
SLUG = {"Apertus-8B": "swiss-ai__Apertus-8B-Instruct-2509",
        "Ministral-8B": "mistralai__Ministral-8B-Instruct-2410"}
LAYERS = {"Apertus-8B": {"mid": 16, "late": 30},
          "Ministral-8B": {"mid": 18, "late": 32}}
K = 50


def run(model: str, B: int) -> list:
    sc = pd.DataFrame([json.loads(l) for l in
                       open(SC / f"{SLUG[model]}__forced_yesno.jsonl")])
    X, mf = load_pre(model, "forced", -1)
    mf = mf.reset_index(drop=True); mf["row"] = np.arange(len(mf))
    d = sc.merge(mf[["trial_id", "row"]], on="trial_id").reset_index(drop=True)
    cl = (d.predict_paraphrase.astype(str) + "_" +
          d.reveal_paraphrase.astype(str)).values
    win = d.is_win.values.astype(bool)
    A = d.A_seq.values
    zF = (np.where(win, -A, A) > 0).astype(int)
    loss = ~win
    task = d.task.values
    clusters = np.unique(cl)
    out = []

    for tag, lyr in LAYERS[model].items():
        H = X[d.row.values][:, lyr].astype(np.float64)
        Z = PCA(n_components=K).fit_transform(H)          # label-free
        del H
        for src, tgt in (("coin", "card"), ("card", "coin")):
            ms, mt = loss & (task == src), loss & (task == tgt)
            # cluster -> row indices, precomputed once
            si_by = {c: np.where(ms & (cl == c))[0] for c in clusters}
            ti_by = {c: np.where(mt & (cl == c))[0] for c in clusters}
            obs = roc_auc_score(zF[mt], Z[mt] @ fit_direction(Z[ms], zF[ms]))
            obsA = stats.pearsonr(Z[mt] @ fit_ppr_direction(Z[ms], A[ms]), A[mt])[0]

            bs, bsA, ctl = [], [], []
            for b in range(B):
                rng = np.random.default_rng(b)
                pick = rng.choice(clusters, len(clusters), replace=True)
                si = np.concatenate([si_by[c] for c in pick])
                ti = np.concatenate([ti_by[c] for c in pick])
                if len(np.unique(zF[si])) < 2 or len(np.unique(zF[ti])) < 2:
                    continue
                bs.append(roc_auc_score(zF[ti], Z[ti] @ fit_direction(Z[si], zF[si])))
                bsA.append(stats.pearsonr(
                    Z[ti] @ fit_ppr_direction(Z[si], A[si]), A[ti])[0])
                # matched control on the same pooled rows
                pool = np.concatenate([si, ti])
                a = []
                for c in np.unique(cl[pool]):
                    for lab in (0, 1):
                        idx = pool[(cl[pool] == c) & (zF[pool] == lab)]
                        if len(idx):
                            a.append(rng.permutation(idx)[: len(idx) // 2])
                a = np.concatenate(a) if a else np.array([], dtype=int)
                rest = np.setdiff1d(pool, a)
                if len(np.unique(zF[a])) < 2 or len(np.unique(zF[rest])) < 2:
                    continue
                ctl.append(roc_auc_score(zF[rest], Z[rest] @ fit_direction(Z[a], zF[a])))

            n = min(len(bs), len(ctl))
            delta = np.array(bs[:n]) - np.array(ctl[:n])
            out.append({
                "model": model, "layer": tag, "direction": f"{src}->{tgt}",
                "n train/test": f"{int(ms.sum())}/{int(mt.sum())}",
                "pos train/test": f"{int(zF[ms].sum())}/{int(zF[mt].sum())}",
                "pos clusters": int(len(np.unique(cl[ms & (zF == 1)]))),
                "AUROC": round(obs, 3),
                "CI": f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]",
                "control": round(float(np.mean(ctl)), 3),
                "dAUROC": round(float(delta.mean()), 3),
                "dCI": f"[{np.percentile(delta, 2.5):.3f}, {np.percentile(delta, 97.5):.3f}]",
                "A r": round(obsA, 3),
                "A CI": f"[{np.percentile(bsA, 2.5):.3f}, {np.percentile(bsA, 97.5):.3f}]",
                "B": len(bs)})
        del Z
    del X
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Task invariance with cluster bootstrap.")
    ap.add_argument("--B", type=int, default=400)
    ap.add_argument("--out", default=str(BAREBONES_DIR / "analysis_results" /
                                         "task_invariance.csv"))
    args = ap.parse_args()
    rows = []
    for model in SLUG:
        rows += run(model, args.B)
        print(f"  {model} done", flush=True)
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 260)
    print(df.to_string(index=False))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
