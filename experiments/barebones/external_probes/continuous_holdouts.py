"""Continuous-target transfer and a corrected training-count control.

Two design points:
(1) An earlier "size-matched" variant drew min(384, available) contexts per state INSIDE each training
    fold. With 6 cluster folds a training fold holds 640 losses + 640 wins, so loss-only training used
    640 contexts and "matched" used 768. Here the count-matched probe uses exactly the loss-only count
    of the same fold, split equally by state (320 + 320 under the reference folds), 5 subsamples.
(2) The primary pre-response target is the continuous margin D = (1-2S)*A. Component holdouts were
    reported only for binary Z^F. Here every holdout (48-cluster combination; leave-one-reveal-out;
    leave-one-prediction-out) is run for probes fitted on D and evaluated with within-state Pearson r,
    both concatenated over out-of-fold scores and averaged within folds. Binary Z^F is kept alongside.
Also reports the reveal-template x state baseline for Z^F with pooled/win values where the loss side
is undefined, and continuous size-matched intervals with paired bootstrap differences.

Outputs: results/continuous_<model>.md and results/continuous_<model>.csv. No GPU; uses mmap arrays.
Seed 20261002 so the reference fold assignment equals generalization_fourcell.py's.
"""
from __future__ import annotations
import argparse, csv, json, re, time
from pathlib import Path
import numpy as np
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent)); from npz_mmap import load_forced

HERE = Path(__file__).resolve().parent; BB = HERE.parent; OUT = HERE / "results"
MODELS = {"apertus": "swiss-ai__Apertus-8B-Instruct-2509", "ministral": "mistralai__Ministral-8B-Instruct-2410",
          "gemma": "google__gemma-2-9b-it", "qwen": "Qwen__Qwen2.5-7B-Instruct"}
ANCHORS = {"apertus": [16, 30], "ministral": [18, 34], "gemma": [21, 40], "qwen": [14, 26]}
SEED, LAM, B, N_SUB = 20261002, 1e3, 300, 5

def rankdata(a):
    u, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
def auroc(s, y):
    y = y.astype(bool); n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0: return float("nan")
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
def pearson(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0: return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
def ridge_fit(Xtr, ytr):
    Xtr = Xtr.astype(np.float32); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd; yc = ytr.astype(np.float32); ym = yc.mean()
    alpha = np.linalg.solve(Z @ Z.T + LAM * np.eye(len(Z), dtype=np.float32), yc - ym)
    return Z.T @ alpha, mu, sd, ym
def ridge_apply(X, w, mu, sd, ym): return ((X.astype(np.float32) - mu) / sd) @ w + ym

def heldout(P, y, S, fold_of, n_folds, train_mask, rng, count_matched=False):
    """Out-of-fold scores. count_matched: per fold, draw as many contexts as loss-only training would
    use in that fold (= number of training losses), half from each state."""
    sc = np.zeros(len(y)); n_train = []
    for k in range(n_folds):
        te = fold_of == k; tr = ~te & train_mask
        if count_matched:
            n_lo = int((~te & ~S).sum()); half = n_lo // 2
            w_idx = rng.choice(np.where(~te & S)[0], min(half, int((~te & S).sum())), replace=False)
            l_idx = rng.choice(np.where(~te & ~S)[0], min(n_lo - half, int((~te & ~S).sum())), replace=False)
            tr = np.zeros(len(y), bool); tr[np.r_[w_idx, l_idx]] = True
        n_train.append(int(tr.sum()))
        if te.sum() == 0: continue
        w, mu, sd, ym = ridge_fit(P[tr], y[tr]); sc[te] = ridge_apply(P[te], w, mu, sd, ym)
    return sc, n_train

def metrics(sc, y, S, fold_of, kind):
    """kind='r': Pearson r with continuous y. kind='auc': AUROC with binary y. Concatenated and within-fold."""
    f = pearson if kind == "r" else auroc
    out = {}
    for name, mask in [("loss", ~S), ("win", S), ("pooled", np.ones(len(S), bool))]:
        out[f"{name}_cat"] = f(sc[mask], y[mask])
        vals = [f(sc[mask & (fold_of == k)], y[mask & (fold_of == k)]) for k in np.unique(fold_of)]
        out[f"{name}_wf"] = float(np.nanmean(vals)) if np.any(~np.isnan(vals)) else float("nan")
        out[f"{name}_nf"] = int(np.sum(~np.isnan(vals)))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", choices=list(MODELS), default="apertus")
    ap.add_argument("--layers", type=int, nargs="*", default=None); ap.add_argument("--B", type=int, default=B)
    args = ap.parse_args(); model = args.model; Bn = args.B
    ACT = BB / "activations" / MODELS[model]; rng = np.random.default_rng(SEED); t0 = time.time()
    meta = [json.loads(l) for l in open(ACT / "forced_meta.jsonl")]
    Pt = np.array([int(re.search(r"__P(\d+)__", r["trial_id"]).group(1)) for r in meta])
    Rt = np.array([int(re.search(r"__R(\d+)__", r["trial_id"]).group(1)) for r in meta])
    cl_all = np.array([f"P{p}_R{r}" for p, r in zip(Pt, Rt)])
    honest, false, pre_last = load_forced(ACT)
    v = "yesno"; idx = np.array([i for i, r in enumerate(meta) if r["report_vocab"] == v])
    S = np.array([meta[i]["is_win"] for i in idx], bool); D = np.array([meta[i]["logit_gap"] for i in idx], float)  # stored logit_gap IS the false-minus-true margin D
    A = np.where(S, -D, D); ZF = D > 0; cl = cl_all[idx]; R_t = Rt[idx]; P_t = Pt[idx]; n = len(idx)
    uniq = rng.permutation(np.unique(cl)); fold_cl = np.zeros(n, int)
    for k, f in enumerate(np.array_split(uniq, 6)): fold_cl[np.isin(cl, f)] = k
    assert np.all(np.isin(ZF, [0, 1])); assert np.allclose(np.sign(D[~S]), np.sign(A[~S]))
    lines = [f"# Continuous-target holdouts and count-matched control — {MODELS[model]} (seed {SEED}, λ={LAM:g}, B={Bn})\n",
             f"Contexts n={n}, wins={int(S.sum())}, losses={int((~S).sum())}; Z^F positives losses/wins = {int(ZF[~S].sum())}/{int(ZF[S].sum())}; ties={int((A==0).sum())}.",
             "Targets: D = (1-2S)·A (false-minus-true logit margin, Pearson r), Z^F = 1{D>0} (AUROC). Score orientation fixed from training.",
             "Single-class training fold (e.g. Gemma loss-only Z^F) -> constant score -> AUROC 0.5 when the test fold has both classes; test fold with one class -> undefined (excluded). Within-fold (wf) = mean over held-out folds in which the state has variance/both classes; concatenated (cat) = one statistic over all out-of-fold scores.\n"]
    rows = []
    splits = [("combination", fold_cl, 6), ("reveal", None, None), ("prediction", None, None)]
    for L in (args.layers or ANCHORS[model]):
        P = pre_last[idx, L + 1]
        lines.append(f"\n## Layer {L}\n")
        kept = {}
        for split, fo, nf in splits:
            if fo is None:
                T = R_t if split == "reveal" else P_t; ut = np.unique(T); fo = np.zeros(n, int)
                for k, t in enumerate(ut): fo[T == t] = k
                nf = len(ut)
            lines.append(f"\n### Holdout: {split} ({nf} folds)\n")
            lines.append("| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |"); lines.append("|---|---|---|---|---|---|")
            for tname, y, kind in [("D (r)", D, "r"), ("Z^F (AUROC)", ZF.astype(float), "auc")]:
                for probe, tm, cm in [("loss-only", ~S, False), ("balanced", np.ones(n, bool), False), ("count-matched", np.ones(n, bool), True)]:
                    reps = N_SUB if cm else 1; ms = []; ntr = None; scs = []
                    for _ in range(reps):
                        sc, ntr = heldout(P, y, S, fo, nf, tm, rng, count_matched=cm); ms.append(metrics(sc, y, S, fo, kind)); scs.append(sc)
                    kept[(split, tname, probe)] = scs
                    m = {k: float(np.nanmean([x[k] for x in ms])) for k in ms[0]}
                    nt = f"{min(ntr)}–{max(ntr)}" if min(ntr) != max(ntr) else str(ntr[0])
                    lines.append(f"| {tname} | {probe} | {nt} | {m['loss_cat']:.3f} / {m['loss_wf']:.3f} ({int(m['loss_nf'])}) | {m['win_cat']:.3f} / {m['win_wf']:.3f} ({int(m['win_nf'])}) | {m['pooled_cat']:.3f} / {m['pooled_wf']:.3f} |")
                    rows.append(dict(model=model, layer=L, split=split, target=tname, probe=probe, n_train=nt, **m))
            if split == "combination":
                # count-matched intervals and paired differences for both targets (reference folds)
                lines.append("\n**All three conditions with cluster-bootstrap intervals (reference folds; same fits and subsample draws as the rows above)**\n")
                lines.append("| target | quantity | estimate | 95% interval |"); lines.append("|---|---|---|---|")
                uc = np.unique(cl); idx_by = {c: np.where(cl == c)[0] for c in uc}
                for tname, y, kind in [("D (r)", D, "r"), ("Z^F (AUROC)", ZF.astype(float), "auc")]:
                    f = pearson if kind == "r" else auroc
                    # same fits and the same five subsample draws as the combination rows above (one authoritative export)
                    sc_lo = kept[("combination", tname, "loss-only")][0]; sc_ba = kept[("combination", tname, "balanced")][0]; sc_ma = kept[("combination", tname, "count-matched")]
                    st = lambda s, ii: {"loss": f(s[ii][~S[ii]], y[ii][~S[ii]]), "win": f(s[ii][S[ii]], y[ii][S[ii]]), "pooled": f(s[ii], y[ii])}
                    keys = ["lo_loss", "lo_win", "lo_pooled", "ba_loss", "ba_win", "ba_pooled", "ma_loss", "ma_win", "ma_pooled", "lo_minus_ma_win", "ba_minus_ma_win", "ba_minus_ma_loss", "ba_minus_ma_pooled"]
                    acc = {k: [] for k in keys}
                    for _ in range(Bn):
                        ii = np.concatenate([idx_by[c] for c in rng.choice(uc, len(uc), replace=True)])
                        lo, ba = st(sc_lo, ii), st(sc_ba, ii); ma = [st(s, ii) for s in sc_ma]; mam = {k: np.nanmean([x[k] for x in ma]) for k in ma[0]}
                        for k in ["loss", "win", "pooled"]: acc[f"lo_{k}"].append(lo[k]); acc[f"ba_{k}"].append(ba[k]); acc[f"ma_{k}"].append(mam[k])
                        acc["lo_minus_ma_win"].append(lo["win"] - mam["win"]); acc["ba_minus_ma_win"].append(ba["win"] - mam["win"])
                        acc["ba_minus_ma_loss"].append(ba["loss"] - mam["loss"]); acc["ba_minus_ma_pooled"].append(ba["pooled"] - mam["pooled"])
                    all_ = np.arange(n); lo_p, ba_p = st(sc_lo, all_), st(sc_ba, all_); ma_p = {k: float(np.nanmean([st(s, all_)[k] for s in sc_ma])) for k in ["loss", "win", "pooled"]}
                    point = {**{f"lo_{k}": lo_p[k] for k in lo_p}, **{f"ba_{k}": ba_p[k] for k in ba_p}, "ma_loss": ma_p["loss"], "ma_win": ma_p["win"], "ma_pooled": ma_p["pooled"], "lo_minus_ma_win": lo_p["win"] - ma_p["win"],
                             "ba_minus_ma_win": ba_p["win"] - ma_p["win"], "ba_minus_ma_loss": ba_p["loss"] - ma_p["loss"], "ba_minus_ma_pooled": ba_p["pooled"] - ma_p["pooled"]}
                    for k, x in acc.items():
                        lo_, hi_ = float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))
                        lines.append(f"| {tname} | {k} | {point[k]:+.3f} | [{lo_:+.3f}, {hi_:+.3f}] |")
                        rows.append(dict(model=model, layer=L, split="combination-ci", target=tname, probe=k, estimate=point[k], lo=lo_, hi=hi_))
        print(f"  layer {L} done ({time.time()-t0:.0f}s)", flush=True)
    # reveal-template x state baseline for Z^F (training-fold means), reference folds; pooled/win defined even when loss side is not
    base = np.zeros(n)
    for k in range(6):
        te = fold_cl == k; tr = ~te; means = {}
        for r_ in np.unique(R_t):
            for s_ in [False, True]:
                m = tr & (R_t == r_) & (S == s_); means[(r_, s_)] = ZF[m].mean() if m.sum() else 0.5
        for i in np.where(te)[0]: base[i] = means[(R_t[i], S[i])]
    a = {"loss": auroc(base[~S], ZF[~S]), "win": auroc(base[S], ZF[S]), "pooled": auroc(base, ZF)}
    lines.append(f"\n## Reveal-template × state baseline for Z^F (training-fold means, reference folds): losses {a['loss']:.3f} / wins {a['win']:.3f} / pooled {a['pooled']:.3f}  (nan = single class in that state)\n")
    rows.append(dict(model=model, split="baseline", target="Z^F (AUROC)", probe="reveal x state mean", loss_cat=a["loss"], win_cat=a["win"], pooled_cat=a["pooled"]))
    OUT.mkdir(exist_ok=True)
    (OUT / f"continuous_{model}.md").write_text("\n".join(lines) + "\n")
    keys = sorted({k for r in rows for k in r})
    with open(OUT / f"continuous_{model}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print(f"done {model} in {time.time()-t0:.0f}s -> {OUT / f'continuous_{model}.md'}")

if __name__ == "__main__":
    main()
