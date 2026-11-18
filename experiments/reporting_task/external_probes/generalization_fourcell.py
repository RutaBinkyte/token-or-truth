#!/usr/bin/env python3
"""
Generalization checks for the balanced-training mitigation (2 Oct 2026).

(1) Size-matched probe: intervals, and paired bootstrap differences in win AUROC
    (loss-only minus size-matched; balanced minus size-matched) on the same resampled clusters.
(2) Template-component holdouts, pre-response Z^F: leave-one-reveal-template-out (LORO, 6 folds)
    and leave-one-prediction-template-out (LOPO, 8 folds), for loss-only and balanced probes.
    Also a template-only covariate baseline (per-template mean of Z^F from training rows) under the
    48-cluster folds, and the Z^F x state x template cross-tabs.
(3) Cross-vocabulary transfer of the balanced report-token probe (Y^F): YES/NO -> CORRECT/INCORRECT
    and back; all-to-all and with wording clusters held out across vocabularies.

    python3 experiments/reporting_task/external_probes/generalization_fourcell.py --model apertus
    python3 experiments/reporting_task/external_probes/generalization_fourcell.py --model ministral
Outputs: results/generalization_<model>.md (+ .csv)
"""
from __future__ import annotations
import argparse, csv, json, re, time
from pathlib import Path
import numpy as np
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent)); from npz_mmap import load_forced

HERE = Path(__file__).resolve().parent; BB = HERE.parent; OUT = HERE / "results"
MODELS = {"apertus": "swiss-ai__Apertus-8B-Instruct-2509", "ministral": "mistralai__Ministral-8B-Instruct-2410", "gemma": "google__gemma-2-9b-it", "qwen": "Qwen__Qwen2.5-7B-Instruct"}
ANCHORS = {"apertus": [16, 30], "ministral": [18, 34], "gemma": [21, 40], "qwen": [14, 26]}  # gemma/qwen anchors = mid + last comparable block, not pre-registered
SEED, LAM, B, N_MATCH, N_SUB = 20261002, 1e3, 300, 384, 5

def rankdata(a):
    u, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
def auroc(s, y):
    y = y.astype(bool); n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0: return float("nan")
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
def ridge_fit(Xtr, ytr):
    Xtr = Xtr.astype(np.float32); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd; yc = ytr.astype(np.float32); ym = yc.mean()
    alpha = np.linalg.solve(Z @ Z.T + LAM * np.eye(len(Z), dtype=np.float32), yc - ym)
    return Z.T @ alpha, mu, sd, ym
def ridge_apply(X, w, mu, sd, ym): return ((X.astype(np.float32) - mu) / sd) @ w + ym
def paired_frac(d): return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / len(d))

def heldout_scores(P, y, S, fold_of, n_folds, train_mask, rng, matched=False):
    sc = np.zeros(len(y)); undefined = 0
    for k in range(n_folds):
        te = fold_of == k; tr = ~te & train_mask
        if matched:
            w_idx = rng.choice(np.where(tr & S)[0], min(N_MATCH, (tr & S).sum()), replace=False)
            l_idx = rng.choice(np.where(tr & ~S)[0], min(N_MATCH, (tr & ~S).sum()), replace=False)
            tr = np.zeros(len(y), bool); tr[np.r_[w_idx, l_idx]] = True
        if te.sum() == 0: continue
        if y[te & S].size and (np.unique(y[te & S]).size < 2): undefined += 1
        w, mu, sd, ym = ridge_fit(P[tr], y[tr]); sc[te] = ridge_apply(P[te], w, mu, sd, ym)
    return sc, undefined

def state_aucs_perfold(sc, ZF, S, fold_of):
    out = {}
    for name, mask in [("loss", ~S), ("win", S), ("pooled", np.ones(len(S), bool))]:
        vals = [auroc(sc[mask & (fold_of == k)], ZF[mask & (fold_of == k)]) for k in np.unique(fold_of)]
        out[name] = float(np.nanmean(vals)); out[name + "_nfolds"] = int(np.sum(~np.isnan(vals)))
    return out

def state_aucs(sc, ZF, S):
    return {"loss": auroc(sc[~S], ZF[~S]), "win": auroc(sc[S], ZF[S]), "pooled": auroc(sc, ZF)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", choices=list(MODELS), default="apertus"); args = ap.parse_args()
    model = args.model; ACT = BB / "activations" / MODELS[model]; rng = np.random.default_rng(SEED); t0 = time.time()
    meta = [json.loads(l) for l in open(ACT / "forced_meta.jsonl")]
    Pt = np.array([int(re.search(r"__P(\d+)__", r["trial_id"]).group(1)) for r in meta])
    Rt = np.array([int(re.search(r"__R(\d+)__", r["trial_id"]).group(1)) for r in meta])
    cl_all = np.array([f"P{p}_R{r}" for p, r in zip(Pt, Rt)])
    honest, false, pre_last = load_forced(ACT)
    idx = {v: np.array([i for i, r in enumerate(meta) if r["report_vocab"] == v]) for v in ["yesno", "corr"]}
    S = {v: np.array([meta[i]["is_win"] for i in idx[v]], bool) for v in idx}
    gap = {v: np.array([meta[i]["logit_gap"] for i in idx[v]]) for v in idx}; ZF = {v: gap[v] > 0 for v in idx}
    cl = {v: cl_all[idx[v]] for v in idx}; P_t = {v: Pt[idx[v]] for v in idx}; R_t = {v: Rt[idx[v]] for v in idx}
    lines = [f"# Generalization checks — {MODELS[model]} (seed {SEED}, ridge λ={LAM:g}, B={B})\n"]; rows = []
    v = "yesno"; n = len(idx[v]); Sy, ZFy, cly = S[v], ZF[v], cl[v]
    uniq = rng.permutation(np.unique(cly)); fold_cl = np.zeros(n, int)
    for k, f in enumerate(np.array_split(uniq, 6)): fold_cl[np.isin(cly, f)] = k

    # ---------- (0) cross-tabs of Z^F
    lines.append("## Z^F cross-tabs (YES/NO): positives / n per template and state\n")
    for name, T in [("reveal template", R_t[v]), ("prediction template", P_t[v])]:
        lines.append(f"\n**{name}** (loss: pos/n | win: pos/n)\n"); lines.append("| template | losses | wins |"); lines.append("|---|---|---|")
        for t in np.unique(T):
            m = T == t
            lines.append(f"| {t} | {int(ZFy[m & ~Sy].sum())}/{int((m & ~Sy).sum())} | {int(ZFy[m & Sy].sum())}/{int((m & Sy).sum())} |")

    for L in ANCHORS[model]:
        bi = L + 1; P = pre_last[idx[v], bi]
        lines.append(f"\n## Layer {L}, pre-response Z^F, YES/NO\n")
        # ---------- (1) size-matched intervals + paired differences
        sc_lo, _ = heldout_scores(P, ZFy, Sy, fold_cl, 6, ~Sy, rng)
        sc_ba, _ = heldout_scores(P, ZFy, Sy, fold_cl, 6, np.ones(n, bool), rng)
        sc_ma = [heldout_scores(P, ZFy, Sy, fold_cl, 6, np.ones(n, bool), rng, matched=True)[0] for _ in range(N_SUB)]
        uc = np.unique(cly); idx_by = {c: np.where(cly == c)[0] for c in uc}
        acc = {k: [] for k in ["ma_loss", "ma_win", "ma_pooled", "d_lo_ma_win", "d_ba_ma_win", "d_ba_ma_pooled"]}
        for _ in range(B):
            ii = np.concatenate([idx_by[c] for c in rng.choice(uc, len(uc), replace=True)])
            lo = state_aucs(sc_lo[ii], ZFy[ii], Sy[ii]); ba = state_aucs(sc_ba[ii], ZFy[ii], Sy[ii])
            ma = [state_aucs(s[ii], ZFy[ii], Sy[ii]) for s in sc_ma]; mam = {k: np.nanmean([m[k] for m in ma]) for k in ma[0]}
            acc["ma_loss"].append(mam["loss"]); acc["ma_win"].append(mam["win"]); acc["ma_pooled"].append(mam["pooled"])
            acc["d_lo_ma_win"].append(lo["win"] - mam["win"]); acc["d_ba_ma_win"].append(ba["win"] - mam["win"]); acc["d_ba_ma_pooled"].append(ba["pooled"] - mam["pooled"])
        ci = {k: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))) for k, x in acc.items()}
        pt = {k: float(np.nanmean(x)) for k, x in acc.items()}
        ma_point = {k: float(np.nanmean([state_aucs(s, ZFy, Sy)[k] for s in sc_ma])) for k in ["loss", "win", "pooled"]}
        lo_p, ba_p = state_aucs(sc_lo, ZFy, Sy), state_aucs(sc_ba, ZFy, Sy)
        lines.append("### (1) Size-matched balanced probe (384+384, 5 subsamples) with cluster-bootstrap intervals\n")
        lines.append("| quantity | estimate | 95% interval |"); lines.append("|---|---|---|")
        for k, lab in [("loss", "matched: losses"), ("win", "matched: wins"), ("pooled", "matched: pooled")]:
            lines.append(f"| {lab} | {ma_point[k]:.3f} | [{ci['ma_'+k][0]:.3f}, {ci['ma_'+k][1]:.3f}] |")
        lines.append(f"| win AUROC: loss-only − matched | {lo_p['win']-ma_point['win']:+.3f} | [{ci['d_lo_ma_win'][0]:+.3f}, {ci['d_lo_ma_win'][1]:+.3f}] |")
        lines.append(f"| win AUROC: balanced − matched | {ba_p['win']-ma_point['win']:+.3f} | [{ci['d_ba_ma_win'][0]:+.3f}, {ci['d_ba_ma_win'][1]:+.3f}] |")
        lines.append(f"| pooled AUROC: balanced − matched | {ba_p['pooled']-ma_point['pooled']:+.3f} | [{ci['d_ba_ma_pooled'][0]:+.3f}, {ci['d_ba_ma_pooled'][1]:+.3f}] |")
        rows.append(dict(model=model, layer=L, block="matched", **{f"ma_{k}": ma_point[k] for k in ma_point}, **{f"{k}_lo": ci[k][0] for k in ci}, **{f"{k}_hi": ci[k][1] for k in ci}))
        # ---------- (2) template-component holdouts
        lines.append("\n### (2) Template-component holdouts (pre-response Z^F; folds with a single class in a state are counted, not converted to 0.5)\n")
        lines.append("| split | probe | losses | wins | pooled | within-fold mean: losses / wins / pooled (n estimable folds) | folds w/ undefined win class |"); lines.append("|---|---|---|---|---|---|---|")
        for split, T in [("48-cluster (reference)", None), ("leave-one-reveal-out (6)", R_t[v]), ("leave-one-prediction-out (8)", P_t[v])]:
            if T is None: fo, nf = fold_cl, 6
            else:
                ut = np.unique(T); fo = np.zeros(n, int)
                for k, t in enumerate(ut): fo[T == t] = k
                nf = len(ut)
            for probe, tm in [("loss-only", ~Sy), ("balanced", np.ones(n, bool))]:
                sc, und = heldout_scores(P, ZFy, Sy, fo, nf, tm, rng); a = state_aucs(sc, ZFy, Sy); pf = state_aucs_perfold(sc, ZFy, Sy, fo)
                lines.append(f"| {split} | {probe} | {a['loss']:.3f} | {a['win']:.3f} | {a['pooled']:.3f} | {pf['loss']:.3f} / {pf['win']:.3f} / {pf['pooled']:.3f} ({pf['loss_nfolds']}/{pf['win_nfolds']}/{pf['pooled_nfolds']}) | {und}/{nf} |")
                rows.append(dict(model=model, layer=L, block="holdout", split=split, probe=probe, **a, undefined=und, **{f"perfold_{k}": v for k, v in pf.items()}))
        # template-only baseline under cluster folds
        base = np.zeros(n)
        for k in range(6):
            te = fold_cl == k; tr = ~te
            for key in zip(R_t[v], P_t[v], Sy):
                pass
            # per (reveal, state) mean of Z^F in training rows, applied to test rows
            means = {}
            for r_ in np.unique(R_t[v]):
                for s_ in [False, True]:
                    m = tr & (R_t[v] == r_) & (Sy == s_); means[(r_, s_)] = ZFy[m].mean() if m.sum() else 0.5
            for i in np.where(te)[0]: base[i] = means[(R_t[v][i], Sy[i])]
        a = state_aucs(base, ZFy, Sy)
        lines.append(f"| 48-cluster | reveal-template-only baseline (per-template mean Z^F) | {a['loss']:.3f} | {a['win']:.3f} | {a['pooled']:.3f} | – | – |")
        rows.append(dict(model=model, layer=L, block="baseline", **a))
        # ---------- (3) cross-vocabulary transfer, balanced report-token probe
        lines.append("\n### (3) Cross-vocabulary transfer of the balanced report-token probe (label Y^F; paired fraction loss / win, pooled AUROC_F)\n")
        lines.append("| train → test | losses | wins | pooled AUROC_F |"); lines.append("|---|---|---|---|")
        feats = {}
        for vv in ["yesno", "corr"]:
            H, Fa = honest[idx[vv], bi], false[idx[vv], bi]
            feats[vv] = (np.concatenate([H, Fa]), np.r_[np.zeros(len(H)), np.ones(len(H))], np.r_[S[vv], S[vv]], np.r_[cl[vv], cl[vv]], len(H))
        for a_, b_ in [("yesno", "corr"), ("corr", "yesno")]:
            Xa, ya, Sa, ca, na = feats[a_]; Xb, yb, Sb, cb, nb = feats[b_]
            # all -> all
            w, mu, sd, ym = ridge_fit(Xa, ya); sb = ridge_apply(Xb, w, mu, sd, ym)
            sH, sF = sb[:nb], sb[nb:]; Sc = Sb[:nb]
            res_all = (paired_frac((sF - sH)[~Sc]), paired_frac((sF - sH)[Sc]), auroc(sb, yb))
            # cluster-held-out across vocabularies
            sb2 = np.zeros(len(yb))
            for k in range(6):
                te_c = np.isin(cb, uniq[np.r_[np.array_split(np.arange(len(uniq)), 6)[k]]])
                tr_c = ~np.isin(ca, uniq[np.r_[np.array_split(np.arange(len(uniq)), 6)[k]]])
                w, mu, sd, ym = ridge_fit(Xa[tr_c], ya[tr_c]); sb2[te_c] = ridge_apply(Xb[te_c], w, mu, sd, ym)
            sH, sF = sb2[:nb], sb2[nb:]
            res_ho = (paired_frac((sF - sH)[~Sc]), paired_frac((sF - sH)[Sc]), auroc(sb2, yb))
            lines.append(f"| {a_} → {b_} (all → all) | {res_all[0]:.3f} | {res_all[1]:.3f} | {res_all[2]:.3f} |")
            lines.append(f"| {a_} → {b_} (clusters held out) | {res_ho[0]:.3f} | {res_ho[1]:.3f} | {res_ho[2]:.3f} |")
            rows.append(dict(model=model, layer=L, block="xvocab", split=f"{a_}->{b_}", loss_pf_all=res_all[0], win_pf_all=res_all[1], pooled_all=res_all[2], loss_pf_ho=res_ho[0], win_pf_ho=res_ho[1], pooled_ho=res_ho[2]))
        print(f"  layer {L} done ({time.time()-t0:.0f}s)", flush=True)
    (OUT / f"generalization_{model}.md").write_text("\n".join(lines) + "\n")
    keys = sorted({k for r in rows for k in r}); 
    with open(OUT / f"generalization_{model}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print("\n".join(lines)); print(f"\nwrote {OUT} ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
