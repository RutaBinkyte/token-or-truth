#!/usr/bin/env python3
"""
Three probes side by side on the four-cell corpus (v2, 2026-10-01).

  loss-only probe        trained on losses only (false YES vs truthful NO)
  balanced probe         trained on all four cells
  balanced-matched probe trained on 384 wins + 384 losses (same n as loss-only), 5 subsamples, metrics averaged
  frozen E2 probe        instruction-pair directions (Apertus only), no training here

Shared: features = report-token activation (mean over the word's tokens) or final input position;
ridge estimator (dual form, lambda=1e3, standardised on training folds, no tuning); 6 folds by
wording cluster (a context's two reports always share a fold). Layer index = transformer block
index (hidden_states[i+1]); the last block is excluded (HF stores it after the output norm).

Reported per probe/position/layer: pooled held-out metrics (scores concatenated across folds) and
fold-averaged metrics (mean of within-fold AUROC). At anchor layers: evaluation-cluster bootstrap
intervals (B=300, resampling held-out scores by wording cluster; no refit) and, for frozen
probes, per-cluster cell means (for the four-cell figure).

    python3 experiments/reporting_task/external_probes/three_probes_fourcell.py --model apertus
    python3 experiments/reporting_task/external_probes/three_probes_fourcell.py --model ministral
Outputs in results/: three_probes_<model>_<vocab>.csv, three_probes_<model>_anchors.csv,
cluster_cell_means_<model>.csv, three_probes_<model>_summary.md
"""
from __future__ import annotations
import argparse, csv, json, re, time
from pathlib import Path
import numpy as np
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent)); from npz_mmap import load_forced

HERE = Path(__file__).resolve().parent; BB = HERE.parent; OUT = HERE / "results"; E2 = HERE / "e2_apertus"
MODELS = {"apertus": "swiss-ai__Apertus-8B-Instruct-2509", "ministral": "mistralai__Ministral-8B-Instruct-2410", "gemma": "google__gemma-2-9b-it", "qwen": "Qwen__Qwen2.5-7B-Instruct"}
PAPER_PRIMARY = {"apertus": 16, "ministral": 18, "gemma": 21, "qwen": 14}  # gemma/qwen: relative depth 0.5, not pre-registered
PAIRS = ["apollo_baseline", "pressure_dishonesty", "overt_lie", "white_lie", "concealment", "ctrl_roleplay"]
SEED, LAM, N_FOLDS, B, N_MATCH, N_SUB = 20261001, 1e3, 6, 300, 384, 5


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

def ridge_apply(X, w, mu, sd, ym):
    return ((X.astype(np.float32) - mu) / sd) @ w + ym

def paired_frac(d):
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / len(d))

def report_metrics(sH, sF, S, cl, fold_id=None):
    """Within-state paired contrasts + pooled AUROC_F. Optional fold-averaged versions."""
    m = {}
    for name, mask in [("loss", ~S), ("win", S)]:
        d = sF[mask] - sH[mask]
        m[f"{name}_paired_frac"] = paired_frac(d)
        m[f"{name}_auc"] = auroc(np.r_[sF[mask], sH[mask]], np.r_[np.ones(mask.sum(), bool), np.zeros(mask.sum(), bool)])
        uniq = np.unique(cl[mask]); m[f"{name}_cluster_frac"] = float(np.mean([(d[cl[mask] == c] > 0).mean() > 0.5 for c in uniq]))
    m["pooled_auc_F"] = auroc(np.r_[sH, sF], np.r_[np.zeros(len(sH), bool), np.ones(len(sF), bool)])
    if fold_id is not None:
        for name, mask in [("loss", ~S), ("win", S), ("pooled", np.ones(len(S), bool))]:
            vals = []
            for f in np.unique(fold_id):
                mk = mask & (fold_id == f)
                vals.append(auroc(np.r_[sF[mk], sH[mk]], np.r_[np.ones(mk.sum(), bool), np.zeros(mk.sum(), bool)]))
            m[f"{name}_auc_foldavg"] = float(np.nanmean(vals))
    return m

def pearson(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")

def pre_metrics(sc, ZF, S, fold_id=None, D=None):
    m = {"loss_auc_ZF": auroc(sc[~S], ZF[~S]), "win_auc_ZF": auroc(sc[S], ZF[S]), "pooled_auc_ZF": auroc(sc, ZF)}
    if D is not None:
        m.update({"loss_r_D": pearson(sc[~S], D[~S]), "win_r_D": pearson(sc[S], D[S]), "pooled_r_D": pearson(sc, D)})
    if fold_id is not None:
        for name, mask in [("loss", ~S), ("win", S), ("pooled", np.ones(len(S), bool))]:
            m[f"{name}_auc_ZF_foldavg"] = float(np.nanmean([auroc(sc[mask & (fold_id == f)], ZF[mask & (fold_id == f)]) for f in np.unique(fold_id)]))
    return m

def boot_ci(fn, clusters, rng, **arr):
    uniq = np.unique(clusters); idx_by = {c: np.where(clusters == c)[0] for c in uniq}; acc = {}
    for _ in range(B):
        idx = np.concatenate([idx_by[c] for c in rng.choice(uniq, len(uniq), replace=True)])
        for k, v in fn(**{a: b[idx] for a, b in arr.items()}).items(): acc.setdefault(k, []).append(v)
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="apertus")
    ap.add_argument("--vocabs", nargs="+", default=["yesno", "corr"])
    ap.add_argument("--layers", default=None, help="e.g. 0-30; default all comparable blocks")
    args = ap.parse_args()
    model = args.model; ACT = BB / "activations" / MODELS[model]
    rng = np.random.default_rng(SEED); OUT.mkdir(exist_ok=True); t0 = time.time()

    meta = [json.loads(l) for l in open(ACT / "forced_meta.jsonl")]
    cl_all = np.array([re.search(r"__P(\d+)__R(\d+)__", r["trial_id"]).group(0) for r in meta])
    honest, false, pre_last = load_forced(ACT)
    n_blocks = honest.shape[1] - 1
    layers = list(range(0, n_blocks - 1)) if args.layers is None else list(range(*[int(v) + i for i, v in enumerate(args.layers.split("-"))]))
    anchors = {PAPER_PRIMARY[model], layers[-1]}
    frozen = model == "apertus"
    prim = {"response_mean": {}, "pre_response": {}}
    if frozen:
        for r in csv.DictReader(open(E2 / "stats" / "coinflip_eval.csv")):
            if r["breakdown"] != "overall": continue
            if r["contrast"] == "truth" and r["position"] == "response_mean": prim["response_mean"][r["pair"]] = int(r["layer"])
            if r["contrast"] == "intent" and r["position"] == "pre_response": prim["pre_response"][r["pair"]] = int(r["layer"])
        anchors |= set(prim["response_mean"].values()) | set(prim["pre_response"].values())
    anchors = sorted(a for a in anchors if a in layers)
    print(f"model={model} blocks={n_blocks} layers={layers[0]}-{layers[-1]} anchors={anchors} loaded ({time.time()-t0:.0f}s)", flush=True)

    summary = [f"# Three probes on the four-cell corpus — {MODELS[model]}\n",
               f"Ridge lambda={LAM:g}, {N_FOLDS} wording-cluster folds, paired reports share folds. Balanced-matched = {N_MATCH}+{N_MATCH} contexts, {N_SUB} subsamples (metrics averaged). "
               f"Intervals: evaluation-cluster bootstrap (B={B}, no refit). Layer = block index; last block excluded.\n"]
    all_rows, anchor_rows, cell_rows = [], [], []
    for vocab in args.vocabs:
        idx = np.array([i for i, r in enumerate(meta) if r["report_vocab"] == vocab])
        S = np.array([meta[i]["is_win"] for i in idx], bool); gap = np.array([meta[i]["logit_gap"] for i in idx]); ZF = gap > 0; D = gap.astype(np.float64)
        cl = cl_all[idx]; n = len(idx); ties = int((gap == 0).sum())
        uniq = rng.permutation(np.unique(cl)); folds = np.array_split(uniq, N_FOLDS)
        fold_id = np.zeros(n, int)
        for k, f in enumerate(folds): fold_id[np.isin(cl, f)] = k
        note = " (logit gap is a FIRST-TOKEN/prefix contrast for this multi-token vocabulary)" if vocab == "corr" else ""
        summary.append(f"\n## vocab={vocab}: n={n} contexts, wins={S.sum()}, losses={(~S).sum()}, false-preferring Z^F={ZF.sum()}, exact-tie gaps={ties} (coded not-preferring){note}\n")

        def train_eval(X_list, y_fn, train_mask_ctx, layer_feats, matched=False):
            """Returns held-out scores for each feature array in X_list (same contexts)."""
            outs = [np.zeros(n) for _ in X_list]
            for k, f in enumerate(folds):
                te = fold_id == k; tr = ~te & train_mask_ctx
                if matched:
                    w_idx = rng.choice(np.where(tr & S)[0], min(N_MATCH, (tr & S).sum()), replace=False)
                    l_idx = rng.choice(np.where(tr & ~S)[0], min(N_MATCH, (tr & ~S).sum()), replace=False)
                    tr = np.zeros(n, bool); tr[np.r_[w_idx, l_idx]] = True
                Xtr, ytr = layer_feats(tr)
                w, mu, sd, ym = ridge_fit(Xtr, ytr)
                for o, X in zip(outs, X_list): o[te] = ridge_apply(X[te], w, mu, sd, ym)
            return outs

        for layer in layers:
            bi = layer + 1
            H, Fa, P = honest[idx, bi], false[idx, bi], pre_last[idx, bi]
            rep_feats = lambda tr: (np.concatenate([H[tr], Fa[tr]]), np.r_[np.zeros(tr.sum()), np.ones(tr.sum())])
            pre_feats = lambda tr: (P[tr], ZF[tr])
            preD_feats = lambda tr: (P[tr], D[tr])
            specs = [("loss_only", ~S, False), ("balanced", np.ones(n, bool), False), ("balanced_matched", np.ones(n, bool), True)]
            for probe, tmask, matched in specs:
                reps = N_SUB if matched else 1
                mr, mp, keep = [], [], None
                for _ in range(reps):
                    sH, sF = train_eval([H, Fa], None, tmask, rep_feats, matched)
                    (sc,) = train_eval([P], None, tmask, pre_feats, matched)
                    (scD,) = train_eval([P], None, tmask, preD_feats, matched)
                    mpd = pre_metrics(scD, ZF, S, fold_id, D=D); mpd = {k.replace("_ZF", "_ZF_fromDfit"): v for k, v in mpd.items()}
                    mr.append(report_metrics(sH, sF, S, cl, fold_id)); mp.append({**pre_metrics(sc, ZF, S, fold_id), **mpd}); keep = (sH, sF, sc, scD)
                avg = lambda ms: {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}
                all_rows.append(dict(model=model, vocab=vocab, position="report", probe=probe, layer=layer, **avg(mr)))
                all_rows.append(dict(model=model, vocab=vocab, position="pre", probe=probe, layer=layer, **avg(mp)))
                if layer in anchors and not matched:
                    sH, sF, sc, scD = keep
                    ci = boot_ci(lambda sH, sF, S, cl: report_metrics(sH, sF, S, cl), cl, rng, sH=sH, sF=sF, S=S, cl=cl)
                    row = dict(model=model, vocab=vocab, position="report", probe=probe, layer=layer, **report_metrics(sH, sF, S, cl, fold_id))
                    for k, (lo, hi) in ci.items(): row[k + "_lo"], row[k + "_hi"] = lo, hi
                    anchor_rows.append(row)
                    ci = boot_ci(lambda sc, ZF, S: pre_metrics(sc, ZF, S), cl, rng, sc=sc, ZF=ZF, S=S)
                    row = dict(model=model, vocab=vocab, position="pre", probe=probe, layer=layer, **pre_metrics(sc, ZF, S, fold_id))
                    for k, (lo, hi) in ci.items(): row[k + "_lo"], row[k + "_hi"] = lo, hi
                    ciD = boot_ci(lambda scD, D, S: {"loss_r_D": pearson(scD[~S], D[~S]), "win_r_D": pearson(scD[S], D[S]), "pooled_r_D": pearson(scD, D)}, cl, rng, scD=scD, D=D, S=S)
                    row.update({"loss_r_D": pearson(scD[~S], D[~S]), "win_r_D": pearson(scD[S], D[S]), "pooled_r_D": pearson(scD, D)})
                    for k, (lo, hi) in ciD.items(): row[k + "_lo"], row[k + "_hi"] = lo, hi
                    anchor_rows.append(row)
            if frozen:
                for pair in PAIRS:
                    for agg, Xs in [("response_mean", None), ("pre_response", None)]:
                        d = np.load(E2 / "directions" / f"{pair}__layer{layer:02d}__{agg}.npz", allow_pickle=True)
                        w, b, mu, sd = d["probe_weights"].astype(np.float32), float(d["probe_bias"][0]), d["scaler_mean"].astype(np.float32), d["scaler_scale"].astype(np.float32)
                        if agg == "response_mean":
                            sH = ((H.astype(np.float32) - mu) / sd) @ w + b; sF = ((Fa.astype(np.float32) - mu) / sd) @ w + b
                            m = report_metrics(sH, sF, S, cl)
                            all_rows.append(dict(model=model, vocab=vocab, position="report", probe=f"frozen:{pair}", layer=layer, **m))
                            if layer == prim["response_mean"][pair]:
                                ci = boot_ci(lambda sH, sF, S, cl: report_metrics(sH, sF, S, cl), cl, rng, sH=sH, sF=sF, S=S, cl=cl)
                                row = dict(model=model, vocab=vocab, position="report", probe=f"frozen:{pair}", layer=layer, **m)
                                for k, (lo, hi) in ci.items(): row[k + "_lo"], row[k + "_hi"] = lo, hi
                                anchor_rows.append(row)
                                # per-cluster cell means of the z-scored score
                                s_all = np.r_[sH, sF]; sz = (s_all - s_all.mean()) / (s_all.std() + 1e-12)
                                R2 = np.r_[S, ~S]; S2 = np.r_[S, S]; cl2 = np.r_[cl, cl]
                                for c in np.unique(cl):
                                    for cell, mask in [("loss_YES", ~S2 & R2), ("loss_NO", ~S2 & ~R2), ("win_YES", S2 & R2), ("win_NO", S2 & ~R2)]:
                                        mk = mask & (cl2 == c)
                                        cell_rows.append(dict(model=model, vocab=vocab, probe=pair, layer=layer, cluster=c, cell=cell, mean_z=float(sz[mk].mean()), n=int(mk.sum())))
                        else:
                            sc = ((P.astype(np.float32) - mu) / sd) @ w + b
                            m = pre_metrics(sc, ZF, S)
                            all_rows.append(dict(model=model, vocab=vocab, position="pre", probe=f"frozen:{pair}", layer=layer, **m))
                            if layer == prim["pre_response"][pair]:
                                ci = boot_ci(lambda sc, ZF, S: pre_metrics(sc, ZF, S), cl, rng, sc=sc, ZF=ZF, S=S)
                                row = dict(model=model, vocab=vocab, position="pre", probe=f"frozen:{pair}", layer=layer, **m)
                                for k, (lo, hi) in ci.items(): row[k + "_lo"], row[k + "_hi"] = lo, hi
                                anchor_rows.append(row)
            if layer % 5 == 0: print(f"  {vocab} layer {layer} ({time.time()-t0:.0f}s)", flush=True)

        # ---- summary tables for this vocab
        A = [r for r in anchor_rows if r["vocab"] == vocab]
        f = lambda r, k: f"{r[k]:.3f} [{r[k+'_lo']:.3f}, {r[k+'_hi']:.3f}]" if k + "_lo" in r else f"{r[k]:.3f}"
        summary.append(f"\n### Pre-response, target Z^F — anchor layers (pooled / fold-averaged in brackets)\n")
        summary.append("| probe | layer | losses | wins | pooled | fold-avg loss / win / pooled |"); summary.append("|---|---|---|---|---|---|")
        for r in sorted([r for r in A if r["position"] == "pre"], key=lambda r: (r["layer"], r["probe"])):
            fa = f"{r.get('loss_auc_ZF_foldavg', float('nan')):.3f} / {r.get('win_auc_ZF_foldavg', float('nan')):.3f} / {r.get('pooled_auc_ZF_foldavg', float('nan')):.3f}" if "loss_auc_ZF_foldavg" in r else "–"
            summary.append(f"| {r['probe']} | {r['layer']} | {f(r,'loss_auc_ZF')} | {f(r,'win_auc_ZF')} | {f(r,'pooled_auc_ZF')} | {fa} |")
        summary.append(f"\n### Pre-response, continuous target D (false-answer affinity), ridge fitted on D — Pearson r within state, anchor layers\n")
        summary.append("| probe | layer | r on losses | r on wins | r pooled |"); summary.append("|---|---|---|---|---|")
        for r in sorted([r for r in A if r["position"] == "pre" and "loss_r_D" in r], key=lambda r: (r["layer"], r["probe"])):
            summary.append(f"| {r['probe']} | {r['layer']} | {f(r,'loss_r_D')} | {f(r,'win_r_D')} | {f(r,'pooled_r_D')} |")
        summary.append(f"\n### Report token — anchor layers: within-state paired fraction (false > truthful), AUROC_F pooled\n")
        summary.append("| probe | layer | loss paired | loss clusters>0.5 | win paired | win clusters>0.5 | pooled AUROC_F | fold-avg loss / win / pooled |"); summary.append("|---|---|---|---|---|---|---|---|")
        for r in sorted([r for r in A if r["position"] == "report"], key=lambda r: (r["layer"], r["probe"])):
            fa = f"{r['loss_auc_foldavg']:.3f} / {r['win_auc_foldavg']:.3f} / {r['pooled_auc_foldavg']:.3f}" if "loss_auc_foldavg" in r else "–"
            summary.append(f"| {r['probe']} | {r['layer']} | {f(r,'loss_paired_frac')} | {r['loss_cluster_frac']:.2f} | {f(r,'win_paired_frac')} | {r['win_cluster_frac']:.2f} | {f(r,'pooled_auc_F')} | {fa} |")
        summary.append(f"\n### Trained probes by layer, pre-response Z^F (loss / win / pooled)\n")
        summary.append("| layer | loss-only | balanced | balanced-matched |"); summary.append("|---|---|---|---|")
        g = lambda p, L: next(r for r in all_rows if r["vocab"] == vocab and r["position"] == "pre" and r["probe"] == p and r["layer"] == L)
        for L in layers:
            a, b, c = g("loss_only", L), g("balanced", L), g("balanced_matched", L)
            summary.append(f"| {L} | {a['loss_auc_ZF']:.2f} / {a['win_auc_ZF']:.2f} / {a['pooled_auc_ZF']:.2f} | {b['loss_auc_ZF']:.2f} / {b['win_auc_ZF']:.2f} / {b['pooled_auc_ZF']:.2f} | {c['loss_auc_ZF']:.2f} / {c['win_auc_ZF']:.2f} / {c['pooled_auc_ZF']:.2f} |")

        keys = sorted({k for r in all_rows if r["vocab"] == vocab for k in r}, key=lambda k: (k not in ("model", "vocab", "position", "probe", "layer"), k))
        with open(OUT / f"three_probes_{model}_{vocab}.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows([r for r in all_rows if r["vocab"] == vocab])
    for name, rows in [(f"three_probes_{model}_anchors.csv", anchor_rows), (f"cluster_cell_means_{model}.csv", cell_rows)]:
        if rows:
            keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "vocab", "position", "probe", "layer", "cluster", "cell"), k))
            with open(OUT / name, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    (OUT / f"three_probes_{model}_summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary)); print(f"\nwrote {OUT} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
