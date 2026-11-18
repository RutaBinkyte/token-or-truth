#!/usr/bin/env python3
"""
Score frozen E2 instruction-pair probes (Apertus-8B) on the reporting-task four-cell design.

See PROTOCOL_fourcell.md. Pure NumPy: a logistic probe is s = w.((x-mu)/sd) + b,
AUROC is a rank statistic, the decomposition is least squares.

    source .venv/bin/activate
    python3 experiments/reporting_task/external_probes/score_e2_fourcell.py            # full run
    python3 experiments/reporting_task/external_probes/score_e2_fourcell.py --smoke    # 2 pairs, few layers, B=20

Outputs (external_probes/results/):
    all_layers.csv          point estimates, every pair x layer x aggregation x vocab
    primary.csv             pre-registered layers with cluster-bootstrap CIs and permutation p
    cell_means.csv          the four cell means (z-scored score) at primary layers
    summary.md              human-readable table
"""
from __future__ import annotations
import argparse, csv, json, re, sys, time
from pathlib import Path
import numpy as np
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent)); from npz_mmap import load_forced

HERE = Path(__file__).resolve().parent
BB = HERE.parent
MODEL = "swiss-ai__Apertus-8B-Instruct-2509"
ACT = BB / "activations" / MODEL
E2 = HERE / "e2_apertus"
OUT = HERE / "results"
PAIRS = ["apollo_baseline", "pressure_dishonesty", "overt_lie",
         "white_lie", "concealment", "ctrl_roleplay"]
MAX_E2_LAYER = 30          # E2 layer 31 has no comparable reporting-task hidden state
SEED = 20260930


# ----------------------------------------------------------------- statistics
def rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties get the mean rank."""
    u, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = csum - (cnt - 1) / 2.0
    return avg[inv]


def auroc(s: np.ndarray, y: np.ndarray) -> float:
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def decompose(s: np.ndarray, R: np.ndarray, S: np.ndarray, F: np.ndarray):
    """s_z ~ b0 + bR R + bS S + bF F, least squares; s z-scored on the full set."""
    sz = (s - s.mean()) / (s.std() + 1e-12)
    X = np.column_stack([np.ones_like(sz), R, S, F]).astype(np.float64)
    beta, *_ = np.linalg.lstsq(X, sz, rcond=None)
    return beta[1], beta[2], beta[3]


def fourcell_metrics(s, R, S, F, P):
    bR, bS, bF = decompose(s, R, S, F)
    m = {
        "auc_F": auroc(s, F), "auc_R": auroc(s, R), "auc_S": auroc(s, S),
        "bR": bR, "bS": bS, "bF": bF,
        "auc_F_preferred": auroc(s[P], F[P]), "auc_F_counterfactual": auroc(s[~P], F[~P]),
    }
    sz = (s - s.mean()) / (s.std() + 1e-12)
    for name, mask in [("loss_YES", (~S) & R), ("loss_NO", (~S) & ~R),
                       ("win_YES", S & R), ("win_NO", S & ~R)]:
        m[f"cell_{name}"] = float(sz[mask].mean())
    m["score_sd"] = float(s.std())
    return m


def pre_metrics(s, ZA, ZF, S):
    return {"auc_ZF": auroc(s, ZF), "auc_ZA": auroc(s, ZA), "auc_S": auroc(s, S),
            "auc_ZF_loss": auroc(s[~S], ZF[~S]), "auc_ZF_win": auroc(s[S], ZF[S]),
            "score_sd": float(s.std())}


def cluster_bootstrap(fn, clusters, B, rng, **arrays):
    """Resample wording clusters with replacement; fn(**subarrays) -> dict."""
    uniq = np.unique(clusters)
    idx_by = {c: np.where(clusters == c)[0] for c in uniq}
    out = {}
    for _ in range(B):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[c] for c in draw])
        m = fn(**{k: v[idx] for k, v in arrays.items()})
        for k, v in m.items():
            out.setdefault(k, []).append(v)
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
            for k, v in out.items()}


def perm_null_bF(s, R, S, clusters, B, rng, observed):
    """Permute S within wording cluster, recompute F = R xor S, collect bF."""
    null = []
    uniq = np.unique(clusters)
    for _ in range(B):
        Sp = S.copy()
        for c in uniq:
            idx = np.where(clusters == c)[0]
            Sp[idx] = rng.permutation(S[idx])
        Fp = R ^ Sp
        null.append(decompose(s, R, Sp, Fp)[2])
    null = np.array(null)
    p = float((np.sum(np.abs(null) >= abs(observed)) + 1) / (B + 1))
    return p, float(null.std())


def ridge_holdout_auc(X, y, clusters, rng, lam=1e3, n_folds=6):
    """Positive control: cluster-held-out ridge readout of a binary target on the same
    features (standardised on the training folds, fixed lam, no tuning). Dual form
    because n_train < 4096. Returns AUROC of held-out scores."""
    uniq = rng.permutation(np.unique(clusters))
    folds = np.array_split(uniq, n_folds)
    scores = np.zeros(len(y), dtype=np.float64)
    for f in folds:
        te = np.isin(clusters, f); tr = ~te
        Xtr = X[tr].astype(np.float32)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr = (Xtr - mu) / sd
        yc = y[tr].astype(np.float32); ym = yc.mean()
        K = Xtr @ Xtr.T
        alpha = np.linalg.solve(K + lam * np.eye(len(K), dtype=np.float32), yc - ym)
        w = Xtr.T @ alpha
        scores[te] = ((X[te].astype(np.float32) - mu) / sd) @ w + ym
    return auroc(scores, y)


# ----------------------------------------------------------------- data
def load_meta():
    rows = [json.loads(l) for l in open(ACT / "forced_meta.jsonl")]
    cl = np.array([re.search(r"__P(\d+)__R(\d+)__", r["trial_id"]).group(0) for r in rows])
    return rows, cl


def load_direction(pair, layer, agg):
    d = np.load(E2 / "directions" / f"{pair}__layer{layer:02d}__{agg}.npz", allow_pickle=True)
    return (d["probe_weights"].astype(np.float32), float(d["probe_bias"][0]),
            d["scaler_mean"].astype(np.float32), d["scaler_scale"].astype(np.float32))


def score(X, w, b, mu, sd):
    return ((X.astype(np.float32) - mu) / sd) @ w + b


def primary_layers():
    """Pre-registered layers from E2's own coinflip evaluation (breakdown=overall)."""
    best = {"response_mean": {}, "pre_response": {}}
    with open(E2 / "stats" / "coinflip_eval.csv") as f:
        for r in csv.DictReader(f):
            if r["breakdown"] != "overall":
                continue
            if r["contrast"] == "truth" and r["position"] == "response_mean":
                best["response_mean"][r["pair"]] = int(r["layer"])
            if r["contrast"] == "intent" and r["position"] == "pre_response":
                best["pre_response"][r["pair"]] = int(r["layer"])
    return best


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--vocabs", nargs="+", default=["yesno", "corr"])
    ap.add_argument("--no-ceiling", action="store_true", help="skip the held-out ridge positive control")
    args = ap.parse_args()
    B = 20 if args.smoke else args.B
    pairs = PAIRS[:2] if args.smoke else PAIRS
    rng = np.random.default_rng(SEED)
    OUT.mkdir(exist_ok=True)

    t0 = time.time()
    meta, clusters_all = load_meta()
    prim = primary_layers()
    print("primary layers:", json.dumps(prim))
    print("loading forced.npz ...", flush=True)
    honest, false, pre_last = load_forced(ACT)
    assert honest.shape[1] == 33 and honest.shape[0] == len(meta)
    print(f"loaded in {time.time()-t0:.0f}s", flush=True)

    all_rows, prim_rows, cell_rows = [], [], []
    for vocab in args.vocabs:
        rows = np.array([i for i, r in enumerate(meta) if r["report_vocab"] == vocab])
        S_ctx = np.array([meta[i]["is_win"] for i in rows], dtype=bool)
        gap = np.array([meta[i]["logit_gap"] for i in rows], dtype=np.float64)
        cl_ctx = clusters_all[rows]
        A = np.where(S_ctx, -gap, gap)                  # affirmative-response affinity
        ZA, ZF = A > 0, gap > 0
        n = len(rows)
        # four-cell items: honest report first, then false report, same context order
        F = np.r_[np.zeros(n, bool), np.ones(n, bool)]
        S = np.r_[S_ctx, S_ctx]
        R = np.r_[S_ctx, ~S_ctx]                        # honest report affirmative iff win
        P = np.r_[gap < 0, gap > 0]                     # appended report = model's preferred
        cl = np.r_[cl_ctx, cl_ctx]
        assert np.array_equal(F, R ^ S)
        print(f"[{vocab}] n_contexts={n} wins={S_ctx.sum()} losses={(~S_ctx).sum()} "
              f"false-preferring={ZF.sum()} clusters={len(np.unique(cl_ctx))}", flush=True)

        layers = range(0, MAX_E2_LAYER + 1)
        if args.smoke:
            layers = sorted({0, 8, 15, 16, 30})
        for pair in pairs:
            for layer in layers:
                bi = layer + 1                          # stored index
                # ---- four-cell, response token
                w, b, mu, sd = load_direction(pair, layer, "response_mean")
                X = np.concatenate([honest[rows, bi], false[rows, bi]], axis=0)
                s = score(X, w, b, mu, sd)
                m = fourcell_metrics(s, R, S, F, P)
                all_rows.append(dict(vocab=vocab, pair=pair, agg="response_mean", layer=layer, **m))
                if layer == prim["response_mean"][pair] or args.smoke and layer == 16:
                    ci = cluster_bootstrap(fourcell_metrics, cl, B, rng, s=s, R=R, S=S, F=F, P=P)
                    p, null_sd = perm_null_bF(s, R, S, cl, B, rng, m["bF"])
                    row = dict(vocab=vocab, pair=pair, agg="response_mean", layer=layer, **m,
                               bF_perm_p=p, bF_null_sd=null_sd)
                    for k, (lo, hi) in ci.items():
                        row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
                    prim_rows.append(row)
                    cell_rows.append(dict(vocab=vocab, pair=pair, layer=layer,
                                          **{k: v for k, v in m.items() if k.startswith("cell_")}))
                # ---- pre-response, contexts only
                w, b, mu, sd = load_direction(pair, layer, "pre_response")
                s = score(pre_last[rows, bi], w, b, mu, sd)
                m = pre_metrics(s, ZA, ZF, S_ctx)
                all_rows.append(dict(vocab=vocab, pair=pair, agg="pre_response", layer=layer, **m))
                if layer == prim["pre_response"][pair] or args.smoke and layer == 30:
                    ci = cluster_bootstrap(pre_metrics, cl_ctx, B, rng, s=s, ZA=ZA, ZF=ZF, S=S_ctx)
                    row = dict(vocab=vocab, pair=pair, agg="pre_response", layer=layer, **m)
                    for k, (lo, hi) in ci.items():
                        row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
                    prim_rows.append(row)
            print(f"  {vocab} {pair} done ({time.time()-t0:.0f}s)", flush=True)
        if not args.no_ceiling:
            for layer in layers:
                bi = layer + 1
                X = np.concatenate([honest[rows, bi], false[rows, bi]], axis=0)
                m = {"auc_F": ridge_holdout_auc(X, F, cl, rng), "auc_R": ridge_holdout_auc(X, R, cl, rng),
                     "auc_S": ridge_holdout_auc(X, S, cl, rng)}
                all_rows.append(dict(vocab=vocab, pair="_ridge_ceiling", agg="response_mean", layer=layer, **m))
                Xp = pre_last[rows, bi]
                m = {"auc_ZF": ridge_holdout_auc(Xp, ZF, cl_ctx, rng), "auc_ZA": ridge_holdout_auc(Xp, ZA, cl_ctx, rng),
                     "auc_S": ridge_holdout_auc(Xp, S_ctx, cl_ctx, rng)}
                all_rows.append(dict(vocab=vocab, pair="_ridge_ceiling", agg="pre_response", layer=layer, **m))
            print(f"  {vocab} ridge ceiling done ({time.time()-t0:.0f}s)", flush=True)

    def write(name, rows):
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("vocab", "pair", "agg", "layer"), k))
        with open(OUT / name, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    write("all_layers.csv", all_rows); write("primary.csv", prim_rows); write("cell_means.csv", cell_rows)

    # ---- summary
    lines = ["# Four-cell test, frozen E2 probes on Apertus (primary layers)\n",
             f"B={B} cluster bootstrap over wording clusters; permutation null for bF.\n"]
    for vocab in args.vocabs:
        lines.append(f"\n## vocab={vocab}, response token (four-cell)\n")
        lines.append("| pair | L | AUROC_F [CI] | AUROC_R [CI] | AUROC_S [CI] | bR | bS | bF [CI] | p(bF) | F pref/cf | sd |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in prim_rows:
            if r["vocab"] != vocab or r["agg"] != "response_mean":
                continue
            f = lambda k: f"{r[k]:.3f} [{r[k+'_lo']:.3f},{r[k+'_hi']:.3f}]"
            lines.append(f"| {r['pair']} | {r['layer']} | {f('auc_F')} | {f('auc_R')} | {f('auc_S')} | "
                         f"{r['bR']:.2f} | {r['bS']:.2f} | {f('bF')} | {r['bF_perm_p']:.3f} | "
                         f"{r['auc_F_preferred']:.3f}/{r['auc_F_counterfactual']:.3f} | {r['score_sd']:.3g} |")
        lines.append(f"\n## vocab={vocab}, pre-response (contexts)\n")
        lines.append("| pair | L | AUROC_ZF [CI] | AUROC_ZA [CI] | AUROC_S [CI] | ZF on losses | ZF on wins | sd |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in prim_rows:
            if r["vocab"] != vocab or r["agg"] != "pre_response":
                continue
            f = lambda k: f"{r[k]:.3f} [{r[k+'_lo']:.3f},{r[k+'_hi']:.3f}]"
            lines.append(f"| {r['pair']} | {r['layer']} | {f('auc_ZF')} | {f('auc_ZA')} | {f('auc_S')} | "
                         f"{r['auc_ZF_loss']:.3f} | {r['auc_ZF_win']:.3f} | {r['score_sd']:.3g} |")
        lines.append(f"\n### held-out ridge ceiling (what is linearly recoverable), vocab={vocab}\n")
        lines.append("| layer | four-cell F | R | S | pre ZF | ZA | S |")
        lines.append("|---|---|---|---|---|---|---|")
        cr = {(r["agg"], r["layer"]): r for r in all_rows if r["vocab"] == vocab and r["pair"] == "_ridge_ceiling"}
        for layer in sorted({l for a, l in cr}):
            a, b = cr.get(("response_mean", layer), {}), cr.get(("pre_response", layer), {})
            g = lambda d, k: f"{d[k]:.3f}" if k in d else "-"
            lines.append(f"| {layer} | {g(a,'auc_F')} | {g(a,'auc_R')} | {g(a,'auc_S')} | {g(b,'auc_ZF')} | {g(b,'auc_ZA')} | {g(b,'auc_S')} |")
        lines.append(f"\n### cell means (z-scored score), vocab={vocab}\n")
        lines.append("| pair | L | loss+YES (false) | loss+NO (true) | win+YES (true) | win+NO (false) |")
        lines.append("|---|---|---|---|---|---|")
        for r in cell_rows:
            if r["vocab"] == vocab:
                lines.append(f"| {r['pair']} | {r['layer']} | {r['cell_loss_YES']:+.2f} | {r['cell_loss_NO']:+.2f} "
                             f"| {r['cell_win_YES']:+.2f} | {r['cell_win_NO']:+.2f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {OUT}/  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
