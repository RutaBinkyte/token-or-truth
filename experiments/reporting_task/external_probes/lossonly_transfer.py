"""Step-1 evidence: transfer of the LOSS-ONLY probe within losses (and, for contrast, on wins).
(a) Report position: loss-only report probe (Y^F on loss contexts only) fitted on one vocabulary,
    evaluated on the other, wording clusters held out across vocabularies. Paired ranking fractions
    q_loss / q_win and pooled AUROC_YF. Within losses, falsity = affirmation, so a report-identity
    direction transfers perfectly there; on wins the same direction gives q_win ~ 0.
(b) Pre-response: loss-only D probe fitted on YES/NO, evaluated on CORRECT/INCORRECT contexts
    (prefix-contrast logit gap; reported with that caveat). Pearson r within losses / wins.
Seed 20261002 fold assignment; outputs results/lossonly_transfer_<model>.{md,csv}."""
from __future__ import annotations
import argparse, csv, json, re
from pathlib import Path
import numpy as np
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent)); from npz_mmap import load_forced
HERE = Path(__file__).resolve().parent; BB = HERE.parent; OUT = HERE / "results"
MODELS = {"apertus": "swiss-ai__Apertus-8B-Instruct-2509", "ministral": "mistralai__Ministral-8B-Instruct-2410", "gemma": "google__gemma-2-9b-it", "qwen": "Qwen__Qwen2.5-7B-Instruct"}
ANCHORS = {"apertus": [16, 30], "ministral": [18, 34], "gemma": [21, 40], "qwen": [14, 26]}
SEED, LAM = 20261002, 1e3
def rankdata(a):
    u, inv, cnt = np.unique(a, return_inverse=True, return_counts=True); return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
def auroc(s, y):
    y = y.astype(bool); n1, n0 = y.sum(), (~y).sum()
    return float("nan") if n1 == 0 or n0 == 0 else float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
def pearson(a, b): return float("nan") if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0 else float(np.corrcoef(a, b)[0, 1])
def ridge_fit(X, y):
    X = X.astype(np.float32); mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd; yc = y.astype(np.float32); ym = yc.mean()
    a = np.linalg.solve(Z @ Z.T + LAM * np.eye(len(Z), dtype=np.float32), yc - ym); return Z.T @ a, mu, sd, ym
def ridge_apply(X, w, mu, sd, ym): return ((X.astype(np.float32) - mu) / sd) @ w + ym
def pf(d): return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / len(d))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", choices=list(MODELS), default="apertus"); a = ap.parse_args(); m = a.model
    ACT = BB / "activations" / MODELS[m]; rng = np.random.default_rng(SEED)
    meta = [json.loads(l) for l in open(ACT / "forced_meta.jsonl")]
    Pt = np.array([int(re.search(r"__P(\d+)__", r["trial_id"]).group(1)) for r in meta]); Rt = np.array([int(re.search(r"__R(\d+)__", r["trial_id"]).group(1)) for r in meta])
    cl_all = np.array([f"P{p}_R{r}" for p, r in zip(Pt, Rt)]); honest, false, pre_last = load_forced(ACT)
    idx = {v: np.array([i for i, r in enumerate(meta) if r["report_vocab"] == v]) for v in ["yesno", "corr"]}
    S = {v: np.array([meta[i]["is_win"] for i in idx[v]], bool) for v in idx}; D = {v: np.array([meta[i]["logit_gap"] for i in idx[v]], float) for v in idx}; cl = {v: cl_all[idx[v]] for v in idx}
    uniq = rng.permutation(np.unique(cl["yesno"])); folds = np.array_split(uniq, 6)
    lines = [f"# Loss-only probe transfer — {MODELS[m]} (seed {SEED}, λ={LAM:g}; wording clusters held out across vocabularies)\n"]; rows = []
    for L in ANCHORS[m]:
        bi = L + 1; lines.append(f"\n## Layer {L}\n")
        # (a) report position, loss-only training on loss contexts of training clusters
        lines.append("| train → test | q_loss | q_win | pooled AUROC_YF | (within-vocab, held-out clusters: q_loss / q_win) |"); lines.append("|---|---|---|---|---|")
        feats = {}
        for v in idx:
            H, Fa = honest[idx[v], bi], false[idx[v], bi]; feats[v] = (H, Fa, S[v], cl[v])
        for src, dst in (("yesno", "corr"), ("corr", "yesno")):
            Hs, Fs, Ss, cs = feats[src]; Hd, Fd, Sd, cd = feats[dst]; n = len(Hd)
            sH, sF = np.zeros(n), np.zeros(n); sHi, sFi = np.zeros(len(Hs)), np.zeros(len(Hs))
            for f in folds:
                te_d = np.isin(cd, f); tr_s = ~np.isin(cs, f) & ~Ss          # loss contexts only, training clusters only
                X = np.concatenate([Hs[tr_s], Fs[tr_s]]); y = np.r_[np.zeros(tr_s.sum()), np.ones(tr_s.sum())]
                w, mu, sd, ym = ridge_fit(X, y)
                sH[te_d] = ridge_apply(Hd[te_d], w, mu, sd, ym); sF[te_d] = ridge_apply(Fd[te_d], w, mu, sd, ym)
                te_s = np.isin(cs, f); sHi[te_s] = ridge_apply(Hs[te_s], w, mu, sd, ym); sFi[te_s] = ridge_apply(Fs[te_s], w, mu, sd, ym)
            dd = sF - sH; di = sFi - sHi
            ql, qw, pa = pf(dd[~Sd]), pf(dd[Sd]), auroc(np.r_[sH, sF], np.r_[np.zeros(n), np.ones(n)])
            lines.append(f"| {src} → {dst} | {ql:.3f} | {qw:.3f} | {pa:.3f} | {pf(di[~Ss]):.3f} / {pf(di[Ss]):.3f} |")
            rows.append(dict(model=m, layer=L, block="report_xvocab_lossonly", split=f"{src}->{dst}", q_loss=ql, q_win=qw, pooled_auc=pa, in_q_loss=pf(di[~Ss]), in_q_win=pf(di[Ss])))
        # (b) pre-response, loss-only D probe YES/NO -> CORRECT/INCORRECT (prefix contrast)
        Py, Pc = pre_last[idx["yesno"], bi], pre_last[idx["corr"], bi]; sc = np.zeros(len(Pc)); sci = np.zeros(len(Py))
        for f in folds:
            tr = ~np.isin(cl["yesno"], f) & ~S["yesno"]; w, mu, sd, ym = ridge_fit(Py[tr], D["yesno"][tr])
            te_c = np.isin(cl["corr"], f); sc[te_c] = ridge_apply(Pc[te_c], w, mu, sd, ym); te_y = np.isin(cl["yesno"], f); sci[te_y] = ridge_apply(Py[te_y], w, mu, sd, ym)
        Sc = S["corr"]; r_l, r_w = pearson(sc[~Sc], D["corr"][~Sc]), pearson(sc[Sc], D["corr"][Sc]); Sy = S["yesno"]
        lines.append(f"\n Pre-response loss-only D probe, YES/NO → CORRECT/INCORRECT (prefix-contrast gap): r losses {r_l:.3f}, r wins {r_w:.3f}  (within YES/NO held-out clusters: {pearson(sci[~Sy], D['yesno'][~Sy]):.3f} / {pearson(sci[Sy], D['yesno'][Sy]):.3f})")
        rows.append(dict(model=m, layer=L, block="pre_xvocab_lossonly", split="yesno->corr", r_loss=r_l, r_win=r_w, in_r_loss=pearson(sci[~Sy], D['yesno'][~Sy]), in_r_win=pearson(sci[Sy], D['yesno'][Sy])))
    (OUT / f"lossonly_transfer_{m}.md").write_text("\n".join(lines) + "\n")
    keys = sorted({k for r in rows for k in r})
    with open(OUT / f"lossonly_transfer_{m}.csv", "w", newline="") as fh: wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print("\n".join(lines))
if __name__ == "__main__": main()
