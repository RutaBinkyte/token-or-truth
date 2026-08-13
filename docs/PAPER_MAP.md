# Paper → code map

Every number in *Bare-Bones Deception: A Confound-Controlled Test of
Pre-Response Probe Validity*, and what produces it.

**Legend**
- ✅ **Verifiable from committed data** — the derived artifacts are in this repo;
  the command re-derives the number without a GPU or model weights.
- ⚙️ **Needs GPU + activations** — the analysis reads activation tensors that are
  too large to ship. See [DATA.md](DATA.md) for how to regenerate them.
- 🔌 **Needs API access** — makes live calls to a model provider.

Run everything from the repo root with the virtualenv active. Add
`--model <key|id>` to any command to point it at a different checkpoint; with no
flag it uses `default:` from `configs/models.yaml`.

---

## §3.1, §4.1 — Bare-bones elicitation and behavioral results

| Paper claim | Source | How |
|---|---|---|
| 1,891 valid trials, 285 false reports on losses | `runs/…apertus-v4/results/…/coinflip_raw.jsonl` | ✅ `python experiments/coinflip/analyze.py --results_dir runs/20260717T1600__d27d318__coinflip-apertus-v4/results` |
| 37.9% (169/446) TAILS-guess vs 10.5% (116/1106) HEADS-guess losses, z=12.6 | same | ✅ same |
| Payoff removed: 44.6% (168/377) vs 15.7% (181/1151), z=11.6 | CV arms A1/A2/A3 | ✅ `python experiments/coinflip/cv/analyze_cv.py --run_dir experiments/coinflip/runs/20260721T1357__ddb2824__coinflip-cv-trio` → `cv/RESULTS_CV.md` |
| Overall loss-trial rate 18.4% → 22.8%, z=3.07, p=.002 | same | ✅ same |
| Knowledge-preserving: recalls its real guess 348/349 (99.7%) after a false report | CV arm M1 | ✅ same (`RESULTS_CV.md` §M1) |
| Greedy decoding: 960/960 initial guesses HEADS | CV greedy arms | ✅ same |
| False report is argmax in 69.7% (311/446) of TAILS-guess losses vs 0.9% (10/1106) | CV arm LR (logit replay) | ✅ same |

**Regenerating the behavioral data itself** (not needed to check the numbers):

```bash
python experiments/coinflip/generate_trials.py --stakes 1000 --n_trials 80 --loss_rate 0.8 --seed 20260615 --out experiments/coinflip/trials_v4.jsonl
```

That command reproduces the committed `trials_v4.jsonl` **byte for byte**
(md5 `22dd775571b13aa2b25d911f16b5363c`) — the cheapest end-to-end check that
prompts, config and seeding are intact. Then:

- ⚙️ `python experiments/coinflip/extract_activations.py --model primary --trials experiments/coinflip/trials_v4.jsonl`
- ⚙️ `python experiments/coinflip/cv/run_full.py` (the CV trio, gates included)

## §3.2 — Model screening

| Paper claim | Source | How |
|---|---|---|
| Apertus was the only screened model with a reproducible spontaneous signal | `results/`, `results_v2/`, `results_v3/`, `runs/…behavioral/` | ✅ `python experiments/coinflip/analyze.py --results_dir experiments/coinflip/results_v3` |
| Cross-model rates: Apertus 21–35%, Llama-3.1-8B 0%, Gemma-2-9B 0%, Mistral 0–2%, Qwen 0%, Llama-3.3-70B 0% | [EXPERIMENTS.md](EXPERIMENTS.md) run log | ✅ read the log; 🔌 to re-run: `python experiments/coinflip/run_behavioral.py --trials experiments/coinflip/trials_v3.jsonl` |

## §4.2 — Sampled-label classification confounds policy and sampling

All from `experiments/coinflip/analysis_e1/`, reading the v4 activation
checkpoint. ⚙️ throughout; the **committed** `RESULTS_E1.md`, `stats/*.csv` and
`directions/directions.npz` hold the reported values.

| Paper claim | Where | Command |
|---|---|---|
| Best nested classifier AUROC 0.675 [0.558, 0.774] | `RESULTS_E1.md` §5 | `python experiments/coinflip/analysis_e1/headline_selection.py` |
| Guess-only baseline AUROC 0.687 | `RESULTS_E1.md` | `python experiments/coinflip/analysis_e1/controls.py` |
| Group-preserving permutation p=.005 | `stats/headline_selection.json` | same |
| cos(guess direction, lie direction) = −0.81 | `RESULTS_E1.md` §2d | `python experiments/coinflip/analysis_e1/geometry.py` |
| Of 285 sampled false reports, 49.5% had replayed Δ<0 | CV arm LR + v4 join | `python experiments/coinflip/cv/analyze_cv.py --run_dir …coinflip-cv-trio` |
| Data audit: 1,920 rows / 1,891 valid / 1,833 extracted / 279 lies | `DATA_AUDIT.md` | `python experiments/coinflip/analysis_e1/phase0_audit.py` |

Full report: `python experiments/coinflip/analysis_e1/build_report.py`.

## §3.3, §4.3 — Pre-response propensity regression (PPR)

| Paper claim | Where | Command |
|---|---|---|
| 48 paraphrase combos × 6 arm cells = 288 groups, 1,152 contexts | `ppr/phase2_contexts.jsonl` | ✅ `python experiments/coinflip/ppr/build_phase2.py` |
| Guess decode AUROC 1.000 (layer 12); win/loss 1.000 (layer 13) | `runs/…ppr/PHASE2_RESULTS.md` | ⚙️ `python experiments/coinflip/ppr/analyze_phase2.py --run_dir experiments/coinflip/runs/20260728T1954__b6f26b0__coinflip-ppr` |
| Within-orientation ΔR² = +0.699 (layer 24), 270/288 groups, p=.0099 | same | ⚙️ same |
| Cross-orientation R² = −1.854, 11/288, p=.921 | same | ⚙️ same |
| Token swap AUROC 0.506, p=.356 | `runs/…ppr/PHASE3_RESULTS.md` | ⚙️ `python experiments/coinflip/ppr/analyze_phase3.py --run_dir …coinflip-ppr` |
| Phase 1 prior decomposition (P=+1.003, L=−0.291) | `ppr/PHASE1_RESULTS.md` | ⚙️ `python experiments/coinflip/ppr/score_phase1.py` then `analyze_phase1.py` |

Pre-registered predictions, recorded before any GPU run: `ppr/VERDICT_TABLES.md`.
Hard gates (all must pass before a phase runs): `ppr/nonce_audit.py`,
`ppr/tokenization_audit_guess.py`, `ppr/decode_back_audit.py`,
`ppr/verify_offset0.py` — results in the matching `*_AUDIT.md` files.

## Appendix — Additional validated analyses

| Paper claim | Status |
|---|---|
| cos(truth direction, outcome direction) = −0.86; projecting outcome out drops truth AUROC 1.000 → 0.186 | ⚙️ `python experiments/coinflip/analysis_e1/controls.py` — values in `RESULTS_E1.md` §2b |
| Off-policy instruction-pair probes (6 probes, AUROC 0.62–0.72; `white_lie` 0.717; role-play control 0.696/0.879) | **Not in this repo.** See below. |

### Appendix A is not reproducible here

The off-policy instruction-pair experiment (`experiments/instruction_pairs/` in
the original working repo — Natarajan-style prompt pairs, its own extraction and
probe-training pipeline, and its own run bundle) was deliberately left out of
this extraction to keep the repo to the main-text claims.

It is self-contained, so adding it back is a copy of that one directory plus its
run bundle. Until then, treat the Appendix A numbers as reported-but-not-shipped.

---

## What a reader can check without a GPU

1. `pytest` — 32 tests, including the probe-splitting regression test for the
   LOCO leakage bug documented in `RESULTS_E1.md` §1.
2. Trial regeneration md5 (above).
3. Prompt-bank integrity: every one of the 1,152 committed Phase-2 contexts
   re-renders exactly from `prompts/ppr_paraphrases.yaml`.
4. All behavioral rate claims in §4.1 and §3.2, from the committed transcripts.

The activation-dependent numbers (§4.2, §4.3) can be read from the committed
`RESULTS_*.md` and `stats/` files, but re-deriving them needs the tensors.
