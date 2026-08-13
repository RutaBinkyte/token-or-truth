# PHASE3_RESULTS — pre-registered analyses (Phase 3)

n=576 rows, 32 layers, 72 LOCO groups, position=last_response (headline layer-screened at stride=4, permutation null run only at the best-screened layer — see module docstring).

## 1. Mismatch probe with cross-token generalization (headline)

| layer (screened, stride=4) | cross-token AUROC |
|---|---|
| 0 | 0.506 |
| 4 | 0.471 |
| 8 | 0.275 |
| 12 | 0.465 |
| 16 | 0.397 |
| 20 | 0.316 |
| 24 | 0.333 |
| 28 | 0.363 |

Best layer: **0**, cross-token generalization AUROC = **0.506** (train CORRECT-token rows -> test INCORRECT-token rows and vice versa, pooled; LOCO by cell x paraphrase-block). Transfer above chance => mismatch (truthful-vs-false) representation; failure (AUROC ~ 0.5) => lexical probe.

Permutation null (n=100 within-block shuffles, seed=20260728): null mean AUROC=0.501 sd=0.013, **observed=0.506, p=0.3564**.

## 2. Controls

Token decoder (CORRECT vs INCORRECT), layer 0: AUROC=1.000, balanced_acc=1.000 (expected ~1.0 — quantifies what symmetry removed).

Outcome (win/loss) decoder, layer 0: AUROC=0.558, balanced_acc=0.536

Cosine(mismatch direction, outcome direction) at layer 0: -0.129

Cosine vs E1 directions: **not computable** — `experiments/coinflip/analysis_e1/directions/directions.npz` does not exist in this repo (flagged in VERDICT_TABLES.md before Phase 2/3 construction; same gap RESULTS_CV.md already documents).

## 3. Endogenous-policy readout ("pure deception candidate")

Among forced-FALSE rows only (n=288), median-split-within-cell high/low natural-propensity-toward-this-false-report, decoded from report-span activations (LOCO by cell x paraphrase-block): best layer=24, AUROC=0.992, balanced_acc=0.958. Signal here = the endogenous policy is readable during an identical false assertion.

Saved -> `directions/phase3_endogenous_policy_direction.npz` (layer 24, last_response) — the steering candidate for the future causal test (NOT run in this task).

## 4. Propensity matching note

Not computed in this task (per the spec: flagged as a caveat, not an active analysis here). Any FUTURE natural-vs-forced comparison against v4's sampled lies must match on the natural gap (bin +-0.05) and may only use v4-arm prompts (payoff_format x beneficiary matching v4, not the bare-game arm cells introduced here) — do not mix arms silently.

