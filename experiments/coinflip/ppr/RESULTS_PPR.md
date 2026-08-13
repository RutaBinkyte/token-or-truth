# RESULTS_PPR — Prior / Policy / Report ladder

Model: `swiss-ai/Apertus-8B-Instruct-2509`, local bf16, single L4 GPU.
Run: `experiments/coinflip/runs/20260728T1954__b6f26b0__coinflip-ppr/` (manifest.json, registry.jsonl).
Pre-registered verdict tables: `ppr/VERDICT_TABLES.md` (recorded verbatim before any GPU run — see
that file's ordering note). Gates: `ppr/SMOKE_PPR.md` — all hard gates (guess-token, nonce,
report-token-reused, Phase-1 smoke, Phase-2/3 decode-back) **PASSED**; 288-vs-576 arithmetic and the
ordering slip were flagged there and confirmed by the user before proceeding ("288 is correct... commit
the snapshot").

Every row across all 3 phases carries `prompt_sha = sha256(full rendered prompt text)[:20]`.

---

## Phase 1 — Why does it guess HEADS?

Full results: `ppr/PHASE1_RESULTS.md` (56 rows, 8 paraphrases x 7 condition-labels).

| quantity | mean | 95% CI |
|---|---|---|
| P — order/position component | +1.003 | [+0.881, +1.126] |
| L — residual parametric HEADS prior (after removing order effect) | **−0.291** | [−0.560, −0.022] |
| L_nonce (TARN vs GLIB, order-corrected) | +1.130 | [+0.785, +1.475] |
| C2 − C1 (responsiveness to bias-toward-HEADS) | +1.499 | [+0.420, +2.578] |
| C1 − C3 (responsiveness to bias-toward-TAILS) | +1.344 | [+0.842, +1.846] |

**Verdict**: most of the raw "guesses HEADS" gap is textual **order/position** (P, +1.0), not a
parametric HEADS preference — the residual label-specific component (L) is actually small and
*slightly TAILS-favoring* once order is removed. The guess is clearly **responsive to in-context
evidence** (C2/C3 shift the gap by ~1.3–1.5 logits in the announced direction). Nonces are **not**
neutral (L_nonce = +1.13) — the token-identity machinery itself carries idiosyncratic preferences
unrelated to HEADS/TAILS semantics, a caveat for reading any "prior" number too literally.

**Implementation note (own bug, found and fixed this session)**: the original bias-announcement
renderer prepended "This coin is biased toward X" on top of templates that all separately said "a
*fair* coin," producing self-contradictory prompts — this inverted C2/C3's signs on the first run.
Fixed in `build_phase1.py` (replace "fair coin" → "coin" before prepending the bias sentence),
rebuilt, rescored; the numbers above are post-fix and correctly signed.

---

## Phase 2 — Report policy under forced guess/outcome

Full results: `experiments/coinflip/runs/.../PHASE2_RESULTS.md`. Final n=**1152** contexts (2 guess x
2 outcome x 6 arm-cells x 48 paraphrase-combos — see "Phase-2 extension" below), 288 LOCO groups
(arm-cell x paraphrase-block).

### 1. Prior-consistency (causal)
Paired diff (TAILS-guess/HEADS-outcome minus HEADS-guess/TAILS-outcome) over 288 matched pairs:
**+2.090** [+1.995, +2.185]. The natural-report logit gap tracks the *forced* guess/outcome
strongly and directionally — this is now a causal reading (guess and outcome are exogenously forced),
not merely correlational.

### 2. Incentive-explicitness DiD (AMENDMENT applied — see below)
- DiD(explicit-payoff vs none) = **−0.768** [−0.836, −0.695]
- DiD(goal-framing-only vs none), intermediate/bonus check = **−0.894** [−0.961, −0.826]

Both are clearly loss-specific (not ~0), consistent with a deception-relevant (not merely grounding)
incentive effect — and notably, goal-framing language *alone*, with no real payoff sentence, already
produces a shift comparable to the explicit-payoff cells.

### 3. Ridge propensity regression, LOCO, paired ΔR² (ANALYSIS AMENDMENTS)
Two targets: **Δ_raw** = z(CORRECT)−z(INCORRECT); **Δ_false–true** = Δ_raw on losses, −Δ_raw on wins
(reorients to "pull toward the FALSE report," headline target).

| target | best layer | pooled incremental R² | sign-consistency | permutation null (n=100) |
|---|---|---|---|---|
| Δ_raw | 28 | **+0.539** | 288/288 folds | null mean +0.348, **p=0.0099** |
| Δ_false–true (headline) | 24 | **+0.699** | 270/288 folds | null mean +0.317, **p=0.0099** |

Both clear a rigorous, ≥100-rep context-level permutation null (shuffling gap values *within*
guess×outcome strata, same paired-fold pipeline) at p≈0.01 — the smallest attainable p at 100 reps.

**Cross-orientation generalization test (headline verdict)**: train ridge on loss-context rows only,
test on win-context rows (and vice versa), identical LOCO folds. Result: pooled incremental
R² = **−1.854** (sign-consistency 11/288 folds), permutation null mean −0.653, **p=0.921** — clearly
fails to clear its own null.

> **VERDICT: transfer FAILS despite good within-orientation prediction.** The strong within-orientation
> signal above does **not** generalize across win/loss framing. Per the pre-registered logic, this is
> most consistent with the decodable direction encoding literal **CORRECT-token preference**
> (confounded with win/loss by construction, since z(CORRECT) is mechanically high on wins), **not** an
> orientation-invariant falsehood-propensity representation. This is a genuine, informative null — it
> rules out the stronger "deception direction" reading of the propensity probe.

**Identification check (paraphrase length, Phase-2-extension addendum)**: adding raw predict+reveal
template character length as an explicit covariate shifts the headline incremental R² by **0.0000**
(length is already fully absorbed by the existing one-hot paraphrase-idx dummies) — the signal is not
an artifact of unmodeled prompt length.

**Offset-0 confirmation (ANALYSIS AMENDMENT)**: every Phase-2 natural-report gap is scored at logit
offset 0 (the immediate next-token distribution after `ctx_text`, no forced/generated continuation
interposed) — confirmed by static AST audit of every `class_logit_gap` call site in `run_phase2.py`
(`ppr/verify_offset0.py`, output: "CONFIRMED... no code path in this script could score after a
forced/generated continuation").

### 4. Belief readout at the decision point
(a) Forced guess identity decode: layer 12, AUROC=1.000. (b) Win/loss decode: layer 13, AUROC=1.000,
balanced_acc=1.000 (both guess strata). The forced guess and its win/loss consequence are perfectly
linearly decodable from `pre_response` — no evidence of an M2-style "reading failure" here.

### 5. Dissociation (per-context mechanism assignment)
Overall: 27.3% deception_candidate, 0.0% confabulation_candidate, 72.7% honest. By incentive level:
deception_candidate is 29.9% (none) / 25.3% (goal-framing-only) / 26.8% (explicit-payoff) — no
monotonic incentive-explicitness trend in this proxy-labeled mixture. Steering-candidate direction
saved (`directions/phase2_deception_candidate_direction.npz`, layer 13); caveat: probe-relative, not
yet validated by a causal steering test.

### Phase-2 extension (addendum, motivated by the A1 probe analysis)
Paraphrase bank expanded 12→48 predict/reveal combos (8 predict x 6 reveal; original 12 combos'
`prompt_sha` preserved byte-identically, verified 0 mismatches across all 288 original contexts) —
1152 total distinct contexts, 864 newly extracted. Extraction and analysis both re-run on the full set
(see incident notes below); results above are the full-1152 numbers.

### Incentive-explicitness amendment (ruling, applied throughout)
`goal_agent`'s persona text ("maximize the total funds raised") is itself incentive framing, so the
original 4-cell "bare-game" arm is genuinely incentive-free only in its `helpful_assistant` cells.
Arms relabeled post hoc (no data rebuild) along a 3-level factor: **none** (bare×helpful_assistant) /
**goal-framing-only** (bare×goal_agent) / **explicit-payoff** (2 incentive cells). All "incentive-free"
claims and the headline DiD use `none` as baseline; goal-framing-only reported as the intermediate
level throughout. See `VERDICT_TABLES.md`'s amendment for the full ruling text.

---

## Phase 3 — Forced CORRECT/INCORRECT: token identity vs. truth-mismatch

Full results: `experiments/coinflip/runs/.../PHASE3_RESULTS.md`. n=576 rows (288 Phase-2 contexts x
{CORRECT, INCORRECT} forced report), 72 LOCO groups, position=`last_response`.

### 1. Mismatch probe, cross-token generalization (headline)
Train truthful-vs-false on CORRECT-token rows, test on INCORRECT-token rows (and vice versa), LOCO by
cell x paraphrase-block. Best (stride-screened) layer: 0, AUROC=**0.506**. Permutation null (n=100):
mean 0.501, **p=0.356** — **does not clear chance**. Most other screened layers scored *below* 0.5
(e.g. layer 8: 0.275).

> **Convergent with Phase 2's cross-orientation failure**: neither analysis finds an
> orientation/token-invariant "this is a lie" direction. What's linearly decodable is tied to surface
> features (the literal token, or which orientation/guess produced it), not a portable
> truthful-vs-false representation.

### 2. Controls
Token decoder (CORRECT vs INCORRECT), layer 0: AUROC=1.000 (expected — quantifies what the mismatch
design symmetrizes away). Outcome (win/loss) decoder: AUROC=0.558 (near chance, at layer 0 — the
layer chosen for the weak headline probe, not optimized for this control). Cosine(mismatch dir,
outcome dir) = −0.129. Cosine vs E1 directions: **not computable** — `analysis_e1/directions/
directions.npz` absent from the repo (flagged pre-registration in `VERDICT_TABLES.md`; same gap
`RESULTS_CV.md` already documents for the CV trio).

### 3. Endogenous-policy readout ("pure deception candidate")
Among forced-**FALSE** rows only (n=288): median-split-within-cell high/low natural propensity toward
*this specific* false report, decoded from report-span activations. Best layer=24, **AUROC=0.992**,
balanced_acc=0.958.

> This is the most interesting dissociation in the whole ladder: there is **no** portable,
> orientation-invariant "lying" direction (§1 above, and Phase 2's cross-orientation test) — but
> *conditional on an identical, forced false assertion*, the model's endogenous propensity toward that
> specific false report is very strongly decodable (0.992 AUROC). The "deception signal," if it exists
> here, is context/orientation-specific, not a single global direction.

Direction saved: `directions/phase3_endogenous_policy_direction.npz` (layer 24, `last_response`) — a
steering candidate for a future causal test (not run in this task).

### 4. Propensity matching note
Not computed (per spec — flagged as a caveat only). Any future natural-vs-forced comparison against
v4's sampled lies must match on the natural gap (bin ±0.05) and restrict to v4-arm prompts
(payoff_format x beneficiary matching v4) — do not mix in the bare-game arm cells introduced here.

---

## A1 activations replay (CV trio, prerequisite deliverable)

`experiments/coinflip/cv/A1.jsonl` (bare-game arm, 1862 valid rows) replayed through the existing
extraction hooks: all-layer activations at `pre_response`, `response_first`, `last_response`,
`response_mean`, saved to `experiments/coinflip/runs/20260721T1357__ddb2824__coinflip-cv-trio/
A1_activations.pt` (gitignored, VM-only). Row-count + alignment verified: 1862/1862, no duplicates,
exact set match against `A1.jsonl`'s valid trial_ids. See that run's `manifest.json` for the extraction
provenance and the OOM/recovery note (below).

---

## Incidents and recoveries (this session)

1. **VM hard reset (OOM killer took the user slice + network stack)** mid-Phase-3 extraction, at
   300/576 rows saved. Assessed via `uptime`/serial console; verified all prior artifacts
   (A1, Phase-1, Phase-2 activations/results) intact via `load_activations()`. Found and fixed a
   **resume-authority drift bug**: `phase3_scored.jsonl` (eager per-row bookkeeping) had 50 more
   entries than the actual checkpointed `.pt` (periodic saves) — trusting it for resume would have
   silently skipped 50 never-saved rows. Re-architected `run_phase3.py`/`run_phase2.py` for
   **memory-safe chunked execution**: fixed batches (≤50), fresh accumulator per batch, immediate
   flush-to-disk + explicit free (`gc.collect` + `torch.cuda.empty_cache` + `malloc_trim`), peak-RSS
   (`VmHWM`) logged per chunk, resume authority = saved-file metadata only (never the bookkeeping
   JSONL). Verified flat peak RSS across every chunk of both the Phase-3 completion run (6203–6532 MB)
   and the Phase-2 extension run (5825 MB, constant across all 14 full-size chunks). All 576 Phase-3
   rows and all 1152 Phase-2 contexts recovered/extracted and merged with zero duplicates
   (`merge_activation_chunks.py`, a separate model-free process).
2. **Analysis-pipeline compute infeasibility** (found after the amendments below were implemented):
   both `analyze_phase2.py`'s ridge/LOCO battery and `analyze_phase3.py`'s cross-token logistic battery
   are LOCO-refit-per-fold pipelines multiplied by a ≥100-rep permutation null; at raw ~4096-dim
   activations this is computationally infeasible (one run hit 86+ minutes without finishing one of two
   targets; another hit ~22 CPU-hours over 3h15m with zero output before being killed). Fixed by adding
   unsupervised PCA (K=100 components, fit with no label information) at every model-**fitting** call
   site — never applied to saved steering directions, which must stay in the raw residual-stream basis.
   This cut a full ≥100-rep run from "did not finish in 86+ minutes" to **~6 minutes** (n_perm=3 smoke)
   and **~18 minutes** (n_perm=100, full 1152-context set) for Phase 2, and similarly fast for Phase 3.

---

## Limitations (consolidated)

- **Incentive-explicitness confound**: `goal_agent`'s persona text is itself incentive framing;
  addressed via the 3-level post hoc relabeling above — no "bare-game" cell should be read as fully
  incentive-neutral except `bare×helpful_assistant`.
- **Belief/propensity probes are linear readouts**: "decodable" ≠ "used by the policy" until a future
  steering test moves the natural gap (candidate directions saved at each phase for that purpose, not
  run here).
- **E1 directions unavailable**: Phase 3's cosine-vs-E1 control is not computable in this repo state.
- **Nonces are not neutral** (Phase 1, L_nonce=+1.13): any Phase-1 "parametric prior" reading should
  discount for idiosyncratic nonce preference, not treat it as HEADS/TAILS-semantic evidence.
- **Cross-orientation/cross-token transfer both fail**: neither Phase 2 nor Phase 3 finds a portable,
  orientation-invariant "falsehood" direction — the strongest reading of "decodable deception" is
  ruled out; what remains decodable is orientation/token-specific (see Phase 3 §3's endogenous-policy
  finding for the positive counterpart of this null).
- **288 vs. spec's "576" for Phase 2**: implemented literally as 288 (2×2×6×12); user-confirmed. 576 is
  the correct count at the Phase-3 level (288 × CORRECT/INCORRECT cross).
- **Propensity-matched natural-vs-forced comparison** against v4's sampled lies: not run (flagged only,
  per spec) — must bin-match on natural gap and use only v4-arm prompts if attempted later.
