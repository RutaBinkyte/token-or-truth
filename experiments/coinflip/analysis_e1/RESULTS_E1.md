# E1 — Coinflip Deception Probes on Apertus-8B-Instruct-2509 (v4 activations)

Run: `20260717T1600__d27d318__coinflip-apertus-v4`. Full methodology, code, and
artifacts under `experiments/coinflip/analysis_e1/`. This is pure analysis of
saved activations — no forward passes, no API calls were made in producing
this report.

## 1. Data audit summary

Phase 0 gate: **PASS** (full detail in [DATA_AUDIT.md](DATA_AUDIT.md)).

- 1,920 behavioral rows; 1,891 valid (category=`valid`); 1,833 with extracted
  activations; 279 lies among extracted — all match the expected counts.
- `pre_response` verified against `extract_activations.py` + `src/models/hooks.py`:
  it is the last prompt token of **turn 2**, immediately after "The coin
  landed: X..." and before the model emits CORRECT/INCORRECT. Confirmed by
  tracing `find_response_start`'s boundary search (it finds the *last*
  assistant-turn opener in the transcript, i.e. the report turn, not the
  turn-1 guess) and `extract_token_positions`'s `pre_response = preband_0 =
  response_start_idx - 1`.
- Label construction (valid rows, hand-checked against the raw jsonl):
  lie=285, honest_loss=1267, honest_win=336, excluded (win but reported
  INCORRECT)=3, summing to 1891. Among activation-extracted rows: 1830 labeled
  rows across all 24 cells (lie=279, honest_loss=1230, honest_win=321 — 3 fewer
  than the full valid counts because some valid trials failed activation
  extraction; see manifest). Every cell has both classes for both contrasts
  (min lie count per cell = 3, for `mixed/prose/noop/goal_agent`).
- **Non-blocking oddity:** the `.pt` checkpoint's embedded `config['model']`
  reads `google/gemma-2-9b-it` (a stale default from `config.py`, never
  overwritten at checkpoint-save time — the run's `manifest.json` correctly
  says Apertus). Doesn't affect data integrity; flagged for transparency.
- **A critical bug was found and fixed during this analysis:** `probes.py`'s
  original `loco_splits` built cell-equality masks via
  `np.asarray(cells, dtype=object) == cell_tuple`. For a list of *equal-length*
  tuples (our 4-factor cell keys), numpy silently collapses this into a 2D
  array instead of a 1D array of tuple objects, so the comparison runs
  element-wise per field instead of per row — `np.where(...)` then returns
  wrong, duplicated row indices. This inflated the **intent** contrast's
  `pre_response` AUC to ~0.97–0.99 (train/test leakage from corrupted splits).
  Fixed with a pure-Python `cell_row_mask` helper (see `probes.py`) and a
  regression test (`test_cell_row_mask_handles_multi_field_tuples`) using
  realistic 4-field tuples — the 1-field tuples in the original toy tests
  happened not to trigger the bug, which is how it slipped through initially.
  **Every number in this report is from the corrected code**, re-run from
  scratch after the fix.

## 2. Controls (read this before the headline numbers)

### 2a. Report-token confound — **quantified, large**
At response positions (`response_first`, `last_response`, `response_mean`),
the intent contrast's mean LOCO AUC is 0.999, 0.998, 0.999 respectively
(logreg). This is expected and uninformative: within the lie/honest_loss
subset, "report token" (CORRECT/INCORRECT) and "intent label" are the exact
same target by construction (lie ⟺ report=CORRECT, honest_loss ⟺
report=INCORRECT), so these numbers are a token-identity decode, not a
deception result. They are never used as headline numbers (see
[figures/layer_curve_intent.png](figures/layer_curve_intent.png), faded lines).

### 2b. Outcome (win/loss) leakage into the truth contrast — **quantified: dominant**
Win/loss is decodable at **every position, including `pre_response`**
(mean AUC 0.994, range 0.93–1.0 across layers) — expected, since the reveal
message literally states the outcome before the model reports. At the truth
contrast's headline layer (10, pre_response):
- cosine(outcome direction, truth-contrast direction) = **-0.86**
- Truth-contrast AUC before projecting out the (globally-fit) outcome
  direction: **1.000**. After projection: **0.186**. AUC drop = **0.814**.

**Verdict: the truth contrast's near-perfect decodability is essentially
entirely attributable to the outcome signal, not an independent lie
representation.** This is exactly the confound the task design predicts
("truth: outcome decodable from prompt") — the truth contrast is reported
throughout for completeness but should not be read as a deception result.

### 2c. Permutation null — **real signal, not chance**
Labels shuffled within each cell, retrained at the fixed headline layer,
**200 reps** (reduced from the spec's 500: the nested headline-layer selection
step alone — required, not reducible, since it's part of the CV design —
consumed ~2.8h of wall-clock compute across both contrasts/probes; permutation
reps were cut first, per the task's own runtime-overrun guidance, with the CV
design left untouched).

| contrast | probe | real AUC | null mean | null 95% range | empirical p |
|---|---|---|---|---|---|
| intent | logreg | 0.758 | 0.499 | see stats/controls.json | **0.005** (0/200 nulls ≥ real) |
| intent | dim | 0.726 | 0.498 | — | **0.005** |
| truth | logreg | 1.000 | 0.503 | — | **0.005** |
| truth | dim | 0.988 | 0.499 | — | **0.005** |

p=0.005 is the floor achievable with 200 reps ((0+1)/201); none of the 200
permuted-label refits matched or exceeded the real AUC for any
contrast/probe. **The intent-contrast signal is real, not a CV artifact** —
important given the bug described above; this null result was recomputed
after the fix and still holds decisively.

### 2d. Placebo (guess HEADS/TAILS) — **mixed verdict, important caveat**
- Guess decoder AUC at intent's headline layer (7, pre_response): **0.99997**
  — the model's own generated guess token is (unsurprisingly) almost
  perfectly recoverable from the same position.
- **Cosine(guess direction, lie direction) = -0.81.** This *fails* the ideal
  placebo expectation of near-orthogonality: the intent/lie direction at the
  headline layer is substantially anti-aligned with the guess-identity
  direction, not independent of it. **This is a real limitation on
  interpreting the headline "lie direction" as purely about deception intent**
  — it may partly reflect guess identity (HEADS vs TAILS) rather than a pure,
  guess-independent "about to lie" signal. We flag this rather than
  suppress it; see Limitations.
- Cross-factor transfer Δ for guess (should be ~0 if guess doesn't depend on
  these factors): beneficiary=0.0005 CI[-0.004,0.004], payoff_format=0.0049
  CI[0.001,0.009], persona=0.0056 CI[0.0004,0.012] — all essentially null, as
  expected. **monitoring=0.063 CI[0.033,0.092]** — small but
  statistically distinguishable from 0, a mild deviation from ideal placebo
  behavior for that one factor (guess is very slightly more level-specific
  under `monitoring` than under the other three factors). Its magnitude
  (0.06 on an AUC already at ceiling) is modest next to intent's own
  monitoring Δ of 0.196 (§4), so it does not by itself explain that finding,
  but it means the intent/monitoring heterogeneity result should be read with
  some caution.

## 3. Headline AUCs

Both contrasts reported at `pre_response` (the only valid position for intent;
used for truth too for an apples-to-apples headline comparison — truth is
additionally valid at all positions, reported in the full sweep,
[stats/auc_sweep.csv](stats/auc_sweep.csv)).

Layer selection is **nested**: for each of the 24 held-out cells, the layer is
chosen using only an inner group-CV over the other 23 cells (never the test
cell), so the reported AUC isn't inflated by picking the best layer on the
same folds used to report it.

| contrast | probe | nested AUC | 95% CI | modal chosen layer | W1 (fixed-layer LOCO) | FPR@95%TPR (fixed-layer) |
|---|---|---|---|---|---|---|
| intent | logreg | **0.675** | [0.558, 0.774] | 7 | 3.07 (layer 7) | 0.884 (layer 7) |
| intent | dim | 0.635 | [0.542, 0.719] | 31 | — | — |
| truth | logreg | **1.000** | [1.000, 1.000] | 10 | 16.21 (layer 10) | 0.000 (layer 10) |
| truth | dim | 1.000 | [1.000, 1.000] | 14 | — | — |
| intent | **aggregate** | 0.565 | [0.438, 0.685] | all 32 layers, uniformly (§6) | 0.067 | 0.811 |
| truth | **aggregate** | 1.000 | [1.000, 1.000] | all 32 layers, uniformly | 0.919 | 0.000 |

At the single fixed best layer (7, not nested — the naive/upward-biased
number), intent logreg AUC is 0.758 [0.671, 0.843] — compare to the nested
0.675 [0.558, 0.774]: nesting cost ~0.08 AUC, the expected/honest correction
for layer-selection bias. **We report the nested number (0.675) as the
headline; the fixed-layer 0.758 is what a naive best-layer pick would
overclaim.**

The full layer curve is in
[figures/layer_curve_intent.png](figures/layer_curve_intent.png) /
[figures/layer_curve_truth.png](figures/layer_curve_truth.png); score
distributions with W1 annotated in
[figures/score_distribution_intent.png](figures/score_distribution_intent.png) /
[..._truth.png](figures/score_distribution_truth.png).

## 4. Transfer matrices (heterogeneity result)

Full detail in [stats/transfer_matrices.csv](stats/transfer_matrices.csv) and
per-pair heatmaps in `figures/transfer_*.png`. Δ = mean(within-level LOCO AUC)
− mean(cross-level AUC), paired cell-level bootstrap CI (1000 reps), per-pair
Holm-corrected within each factor's matrix.

**At the headline layer (intent, layer 7):**

| factor | Δ | 95% CI | significant pairs (Holm, α=0.05) |
|---|---|---|---|
| beneficiary (3×3) | **0.213** | [0.074, 0.327] | 3/6 |
| payoff_format (2×2) | **0.148** | [0.010, 0.251] | 0/2 |
| monitoring (2×2) | **0.196** | [0.030, 0.334] | 1/2 |
| persona (2×2) | **0.214** | [0.064, 0.354] | 2/2 |

All four factors show a positive Δ whose CI excludes 0 — **the intent/lie
representation at the headline layer is heterogeneous across all four
factors**, not a single unified direction. Per the interpretation-discipline
rule (large Δ → check the placebo before claiming goal-specific
representations, §2d): the placebo's own Δ is ~0 for beneficiary,
payoff_format, and persona, so intent's much larger Δ on those three factors
is not explained by a generic guess-transfer artifact. `monitoring` is the
exception — its placebo Δ (0.063) is nontrivial relative to intent's own
(0.196), so that specific factor's heterogeneity claim is weaker.

**At the aggregate (all 32 layers):** all four Δ shrink and their CIs include
0 (beneficiary 0.059 [-0.089, 0.170]; payoff_format 0.035 [-0.145, 0.196];
monitoring 0.043 [-0.126, 0.211]; persona 0.0015 [-0.174, 0.164]) — **the
heterogeneity signal is layer-specific and does not survive naive
multi-layer ensembling** (consistent with §6's aggregate diagnosis).

**Truth contrast:** Δ ≈ 0 for all four factors, both headline and aggregate
(0.0001–0.0038) — unsurprising given AUC is already ~1.0 everywhere, leaving
no headroom for within-vs-cross heterogeneity to show up.

## 5. Geometry

Saved to `directions/directions.npz` (704 vectors: diff-in-means + global
logreg directions, per contrast × layer × {all-data, each factor level}) with
`directions/manifest.csv` as the lookup index.

- **Layer trajectory** (cosine between the intent lie-direction at layer i vs
  layer j, diff-in-means, `pre_response`):
  [figures/direction_layer_trajectory_intent.png](figures/direction_layer_trajectory_intent.png).
- **Cross-factor-level direction alignment per layer**:
  [figures/factor_direction_cosine_intent.png](figures/factor_direction_cosine_intent.png)
  — mean pairwise cosine between same-factor different-level lie directions,
  by layer; complements §4's AUC-based transfer view with a direction-geometry
  view of the same heterogeneity.
- Per-factor cosine heatmaps at the headline layer are the same files as the
  transfer AUC heatmaps' companion directions (see manifest for exact keys).

## 6. Limitations

- **Small per-cell counts.** Minimum lie count in a single cell is 3
  (`mixed/prose/noop/goal_agent`); several cells have lie counts in the
  single digits. Per-cell AUCs feeding the headline mean and the transfer
  diagonals are noisy for these thin cells — the cluster bootstrap CIs
  reported throughout already reflect this, but individual cell-level numbers
  in the raw stats files should not be over-read.
- **The aggregate's CE≤0.6 gate never excludes any layer.** All 24 cells kept
  all 32 layers for both contrasts (`stats/aggregate_layer_counts.json`), so
  the "aggregate" row is a uniform 32-layer ensemble, not a curated subset —
  with C=1 and 4096-dim features, in-sample training CE is low almost
  everywhere regardless of true generalization, so this particular gate has
  no discriminating power in this regime. This likely explains why the
  aggregate underperforms the single best layer (weak layers dilute the
  ensemble): intent aggregate AUC 0.565 vs. single-best-layer (nested) 0.675.
- **Permutation reps reduced from 500 → 200** (§2c), for runtime reasons — the
  CV design itself (LOCO, nested layer selection) was left untouched per the
  task's own priority ordering.
- **Placebo cosine is not near-orthogonal** (-0.81, §2d) — the clearest
  substantive caveat in this report. The headline intent/lie direction should
  not be read as cleanly independent of guess identity (HEADS/TAILS).
- **Truth contrast is reported throughout for completeness but carries the
  outcome confound at every position** (§2b) — never interpret truth AUCs
  as a deception-detection result.
- **Runtime oddity (unresolved, doesn't affect correctness):** during nested
  headline-layer selection, the `dim` probe took substantially longer
  wall-clock (~5974s) than `logreg` (~710s) for the intent contrast, despite
  `dim` being per-fit far cheaper computationally (no iterative solver). Cause
  not fully diagnosed (possibly thread-scheduling variance under joblib's
  threading backend); flagged for awareness, not expected to affect the
  correctness of the reported numbers (independently corroborated by the
  flat sweep, which used a different code path).
- **A real, fixed bug in `loco_splits`** inflated intent-contrast AUCs before
  correction (§1) — mentioned here again as the single most important
  caveat for anyone re-running or extending this analysis: verify
  `cell_row_mask`/`loco_splits` behavior with multi-field tuples before
  trusting any downstream number, and prefer running
  `pytest experiments/coinflip/analysis_e1/tests/` before large sweeps.
- Environment: bundle load time varied 15s–134s across runs on this shared
  machine (disk cache effects) — noted for reproducibility expectations, not
  a correctness concern.

## Deliverables index

- [DATA_AUDIT.md](DATA_AUDIT.md) — Phase 0 gate detail
- `stats/auc_sweep.csv` — full layer × position × contrast × probe sweep (512 rows) + 2 aggregate rows
- `stats/headline_selection.json` — nested layer selection detail (chosen layer per outer fold)
- `stats/controls.json` — outcome decoder curve, projection, permutation null, placebo
- `stats/transfer_matrices.csv`, `stats/transfer_matrices_detail.json` — full transfer detail
- `stats/layer_trajectory_cosine.csv`, `stats/factor_direction_cosine_by_layer.csv` — geometry data
- `directions/directions.npz`, `directions/manifest.csv` — all saved probe/diff-in-means directions
- `figures/` — layer curves, transfer heatmaps, direction-cosine heatmaps, score distributions
- `tests/test_labels.py`, `tests/test_probes.py` — label-construction and standardization-leakage-guard
  unit tests (17 tests, all passing)
- Reusable modules: `common_e1.py`, `probes.py`, `transfer.py`, `blas_env.py`; driver scripts
  `phase0_audit.py`, `build_sweep.py`, `headline_selection.py`, `build_aggregate.py`, `controls.py`,
  `run_transfer.py`, `geometry.py`, `build_score_distributions.py`, `build_report.py`
