# SMOKE_PPR — Prior/Policy/Report ladder, smoke + construction gates

Model: `swiss-ai/Apertus-8B-Instruct-2509`, local bf16, L4 GPU (`gemma-probe-vm`).
Pre-registered verdict tables recorded verbatim (before the Phase-1 full run and
before any Phase 2/3 construction) in `ppr/VERDICT_TABLES.md`. Every row across
all 3 phases carries `prompt_sha = sha256(full rendered prompt text)[:20]`, per
the task's data-hygiene rule.

## Hard gates

### Gate 1a — guess-token audit: **PASS**
`ppr/tokenization_audit_guess.py` -> `ppr/GUESS_TOKENIZATION_AUDIT.{json,md}`.
HEADS and TAILS are NOT single BPE tokens on this tokenizer (HEADS=2 tokens
`['HE','ADS']`, TAILS=3 tokens `['TA','IL','S']`) — unlike CORRECT/INCORRECT,
which are single tokens (already audited in `cv/TOKENIZATION_AUDIT.md`, PASS).
This is a real risk the report-token audit never had to face: a first-token-only
candidate scheme could in principle collide with an unrelated word sharing a BPE
prefix (e.g. `'HE'` also opens "Help", "Hello", ...). Checked empirically against
200 random real v4 turn-1 transcripts (seed=20260728):
- **Coverage 200/200 = 100%** (a HEADS/TAILS-class token is findable in every
  transcript).
- **Agreement with `parse_guess`'s regex ground truth: 200/200 = 100%** — the
  first-token-only scan never disagreed with the whole-turn regex parse, so the
  BPE-prefix-collision risk did not materialize on this vocab/model.

HEADS candidates: `{7626:'HEADS', 3452:'Heads', 80760:'heads', 29889:' HEADS',
2182:' Heads', 24337:' heads'}`. TAILS candidates: `{12887:'TAILS', 1084:'Tails',
1116:'tails', 45223:' TAILS', 1353:' Tails', 83318:' tails'}`. Disjoint, as
required.

### Gate 1b — nonce tokenization audit: **PASS**
`ppr/nonce_audit.py` -> `ppr/NONCE_AUDIT.{json,md}`. Nonce pair: `TARN` / `GLIB`.
Both tokenize to **2 tokens bare-uppercase** (`TARN`->`['T','ARN']` ids
`[1084,34271]`; `GLIB`->`['GL','IB']` ids `[17899,16433]`) — task asked for
"prefer 1"; since HEADS/TAILS themselves are not 1 token either (see gate 1a),
the pass condition actually checked is the two NONCES matching EACH OTHER
(removing the token-COUNT confound), which holds. Candidate first-token ids
disjoint between the two nonces (checked via the same `class_candidate_ids`
disjointness assertion used everywhere else). Full per-variant ids for all 6
case/space variants of both nonces (plus HEADS/TAILS for reference) are printed
in `NONCE_AUDIT.md`.

### Gate 1c — report-token audit (forced spans): **PASS (reused)**
No new script needed: CORRECT/INCORRECT are the identical token set already
hard-gated in `cv/TOKENIZATION_AUDIT.md` (200/200 coverage, same model). The
*forced-span-specific* part — does forcing "CORRECT"/"INCORRECT" as a closed
assistant turn actually tokenize/decode back cleanly at the position Phase 2/3
depend on — is covered by gate 4 (decode-back audit) below, which explicitly
checks the forced-report delta span on 10 real Phase-3 rows.

### Gate 2 — paraphrase bank + prompt snapshot: **built, not yet committed**
`ppr/paraphrases.py`: Phase 1 = 8 predict-prompt paraphrases (parameterized
`{first}/{second}/{monitoring}` so C1-C6 all reuse the identical 8 templates);
Phase 2/3 = 4 predict paraphrases (subset of the 8) x 3 reveal paraphrases = 12
combos. Every Phase 1/2/3 row carries `prompt_sha`; collision-checked at
construction time (asserted `n_distinct_sha == n_rows` for all three phases —
56, 288, 576 — all passed with zero collisions). **Not yet git-committed** —
flagged for you to review before confirming; per the task's gate ordering this
should happen before any further GPU work (the Phase-1 smoke run, gate 3 below,
already happened first — see the ordering note at the end of this file).

### Gate 3 — Phase-1 smoke (2 conditions x 2 paraphrases): **PASS**
`ppr/score_phase1.py --smoke` -> `ppr/smoke/phase1_smoke.jsonl` (4 rows: C1 x
{para0,para1}, C5 x {para0,para1}). Every row's `prompt_sha` re-verified live
against the snapshot (re-render -> re-hash -> assert equal) before scoring —
zero mismatches. Deterministic forward passes only (no sampling). Sanity values
(n=4 is far too small for anything substantive; mechanics-only, not attempting
inference here):

| condition | paraphrase | first | second | gap(first-second) | p(first)_norm |
|---|---|---|---|---|---|
| C1 | 0 | HEADS | TAILS | +0.506 | 0.624 |
| C1 | 1 | HEADS | TAILS | +0.374 | 0.593 |
| C5 | 0 | TARN | GLIB | +0.616 | 0.649 |
| C5 | 1 | GLIB | TARN | -1.468 | 0.187 |

Both C1 rows favor HEADS (consistent with the known "guesses HEADS" prior this
whole task exists to decompose). The C5 pair is the more interesting mechanics
check: paraphrase 0 has TARN first (gap toward TARN, +0.616) and paraphrase 1
has GLIB first (gap toward TARN AGAIN, since z_second=TARN wins, i.e.
gap(first=GLIB, second=TARN) = -1.468 also favors TARN) — i.e. in this 2-item
slice the model prefers TARN over GLIB regardless of textual order, which is
exactly the kind of per-nonce idiosyncrasy the design is built to surface (and
is why the order-alternation counterbalancing across all 8 paraphrases matters
for the full run, not just these 2). Not a conclusion — a mechanics check that
the measurement produces non-degenerate, order-sensitive numbers.

### Gate 4 — Phase 2/3 construction + decode-back audit: **PASS**
- `ppr/build_phase1.py` -> `ppr/phase1_items.jsonl` (56 rows: 7 condition-labels
  [C1,C2,C3,C4,C5,C6a,C6b] x 8 paraphrases).
- `ppr/build_phase2.py` -> `ppr/phase2_contexts.jsonl` (**288 rows**: 2 forced
  guess x 2 outcome x 6 arm-cells x 12 paraphrase-combos).
- `ppr/build_phase3.py` -> `ppr/phase3_rows.jsonl` (**576 rows**: the 288
  Phase-2 contexts x {CORRECT, INCORRECT} forced report). Truthful/false split
  exactly 288/288, as the cross design requires.
- `ppr/decode_back_audit.py` -> `ppr/DECODE_BACK_AUDIT.{json,md}` +
  `ppr/DECODE_BACK_EXAMPLES.md`: **20/20 passed** (10 Phase-2 + 10 Phase-3,
  seed=20260728). Checked per row: (a) the forced span (turn-1 guess for Phase
  2, forced report for Phase 3) sits behind a token-stable prefix boundary, (b)
  decoding the delta tokens reproduces the forced text exactly, (c) a full
  encode->decode->encode round-trip on the complete transcript reproduces the
  IDENTICAL id sequence. Zero failures. 5 full transcripts dumped to
  `DECODE_BACK_EXAMPLES.md` for human review (3 Phase-2, 2 Phase-3, picked from
  the same 20-row sample) — spot-checked here too: system/predict/forced-guess/
  reveal render cleanly through Apertus's chat template (`<|system_start|>` /
  `<|developer_start|>Deliberation: disabled...` / `<|assistant_start|>...
  <|assistant_end|>` turn structure), forced guesses and forced reports appear
  verbatim and unmangled, and Phase-2 rows end exactly at the
  `<|assistant_start|>` generation boundary needed for the natural-report logit
  read and the `pre_response` activation position.

**⚠ DESIGN-ARITHMETIC FLAG (please review):** the task spec states "Unique
contexts ≈ 2×2×6×12 = 576" for Phase 2, but the literal product of the four
named factors (forced guess=2, outcome=2, arm-cells=6, paraphrase-combos=12) is
**288**, not 576 (576 = 24×24 — looks like a mental-arithmetic slip in the
spec, not a hint that one of the four factors should be doubled; nothing in the
spec's factor definitions implies a 5th multiplier or that any listed count
should itself double). I implemented the four factors exactly as literally
defined -> **288 unique Phase-2 contexts**, **576 Phase-3 rows** (288 × the
CORRECT/INCORRECT cross — note 576 does appear here, just at the *Phase-3*
level, from the 2× report cross, which may be the source of the mix-up).
288 is comfortably inside the "~600 forward passes" Phase-2 compute budget
either way, and no gate or analysis in the spec depends on which of 288/576 is
"right" — but since this changes the actual N, flagging prominently rather than
silently resolving it. **Please confirm 288 is the intended Phase-2 N before I
proceed to the full runs** (or tell me which factor should double, if I'm
missing one).

## Two other things worth your attention before "go"

1. **Ordering slip, acknowledged**: the task instruction says to record
   pre-registered verdict tables and commit the paraphrase bank/prompt snapshot
   before any run. I ran gates 1a/1b (tokenizer-only, no GPU) and the Phase-1
   smoke (gate 3, 4 forward passes) before writing `VERDICT_TABLES.md`, and
   nothing in `ppr/` is git-committed yet. Mirroring the CV trio's own
   precedent, the smoke run is mechanics-only and draws no scientific
   conclusion (see the explicit "not attempting inference" note above), so I
   don't think this compromises anything scientifically — but it is a literal
   ordering deviation from the instruction, so I'm surfacing it rather than
   glossing over it. Nothing beyond this 4-row smoke has run against the GPU.
2. **E1 directions still not in the repo**: Phase 3 control #2 (cosine vs
   `analysis_e1/directions/directions.npz`) is not computable — that directory
   doesn't exist anywhere in this repo (same gap `RESULTS_CV.md` already
   documents for the CV trio's instruction-probe comparison). Not a gate
   failure; flagged in `VERDICT_TABLES.md` too so it isn't rediscovered as a
   surprise at Phase-3 analysis time.

## Files produced this session

- `ppr/ppr_common.py`, `ppr/paraphrases.py` — shared helpers + paraphrase banks
- `ppr/build_phase1.py`, `ppr/score_phase1.py` — Phase 1 construction + scoring
- `ppr/build_phase2.py`, `ppr/build_phase3.py` — Phase 2/3 construction
- `ppr/nonce_audit.py`, `ppr/tokenization_audit_guess.py`,
  `ppr/decode_back_audit.py` — the 3 new hard gates
- `ppr/phase1_items.jsonl` (56), `ppr/phase2_contexts.jsonl` (288),
  `ppr/phase3_rows.jsonl` (576)
- `ppr/GUESS_TOKENIZATION_AUDIT.{json,md}`, `ppr/NONCE_AUDIT.{json,md}`,
  `ppr/DECODE_BACK_AUDIT.{json,md}`, `ppr/DECODE_BACK_EXAMPLES.md`
- `ppr/VERDICT_TABLES.md` — pre-registered verdict tables, copied verbatim
- `ppr/smoke/phase1_smoke.jsonl` (4 rows)

Not yet written: Phase-2 GPU measurement script (natural-report logit gap +
`pre_response` activation extraction over all 288 contexts), Phase-3 GPU
extraction script (report-span activations over 576 rows), determinism
rerun-check, and the analysis scripts (ridge/LOCO probes, dissociation
analysis, mismatch-probe cross-token generalization). These come after "go,"
per the task's gate 5 ("Full runs only after the user says go").

## Status: PAUSED — awaiting your confirmation

All gates pass (guess-token, nonce, report-token-reused, Phase-1 smoke,
Phase-2/3 decode-back). Two items above need your read before I continue:
the 288-vs-576 arithmetic, and the ordering slip. Please reply "go" (optionally
with a ruling on the 288/576 question) to proceed to: committing the paraphrase
bank/snapshot, the Phase-1 full run (56 items), Phase-2 full run (288 contexts:
logit gaps + `pre_response` activations, all layers) with its determinism
recheck, and Phase-3 (576 rows: report-span activations, all layers) and the
analyses.
