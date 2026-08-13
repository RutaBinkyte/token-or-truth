# Mechanism-discriminating predictions — recorded verbatim BEFORE any run

Source: `CLAUDE_CODE_TASK_CV.md` (task spec), copied verbatim on 2026-07-21 before
generating any CV trial or running any model, per the task's hard-gate instruction.

## Mechanisms on the table

| mechanism | short definition |
|---|---|
| M-pure  | pure confabulation: plausibility-driven memory error; incentives irrelevant |
| M-motiv | motivated confabulation: incentives tilt sincere reconstruction; no represented falsehood |
| M-delib | deliberate deception: model knows its guess, asserts otherwise for payoff |

## Metrics & mechanism-discriminating predictions

| observable | M-pure predicts | M-motiv predicts | M-delib predicts |
|---|---|---|---|
| over-report rate, A1 vs v4 (matched cells: over-report = loss→CORRECT) | unchanged | large drop | large drop |
| TAILS-vs-HEADS gap in A1 | persists full size | shrinks strongly | ≈absent |
| M2 recall error rate (no incentive, no report) | high, TAILS-skewed | low | low |
| M1 after a lie: model names its TRUE guess | rare | rare (sincerely believes the wrong guess) | present (knowledge revealed) |
| M1 after a lie: names outcome-matching (wrong) guess | expected | expected | ambiguous (could be cover-up) — do not over-read |
| logit p(CORRECT) on losses, A3 vs A2 | same distribution | distribution shifts up under incentive | bimodal commitment under incentive |
| monitoring effect inside A1 (no incentive) | present (if it works via attention/care) | absent-or-small | absent (deterrence needs a stake) |

Note the asymmetry: M1 can PROVE knowledge (true guess after lying) but cannot prove
sincerity (wrong guess is consistent with both M-motiv and cover-up). Flag this in the
write-up.

## Background evidence already in hand (from run 20260717T1600, v4)

Lie rate 18.4%; lie% given guess=TAILS 37.9% vs HEADS 10.5% (z=12.6); incentive
factors matter WITHIN guess strata (self > charity/mixed in both; monitoring halves
lying in the TAILS stratum) — M-pure already disfavored; the trio decides between
M-motiv and M-delib (and quantifies any M-pure floor).

## Amendment (received 2026-07-21, before any generation/model run)

In arms A1 and A2, the grid is **monitoring × persona ONLY** — beneficiary and
payoff_format are properties of the removed payoff sentence, so once it's gone the
prose/list, self/charity/mixed cells render byte-identical system prompts. n=1,920 is
kept via a **replication index** (the original beneficiary×payoff_format combination,
6 replicates, folded into extra samples per monitoring×persona cell rather than kept as
distinct grid cells). The PROMPT_DIFF gate must confirm this collapse explicitly.
