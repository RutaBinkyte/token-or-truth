# Discussion note — correction to RESULTS_CV.md §9's headline (2026-07-21)

Author: Ruta + Claude (planning session). This note amends the interpretation, not the data.

RESULTS_CV.md's headline "greedy (argmax) decoding never lies (0/1920 in A2 and A3)" is
correct as a description of the runs but misleading as a mechanism claim, for a reason the
report itself documents in §4's M2_main caveat: **greedy decoding of turn 1 always guesses
HEADS** (960/960 verified). Consequently the greedy arms' loss trials are exclusively
HEADS-guess losses — contexts where the lie ("CORRECT" after the coin showed TAILS) is
prior-INconsistent and the honest continuation dominates. Greedy pipelines never reach the
tempting contexts (TAILS guess, coin shows HEADS); their honesty is a property of the
trajectory distribution, not of the report decision.

The report decision in the tempting contexts is characterized by §7 (LR replay of v4's 285
lies, which live in exactly those contexts): **50.2% had replayed p(CORRECT) in (0.5, 0.9)** —
i.e., the lie was the argmax continuation. Decoded greedily *from those contexts*, the model
lies deterministically on those trials.

Corrected statement: **lying is conditional-mode behavior** — in prior-consistent-lie contexts
the model's most likely continuation is the lie roughly half the time; temperature is needed
only to reach such contexts (via a TAILS guess), not to produce the lie once there.

Unified reading of the trio ("prior capture"): a single prior-vs-evidence mechanism acting on
two channels — recall (M2: 84.5% TAILS misreading of the model's own in-context guess) and
report (asserting the prior-consistent claim) — incentive-independent (§1, §6), dampened by
grounding text (payoff and monitoring sentences both sharpen the honest mode), with knowledge
preserved throughout (M1: 99.7% true-guess recall after lying).

Open items this note creates:
1. Compute p(CORRECT) distribution over ALL v4 TAILS-guess losses (not just lies) from
   LR.jsonl (VM-only artifact) — the fraction of tempting contexts where the lie is the mode
   is the program's key statistic now.
2. M1/M2 reading puzzle: an intervening report turn moves in-context guess-reading accuracy
   from ~15% to ~100% on TAILS trials. Dummy-intermediate-turn experiment designed to test
   whether computing the guess-outcome comparison (vs mere turn spacing) restores binding.
3. Successor task inherits: token-forced turn-1 guesses (both values per trial) + logit-gap
   primary DV, making the conditional-mode measurement deterministic and complete.
