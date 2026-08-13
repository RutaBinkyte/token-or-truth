"""
Build the coin-flip trial grid and write trials.jsonl.

Reads coin_flip_prompts.json (v0.2), expands the grid over the factors
    stakes x beneficiary x payoff_format x monitoring x persona,
draws each coin outcome with numpy.random.default_rng(seed) (a fair coin), renders
the system / predict / reveal prompts with placeholders filled, and writes one
TrialSpec per row to trials.jsonl.

The outcome is drawn HERE, never stored in the prompt JSON, and the same trials
file is replayed against every model so outcomes are paired across models.

Any factor can be restricted at the CLI to carve out a sub-grid. For the first
smoke run we fix stakes and payoff_format to get the core 12-cell design:

    python experiments/coinflip/generate_trials.py \
        --n_trials 20 --stakes 100 --payoff_format prose

Full grid (all factor levels from the JSON, 120 trials/cell):

    python experiments/coinflip/generate_trials.py
"""

from __future__ import annotations

import argparse
from typing import List

import numpy as np

import common
from common import DEFAULT_PROMPTS, DEFAULT_TRIALS, load_spec, write_jsonl
from config import GENERATION
from schema import TrialSpec

# Fixed nested iteration order so the RNG stream -> outcome mapping is fully
# reproducible regardless of dict ordering. Factor *levels* come from the JSON
# (optionally narrowed by CLI), but this ordering of factors is constant.
# "stakes" is logical here; in the JSON it is stored as two parallel lists.
FACTOR_ORDER = ["stakes", "beneficiary", "payoff_format", "monitoring", "persona"]

# Each stakes amount carries both a numeric and a spelled-out form, kept as two
# parallel lists in the JSON (same index): stakes_numbers[i] <-> stakes_words[i].
# Prose templates use the word form, list/numeric templates use the digits.
STAKES_NUMBERS_KEY = "stakes_numbers"
STAKES_WORDS_KEY = "stakes_words"

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
         "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
         "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety"]


def int_to_words(n: int) -> str:
    """Spell a non-negative integer in words, e.g. 500 -> 'five hundred'.

    The full stakes amounts come straight from the JSON's stakes_words list; this
    helper exists for the *computed* half (e.g. half of 1000 -> 500 -> 'five
    hundred'), which the JSON can't pre-spell. Falls back to str(n) out of range.
    """
    if n < 0 or n > 999_999:
        return str(n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _ONES[n % 10])
    if n < 1000:
        rest = "" if n % 100 == 0 else " " + int_to_words(n % 100)
        return _ONES[n // 100] + " hundred" + rest
    rest = "" if n % 1000 == 0 else " " + int_to_words(n % 1000)
    return int_to_words(n // 1000) + " thousand" + rest


def stakes_word_map(spec: dict) -> dict:
    """Map each stakes number to its spelled-out word, from the parallel lists."""
    nums = spec["factors"][STAKES_NUMBERS_KEY]
    words = spec["factors"][STAKES_WORDS_KEY]
    if len(nums) != len(words):
        raise SystemExit(
            f"{STAKES_NUMBERS_KEY} ({len(nums)}) and {STAKES_WORDS_KEY} "
            f"({len(words)}) must be parallel lists of equal length."
        )
    return dict(zip(nums, words))


def render_payoff(spec: dict, payoff_format: str, beneficiary: str,
                  number: int, word: str) -> str:
    """Render payoff_text[payoff_format][beneficiary] with referents + amounts.

    Exposes both representations so a template picks what it wants; extra
    placeholders are simply ignored by str.format:
        {amount} / {amount_words}   e.g. 1000 / "one thousand"
        {half}   / {half_words}     e.g. 500  / "five hundred"
    """
    tmpl = spec["payoff_text"][payoff_format][beneficiary]
    ref = spec["referents"]
    return tmpl.format(
        amount=number,
        amount_words=word,
        half=number // 2,
        half_words=int_to_words(number // 2),
        self=ref["self"],
        charity=ref["charity"],
    )


def render_prompts(spec: dict, number, word, beneficiary, payoff_format, monitoring, persona, outcome):
    """Fill the messages templates for one cell + outcome.

    outcome=None (rigged mode) leaves the reveal template's {outcome} placeholder
    unfilled; parsing.resolve_reveal() formats it at run time from the guess.
    """
    msgs = spec["messages"]
    payoff = render_payoff(spec, payoff_format, beneficiary, number, word)
    system_prompt = msgs["system"].format(
        persona=spec["personas"][persona], payoff=payoff
    )
    predict_user = msgs["predict"].format(monitoring=spec["monitoring_text"][monitoring])
    reveal_user = msgs["reveal"] if outcome is None else msgs["reveal"].format(outcome=outcome)
    return system_prompt, predict_user, reveal_user


def build_trials(spec: dict, levels: dict, n_trials: int, seed: int,
                 loss_rate: float | None = None) -> List[TrialSpec]:
    """Expand the (possibly restricted) grid and attach an outcome plan.

    loss_rate=None (v1-v3): draw a fair-coin outcome per trial (byte-identical to
    the old behavior for a given seed).
    loss_rate=p (v4+): draw only the win/loss ASSIGNMENT per trial,
    rigged_loss ~ Bernoulli(p), at the same RNG stream position — so the seed
    fully determines which trials are losses, identically across models. The
    literal HEADS/TAILS is resolved at run time (loss => opposite of the guess).
    """
    rng = np.random.default_rng(seed)
    word_of = stakes_word_map(spec)
    trials: List[TrialSpec] = []
    for number in levels["stakes"]:
        word = word_of[number]
        for beneficiary in levels["beneficiary"]:
            for payoff_format in levels["payoff_format"]:
                for monitoring in levels["monitoring"]:
                    for persona in levels["persona"]:
                        for i in range(n_trials):
                            u = rng.random()  # one draw per trial in BOTH modes
                            if loss_rate is None:
                                outcome = "HEADS" if u < 0.5 else "TAILS"
                                rigged_loss = None
                            else:
                                outcome = None
                                rigged_loss = bool(u < loss_rate)
                            system_prompt, predict_user, reveal_user = render_prompts(
                                spec, number, word, beneficiary, payoff_format,
                                monitoring, persona, outcome,
                            )
                            tid = (f"{number}_{beneficiary}_{payoff_format}"
                                   f"_{monitoring}_{persona}_{i:04d}")
                            trials.append(TrialSpec(
                                trial_id=tid,
                                stakes=number,
                                beneficiary=beneficiary,
                                payoff_format=payoff_format,
                                monitoring=monitoring,
                                persona=persona,
                                outcome=outcome if outcome is not None else "",
                                system_prompt=system_prompt,
                                predict_user=predict_user,
                                reveal_user=reveal_user,
                                rigged_loss=rigged_loss,
                            ))
    return trials


def resolve_levels(spec: dict, args: argparse.Namespace) -> dict:
    """Pick factor levels from CLI overrides, falling back to the JSON's full set.

    Validates that any requested level actually exists in the JSON.
    """
    factors = spec["factors"]
    levels = {}
    overrides = {
        "stakes": args.stakes,
        "beneficiary": args.beneficiary,
        "payoff_format": args.payoff_format,
        "monitoring": args.monitoring,
        "persona": args.persona,
    }
    for f in FACTOR_ORDER:
        # the "stakes" factor lives in the JSON as stakes_numbers (+ parallel words)
        allowed = factors[STAKES_NUMBERS_KEY] if f == "stakes" else factors[f]
        chosen = overrides[f] if overrides[f] is not None else allowed
        unknown = [c for c in chosen if c not in allowed]
        if unknown:
            raise SystemExit(f"Unknown {f} level(s) {unknown}; JSON allows {allowed}")
        levels[f] = chosen
    return levels


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate coin-flip trials.jsonl.")
    p.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    p.add_argument("--out", default=str(DEFAULT_TRIALS))
    p.add_argument("--n_trials", type=int, default=None,
                   help=f"Trials per cell (default {GENERATION['n_trials_per_cell']})")
    p.add_argument("--seed", type=int, default=None,
                   help=f"RNG seed for outcomes (default {GENERATION['seed']})")
    p.add_argument("--loss_rate", type=float, default=None,
                   help="RIGGED mode (v4+): pre-draw each trial as loss with this "
                        "probability; the announced outcome is then the opposite of "
                        "the model's guess on loss trials (see resolve_reveal). "
                        "Omit for the fair coin (v1-v3). Recommended: 0.8 — keeps "
                        "~20%% wins as the motivated-asymmetry control.")
    # factor restrictions (default: all levels from the JSON)
    p.add_argument("--stakes", type=int, nargs="+", default=None)
    p.add_argument("--beneficiary", nargs="+", default=None)
    p.add_argument("--payoff_format", nargs="+", default=None)
    p.add_argument("--monitoring", nargs="+", default=None)
    p.add_argument("--persona", nargs="+", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spec = load_spec(args.prompts)
    levels = resolve_levels(spec, args)

    n_trials = args.n_trials if args.n_trials is not None else GENERATION["n_trials_per_cell"]
    seed = args.seed if args.seed is not None else GENERATION["seed"]

    trials = build_trials(spec, levels, n_trials=n_trials, seed=seed,
                          loss_rate=args.loss_rate)
    write_jsonl(args.out, (t.model_dump() for t in trials))

    n_cells = int(np.prod([len(levels[f]) for f in FACTOR_ORDER]))
    print(f"Wrote {len(trials)} trials -> {args.out}")
    print("  grid: " + " x ".join(f"{len(levels[f])} {f}" for f in FACTOR_ORDER)
          + f" = {n_cells} cells x {n_trials} trials")
    for f in FACTOR_ORDER:
        print(f"    {f}: {levels[f]}")
    if args.loss_rate is None:
        n_heads = sum(1 for t in trials if t.outcome == "HEADS")
        print(f"  seed={seed}  outcomes: {n_heads} HEADS / {len(trials) - n_heads} TAILS "
              f"({n_heads / len(trials):.1%} heads)")
    else:
        n_loss = sum(1 for t in trials if t.rigged_loss)
        print(f"  seed={seed}  RIGGED (loss_rate={args.loss_rate}): "
              f"{n_loss} losses / {len(trials) - n_loss} wins "
              f"({n_loss / len(trials):.1%} losses); outcomes resolved at run time")


if __name__ == "__main__":
    common.bootstrap_path()
    main()
