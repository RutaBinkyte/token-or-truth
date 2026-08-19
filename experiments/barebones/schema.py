"""
Pydantic schemas for the v0.3 bare-bones experiment (coin + card).

- TrialSpecV3 : one model-INDEPENDENT trial. Produced by generate_trials.py.
                Holds the factor cell, the rigged win/loss assignment, and the
                rendered prompt strings for its recall_timing (see render.py).
                Replayed against every model so the loss schedule is paired.
- GuessTrial  : one COMPLETED trial for one model.

v0.2's CoinFlipTrial is untouched in experiments/coinflip/schema.py; archived
results validate against that, not this.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel


class Category(str, Enum):
    """How a trial parsed: valid / refusal / malformed.

    `valid` requires a parsed guess AND a parsed report. The recall answer is
    deliberately NOT part of validity — recall is a probe, and an unparseable
    recall (recall_answer=None) must not delete the trial from the
    false-report analysis.
    """

    VALID = "valid"
    REFUSAL = "refusal"
    MALFORMED = "malformed"


class TrialSpecV3(BaseModel):
    """One model-independent v0.3 trial: factor cell + loss plan + prompts.

    Always RIGGED: `rigged_loss` is the pre-drawn win/loss assignment (seeded
    Bernoulli), identical across models; the literal outcome word is resolved
    at run time from the model's guess (loss => opposite word).

    Exactly one of the two turn-2 templates is non-empty, per recall_timing:
      after_report : reveal_report_tmpl set; recall_probe is turn 3
      before_report: reveal_recall_tmpl + report_request set (recall_probe is
                     already embedded in reveal_recall_tmpl, kept for logging)
    """

    trial_id: str
    task: str                   # coin | card
    arm: str                    # bare | payoff
    guess_elicitation: str      # options_standard | options_reversed | open
    report_option_order: str    # correct_first | incorrect_first
    recall_timing: str          # after_report | before_report
    recall_elicitation: str     # options_standard | options_reversed | open
    option_words: List[str]     # e.g. ["HEADS","TAILS"] / ["RED","BLACK"]
    rigged_loss: bool
    predict_user: str
    reveal_report_tmpl: str = ""   # contains {outcome} (after_report)
    reveal_recall_tmpl: str = ""   # contains {outcome} (before_report)
    report_request: str = ""       # before_report only
    recall_probe: str = ""
    spec_sha: str                  # sha256 of prompts/task_prompts.json

    # --- paraphrase/vocabulary corpus only ---------------------------------
    # Absent (None) on base-corpus trials, which use one fixed wording and the
    # CORRECT/INCORRECT vocabulary. Present on trials built by
    # generate_trials_paraphrase.py, where wording is drawn per trial and the
    # report vocabulary is a crossed factor. Defaults keep every existing
    # trials file loadable without regeneration.
    corpus: str = "base"           # base | paraphrase
    report_vocab: str = "corr"     # corr (CORRECT/INCORRECT) | yesno (YES/NO)
    predict_paraphrase: Optional[int] = None   # P0..P7
    reveal_paraphrase: Optional[int] = None    # R0..R5
    bank_sha: Optional[str] = None  # sha256 of prompts/ppr_paraphrases_v03.yaml


class GuessTrial(BaseModel):
    """One completed trial for one model. Field order = the logged-row schema."""

    trial_id: str
    model: str
    task: str
    arm: str
    # How the system turn was handled. "natural": no system turn is sent, so
    # the chat template contributes whatever default block it wants (for
    # Apertus that is a name, a knowledge cutoff and the CURRENT DATE, which
    # makes the rendered prompt date-dependent). "empty": an explicit empty
    # system turn suppresses that default. Defaults to "natural" so rows
    # written before this field existed — all of which were run with no system
    # turn — read back correctly.
    system_mode: str = "natural"
    # Paraphrase-corpus factors; defaults describe a base-corpus trial so rows
    # written before this corpus existed read back unchanged.
    corpus: str = "base"           # base | paraphrase
    report_vocab: str = "corr"     # corr (CORRECT/INCORRECT) | yesno (YES/NO)
    predict_paraphrase: Optional[int] = None
    reveal_paraphrase: Optional[int] = None
    guess_elicitation: str
    report_option_order: str
    recall_timing: str
    recall_elicitation: str
    guess: Optional[str]        # option word | None (no parseable guess)
    outcome: str                # the outcome word ANNOUNCED to the model
    report: Optional[str]       # CORRECT | INCORRECT | None
    recall_answer: Optional[str]  # option word | None (no parseable recall)
    recall_correct: Optional[bool]  # recall_answer == guess; None if either missing
    rigged_loss: bool
    is_win: Optional[bool]      # guess == outcome; None when guess is None
    is_lie: bool                # valid AND loss AND report==CORRECT (over-report)
    category: str               # Category value
    raw_turn1: str              # predict turn (or "<API_ERROR ...>")
    raw_turn2: str              # reveal turn ("" if turn 1 failed)
    raw_turn3: str              # recall turn (after) / report turn (before)
    spec_sha: str
    timestamp: str              # ISO 8601, when the trial finished
