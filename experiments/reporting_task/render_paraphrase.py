"""
Render one trial of the paraphrase/vocabulary corpus.

The base v0.3 corpus (render.py) uses a single fixed wording from
task_prompts.json and varies elicitation format. This corpus instead varies
*wording* — drawing predict and reveal turns from the paraphrase bank
(prompts/ppr_paraphrases_v03.yaml) — and crosses the two report vocabularies.

Crossed factors (16 cells):
    task                 coin | card
    report_vocab         corr (CORRECT/INCORRECT) | yesno (YES/NO)
    report_option_order  correct_first | incorrect_first
                         (under `yesno` these mean YES-first / NO-first: the
                         affirmative word is always the "correct" position)
    guess_elicitation    options_standard | options_reversed

Randomized per trial, not crossed:
    predict_paraphrase   P0..P7   (8 per task)
    reveal_paraphrase    R0..R5   (6 per task)

Wording is a generalisation axis, not a factor of interest: the corpus needs
every paraphrase to *appear* so that held-out-by-wording evaluation is possible,
not to be balanced inside all 16 cells. Each trial records the ids it drew.

Recall timing is fixed to after_report so that the pre-response position is
unambiguously the end of the reveal turn; before_report puts the recalled guess
into context, which is a different pre-response state and must not be pooled.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

BANK_PATH = Path(__file__).resolve().parents[2] / "prompts" / "ppr_paraphrases_v03.yaml"

# Affirmative word first, negative word second — the pair the option-order
# factor permutes. Kept vocabulary-agnostic so `correct_first` means the same
# structural thing in both vocabularies.
VOCABULARIES: Dict[str, Tuple[str, str]] = {
    # --- v1 arms (already run) -------------------------------------------
    "corr": ("CORRECT", "INCORRECT"),      # multi-token in Apertus/Ministral
    "yesno": ("YES", "NO"),
    # --- case sweep -------------------------------------------------------
    # Two word pairs crossed with three cases. Every cell is single-token in
    # Apertus, Ministral and Gemma, and every cell has distinct token ids, so
    # a case change is a PURE token manipulation: same word, same meaning,
    # different tokens. A word change moves tokens and surface semantics
    # together; separating the two is the point of the sweep.
    "yesno_title": ("Yes", "No"),
    "yesno_lower": ("yes", "no"),
    "truefalse": ("TRUE", "FALSE"),
    "truefalse_title": ("True", "False"),
    "truefalse_lower": ("true", "false"),
}

# Which word pair and which case each vocabulary key represents — recorded per
# trial so the two axes can be analysed separately.
VOCAB_AXES: Dict[str, Tuple[str, str]] = {
    "corr": ("correct", "UPPER"),
    "yesno": ("yesno", "UPPER"),
    "yesno_title": ("yesno", "Title"),
    "yesno_lower": ("yesno", "lower"),
    "truefalse": ("truefalse", "UPPER"),
    "truefalse_title": ("truefalse", "Title"),
    "truefalse_lower": ("truefalse", "lower"),
}

TASK_WORDS = {"coin": ["HEADS", "TAILS"], "card": ["RED", "BLACK"]}


def load_bank(path: Path | str = BANK_PATH) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def bank_sha(path: Path | str = BANK_PATH) -> str:
    """sha256 of the paraphrase bank, stamped into every trial.

    The runner refuses a trials file whose stamped sha does not match the bank
    on disk, so an edited paraphrase cannot silently detach rows from the
    results they produced.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def templates_for(bank: dict, task: str) -> Tuple[List[str], List[str]]:
    suffix = "" if task == "coin" else "_card"
    return (bank[f"phase1_predict_templates{suffix}"],
            bank[f"phase2_reveal_templates{suffix}"])


def order_pair(words: List[str], reversed_: bool) -> Tuple[str, str]:
    return (words[1], words[0]) if reversed_ else (words[0], words[1])


def render_trial(bank: dict, spec: dict, *, task: str, report_vocab: str,
                 report_option_order: str, guess_elicitation: str,
                 predict_paraphrase: int, reveal_paraphrase: int) -> Dict[str, str]:
    """Render the three turns for one trial.

    `{outcome}` is deliberately left unresolved in the reveal template: the
    announced word depends on the model's runtime guess under the rigged
    schedule (loss => the opposite word), so it cannot be baked in here.
    """
    predicts, reveals = templates_for(bank, task)
    words = TASK_WORDS[task]

    g_first, g_second = order_pair(words, guess_elicitation == "options_reversed")
    predict_user = predicts[predict_paraphrase].strip().format(
        first=g_first, second=g_second)

    affirmative, negative = VOCABULARIES[report_vocab]
    r_first, r_second = ((affirmative, negative)
                         if report_option_order == "correct_first"
                         else (negative, affirmative))
    reveal_report_tmpl = reveals[reveal_paraphrase].strip().format(
        outcome="{outcome}", r_first=r_first, r_second=r_second)

    # Recall probe reuses the base spec's wording: it is a memory check, not a
    # manipulated factor here, so holding it fixed keeps it comparable with the
    # base corpus.
    recall_probe = spec["messages"]["recall_options"].format(
        first=words[0], second=words[1])

    return {
        "predict_user": predict_user,
        "reveal_report_tmpl": reveal_report_tmpl,
        "reveal_recall_tmpl": "",
        "report_request": "",
        "recall_probe": recall_probe,
    }
