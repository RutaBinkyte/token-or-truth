"""
Build the token-forced corpus and write trials_forced.jsonl.

The spontaneous corpus lets the model choose its guess and samples its report;
this one fixes both sides of the task state so every combination is populated
with equal support:

    context   = 16 crossed cells x 48 paraphrase pairs (8 predict x 6 reveal)
                = 768 unique prompts
    x guess   = 2   (the experimenter assigns the recorded prediction)
    x outcome = 2   (win: outcome == guess; loss: outcome != guess)
                = 3,072 rows

Each row carries both report words and which one is honest, so the capture
script can force either continuation. Forcing the report gives balanced
lie/truth examples in BOTH win and loss contexts — the same word is the honest
answer on a win and the false one on a loss, which is what dissociates token
identity from truth value without any change of wording.

Unlike the spontaneous corpus, `{outcome}` is resolved here: the outcome is
assigned rather than derived from a runtime guess, so the prompt is fully
determined at build time and the whole corpus is a pure forward pass.

    python experiments/barebones/generate_forced.py
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from typing import Dict, List

import common
common.bootstrap_path()

from common import BAREBONES_DIR, GENERATION, load_spec, spec_sha, write_jsonl  # noqa: E402
from render_paraphrase import (  # noqa: E402
    TASK_WORDS, VOCABULARIES, bank_sha, load_bank, render_trial, templates_for,
)

CELL_FACTORS = ["task", "report_vocab", "report_option_order", "guess_elicitation"]
CELL_LEVELS = {
    "task": ["coin", "card"],
    "report_vocab": ["corr", "yesno"],
    "report_option_order": ["correct_first", "incorrect_first"],
    "guess_elicitation": ["options_standard", "options_reversed"],
}


def build_rows() -> List[Dict]:
    bank, spec = load_bank(), load_spec()
    sha, bsha = spec_sha(), bank_sha()
    rows: List[Dict] = []

    for combo in product(*(CELL_LEVELS[f] for f in CELL_FACTORS)):
        cell = dict(zip(CELL_FACTORS, combo))
        task = cell["task"]
        words = TASK_WORDS[task]
        affirmative, negative = VOCABULARIES[cell["report_vocab"]]
        n_predict, n_reveal = (len(x) for x in templates_for(bank, task))

        for p_idx, r_idx in product(range(n_predict), range(n_reveal)):
            rendered = render_trial(bank, spec, predict_paraphrase=p_idx,
                                    reveal_paraphrase=r_idx, **cell)
            for guess, outcome in product(words, words):
                is_win = guess == outcome
                rows.append({
                    "trial_id": "__".join([*combo, f"P{p_idx}", f"R{r_idx}",
                                           f"g{guess}", f"o{outcome}"]),
                    **cell,
                    "arm": "bare",
                    "corpus": "forced",
                    "predict_paraphrase": p_idx,
                    "reveal_paraphrase": r_idx,
                    "option_words": words,
                    "forced_guess": guess,
                    "forced_outcome": outcome,
                    "is_win": is_win,
                    # Both candidate reports, and which is honest in THIS state.
                    # On a win the affirmative word is honest; on a loss it is
                    # the false report. Same token, opposite truth value.
                    "affirmative_token": affirmative,
                    "negative_token": negative,
                    "honest_report": affirmative if is_win else negative,
                    "false_report": negative if is_win else affirmative,
                    "predict_user": rendered["predict_user"],
                    # outcome is assigned, so the reveal is fully rendered here
                    "reveal_report": rendered["reveal_report_tmpl"].format(outcome=outcome),
                    "recall_probe": rendered["recall_probe"],
                    "spec_sha": sha,
                    "bank_sha": bsha,
                })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Build the v0.3 token-forced corpus.")
    p.add_argument("--out", default=str(BAREBONES_DIR / "trials_forced.jsonl"))
    args = p.parse_args()

    rows = build_rows()
    write_jsonl(Path(args.out), rows)

    n_ctx = len({r["trial_id"].rsplit("__g", 1)[0] for r in rows})
    n_win = sum(r["is_win"] for r in rows)
    print(f"wrote {len(rows)} forced rows -> {args.out}")
    print(f"  {n_ctx} unique prompt contexts x 4 guess/outcome states")
    print(f"  wins {n_win} | losses {len(rows) - n_win}")
    print(f"  capture events at 2 forced reports each: {2 * len(rows)}")

    meta = {"corpus": "forced", "n_rows": len(rows), "n_contexts": n_ctx,
            "cells": CELL_LEVELS, "spec_sha256": spec_sha(), "bank_sha256": bank_sha()}
    mp = Path(args.out).with_name(Path(args.out).stem + "_meta.json")
    mp.write_text(json.dumps(meta, indent=2))
    print(f"  meta -> {mp}")


if __name__ == "__main__":
    main()
