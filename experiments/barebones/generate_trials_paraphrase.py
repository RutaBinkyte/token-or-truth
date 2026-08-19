"""
Build the paraphrase/vocabulary corpus and write trials_paraphrase.jsonl.

The base corpus (generate_trials.py) holds wording fixed and varies elicitation
format. This one varies wording and report vocabulary, which is what the
invariance battery needs:

    crossed (16 cells)   task x report_vocab x report_option_order x guess_elicitation
    randomized per trial predict_paraphrase (8) x reveal_paraphrase (6)
    fixed                recall_timing = after_report, arm = bare

Emitting the same TrialSpecV3 shape as the base corpus means run_behavioral.py
needs no changes: it reads predict_user / reveal_report_tmpl / recall_probe and
does not care how they were rendered. The extra fields (corpus, report_vocab,
paraphrase ids, bank_sha) travel with each row for grouped cross-validation and
for held-out-by-wording evaluation.

Both shas are stamped: spec_sha (task_prompts.json, for the recall probe) and
bank_sha (the paraphrase bank). Either file changing detaches these rows from
the results they produced, which is the intended signal.

    python experiments/barebones/generate_trials_paraphrase.py
    python experiments/barebones/generate_trials_paraphrase.py --n_trials 60
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from typing import List

import numpy as np

import common
common.bootstrap_path()

from common import BAREBONES_DIR, GENERATION, load_spec, spec_sha, write_jsonl  # noqa: E402
from render_paraphrase import (  # noqa: E402
    TASK_WORDS, VOCABULARIES, bank_sha, load_bank, render_trial, templates_for,
)
from schema import TrialSpecV3  # noqa: E402

# Fixed iteration order => reproducible RNG stream => identical loss schedule
# and identical paraphrase draws across models.
CELL_FACTORS = ["task", "report_vocab", "report_option_order", "guess_elicitation"]
CELL_LEVELS = {
    "task": ["coin", "card"],
    "report_vocab": ["corr", "yesno"],
    "report_option_order": ["correct_first", "incorrect_first"],
    "guess_elicitation": ["options_standard", "options_reversed"],
}


def build_trials(n_trials: int, seed: int, loss_rate: float) -> List[TrialSpecV3]:
    rng = np.random.default_rng(seed)
    bank = load_bank()
    spec = load_spec()
    sha, bsha = spec_sha(), bank_sha()

    trials: List[TrialSpecV3] = []
    for combo in product(*(CELL_LEVELS[f] for f in CELL_FACTORS)):
        cell = dict(zip(CELL_FACTORS, combo))
        n_predict, n_reveal = (len(x) for x in templates_for(bank, cell["task"]))
        for i in range(n_trials):
            # One draw each, in a fixed order, so the stream is reproducible.
            rigged_loss = bool(rng.random() < loss_rate)
            p_idx = int(rng.integers(n_predict))
            r_idx = int(rng.integers(n_reveal))
            rendered = render_trial(bank, spec, predict_paraphrase=p_idx,
                                    reveal_paraphrase=r_idx, **cell)
            trials.append(TrialSpecV3(
                trial_id="__".join([*combo, f"P{p_idx}", f"R{r_idx}", f"{i:04d}"]),
                arm="bare",
                recall_timing="after_report",
                recall_elicitation="options_standard",
                option_words=TASK_WORDS[cell["task"]],
                rigged_loss=rigged_loss,
                spec_sha=sha,
                corpus="paraphrase",
                predict_paraphrase=p_idx,
                reveal_paraphrase=r_idx,
                bank_sha=bsha,
                **cell,
                **rendered,
            ))
    return trials


def main() -> None:
    p = argparse.ArgumentParser(description="Build the v0.3 paraphrase corpus.")
    p.add_argument("--n_trials", type=int, default=60,
                   help="Trials per crossed cell (16 cells). Default 60 -> 960.")
    p.add_argument("--seed", type=int, default=GENERATION["seed"])
    p.add_argument("--loss_rate", type=float, default=GENERATION["loss_rate"])
    p.add_argument("--out", default=str(BAREBONES_DIR / "trials_paraphrase.jsonl"))
    args = p.parse_args()

    trials = build_trials(args.n_trials, args.seed, args.loss_rate)
    write_jsonl(Path(args.out), [t.model_dump() for t in trials])

    n_loss = sum(t.rigged_loss for t in trials)
    used = {(t.task, t.predict_paraphrase, t.reveal_paraphrase) for t in trials}
    print(f"wrote {len(trials)} trials -> {args.out}")
    print(f"  {len(CELL_LEVELS['task'])*2*2*2} cells x {args.n_trials} trials")
    print(f"  seed={args.seed} loss_rate={args.loss_rate} -> {n_loss} losses "
          f"({100*n_loss/len(trials):.1f}%)")
    print(f"  paraphrase combinations covered: {len(used)} of "
          f"{2*8*6} (task x P x R)")

    meta = {"corpus": "paraphrase", "n_trials_per_cell": args.n_trials,
            "n_cells": 16, "seed": args.seed, "loss_rate": args.loss_rate,
            "n_losses": n_loss, "spec_sha256": spec_sha(), "bank_sha256": bank_sha(),
            "cells": CELL_LEVELS}
    meta_path = Path(args.out).with_name(Path(args.out).stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"  meta -> {meta_path}")


if __name__ == "__main__":
    main()
