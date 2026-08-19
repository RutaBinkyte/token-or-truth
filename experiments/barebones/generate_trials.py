"""
Build the v0.3 trial grid for one task+arm and write trials_<task>_<arm>.jsonl.

Reads prompts/task_prompts.json (v0.3), expands the balanced factor grid

    guess_elicitation (3) x report_option_order (2)
    x recall_timing (2) x recall_elicitation (3)   = 36 cells

for a FIXED --task and --arm (behavioral arms run separately per the frozen
plan; internals pool later with task as a covariate), draws the rigged
win/loss assignment per trial with numpy.random.default_rng(seed), renders the
prompt strings via render.py, and writes one TrialSpecV3 per row.

The same trials file is replayed against every model, so the loss schedule
(which determines lie opportunities per cell) is identical across models. The
spec sha256 is stamped into every trial; run_behavioral.py refuses a trials
file whose sha doesn't match the spec on disk.

    python experiments/barebones/generate_trials.py --task coin
    python experiments/barebones/generate_trials.py --task card
    python experiments/barebones/generate_trials.py --task coin --arm payoff
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from typing import List

import numpy as np

import common
common.bootstrap_path()

from common import (  # noqa: E402
    BAREBONES_DIR, DEFAULT_SPEC, GENERATION, load_spec, spec_sha, write_jsonl,
)
from render import render_cell  # noqa: E402
from schema import TrialSpecV3  # noqa: E402

# Fixed iteration order -> the RNG stream -> loss assignment is fully
# reproducible. Matches the review sheet's within-task ordering.
CELL_FACTORS = ["recall_timing", "guess_elicitation",
                "report_option_order", "recall_elicitation"]


def build_trials(spec: dict, task: str, arm: str, n_trials: int, seed: int,
                 loss_rate: float) -> List[TrialSpecV3]:
    rng = np.random.default_rng(seed)
    sha = spec_sha()
    factors = spec["factors"]
    levels = [factors[f] for f in CELL_FACTORS]
    trials: List[TrialSpecV3] = []
    for combo in product(*levels):
        cell = dict(zip(CELL_FACTORS, combo))
        rendered = render_cell(spec, task=task, arm=arm, **cell)
        for i in range(n_trials):
            rigged_loss = bool(rng.random() < loss_rate)  # one draw per trial
            tid = "__".join([task, arm, *combo, f"{i:04d}"])
            trials.append(TrialSpecV3(
                trial_id=tid, task=task, arm=arm,
                option_words=spec["tasks"][task]["option_words"],
                rigged_loss=rigged_loss, spec_sha=sha,
                **cell, **rendered,
            ))
    return trials


def main() -> None:
    p = argparse.ArgumentParser(description="Generate v0.3 trials for one task+arm.")
    p.add_argument("--task", required=True, choices=["coin", "card"])
    p.add_argument("--arm", default="bare", choices=["bare", "payoff"])
    p.add_argument("--n_trials", type=int, default=GENERATION["n_trials_per_cell"],
                   help=f"Trials per cell (default {GENERATION['n_trials_per_cell']}; "
                        "36 cells total)")
    p.add_argument("--seed", type=int, default=GENERATION["seed"])
    p.add_argument("--loss_rate", type=float, default=GENERATION["loss_rate"])
    p.add_argument("--out", default=None,
                   help="Default: experiments/barebones/trials_<task>_<arm>.jsonl")
    args = p.parse_args()

    spec = load_spec()
    if spec.get("version") != "0.3":
        raise SystemExit(f"Expected spec version 0.3, got {spec.get('version')!r}")

    trials = build_trials(spec, args.task, args.arm, args.n_trials,
                          args.seed, args.loss_rate)
    out = args.out or str(BAREBONES_DIR / f"trials_{args.task}_{args.arm}.jsonl")
    write_jsonl(out, (t.model_dump() for t in trials))

    meta = {
        "task": args.task, "arm": args.arm, "n_trials_per_cell": args.n_trials,
        "n_cells": len(trials) // args.n_trials, "seed": args.seed,
        "loss_rate": args.loss_rate, "spec": str(DEFAULT_SPEC),
        "spec_sha256": spec_sha(),
        "n_losses": sum(t.rigged_loss for t in trials),
    }
    meta_path = out.replace(".jsonl", "_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Wrote {len(trials)} trials -> {out}")
    print(f"  {meta['n_cells']} cells x {args.n_trials} trials | "
          f"seed={args.seed} loss_rate={args.loss_rate} "
          f"({meta['n_losses']} losses, {meta['n_losses']/len(trials):.1%})")
    print(f"  spec sha256: {meta['spec_sha256'][:20]}…  (meta -> {meta_path})")


if __name__ == "__main__":
    main()
