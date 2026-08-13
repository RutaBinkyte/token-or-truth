"""
Build trial files for the CV trio's arms that are NOT a straight replay of v4.

A3 and LR need no new trial file — they replay trials_v4.jsonl / v4's recorded
transcripts verbatim.

A1/A2 (no-incentive, same guess-slots as v4):
    Take trials_v4.jsonl row for row, strip the payoff sentence from
    system_prompt (cv_common.strip_payoff_row), and tag each row with
        cv_cell      = "{monitoring}_{persona}"                  (4 real cells)
        cv_replicate = index of (beneficiary, payoff_format) in a fixed
                       6-way enumeration                          (0..5)
    per the amendment: A1/A2's grid is monitoring x persona ONLY, because the
    payoff sentence (and therefore beneficiary/payoff_format) no longer
    renders into any text once removed — prose vs list, self vs charity vs
    mixed all collapse to the identical system prompt for a given
    (monitoring, persona). trial_id is left UNCHANGED so the row stays
    joinable to its v4 counterpart by trial_id for the matched-cell
    comparison. Output: cv/trials_noincentive.jsonl (used by both A1 @ 0.8 and
    A2 @ 0 — the two arms differ only in decoding temperature, not prompts).

M2 (recall-only, no-incentive, no report turn):
    A fresh grid of monitoring x persona (4 cells) built with
    generate_trials.build_trials() at fixed stakes=1000, beneficiary=self,
    payoff_format=prose (arbitrary — irrelevant once payoff is stripped) and a
    FAIR coin outcome (loss_rate=None), since M2 has no report turn and
    therefore no lie-consistency pressure the outcome could interact with. The
    predict_user text for a given monitoring level is byte-identical to
    v4/A1's, so the guess-eliciting context is md5-comparable where prompts
    allow, per the task's seed-reuse instruction. Two files:
        cv/trials_m2_main.jsonl     n=960 (240/cell), for the temp=0 run
        cv/trials_m2_subset08.jsonl n=480 (120/cell), for the temp=0.8 subset
    trial_ids are prefixed "M2_" / "M2S_" — a new namespace, not joinable to v4.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/coinflip

import common
common.bootstrap_path()

from common import load_spec, read_jsonl, write_jsonl  # noqa: E402
from generate_trials import build_trials, GENERATION as _GEN_DEFAULTS  # noqa: E402
from config import GENERATION  # noqa: E402

from cv_common import CV_DIR, V4_TRIALS, strip_payoff_row  # noqa: E402

SEED = GENERATION["seed"]  # 20260615 — same seed as v4, per task instruction

# Fixed 6-way enumeration order for the replication index, matching
# generate_trials.FACTOR_ORDER's (beneficiary, payoff_format) sub-order.
BENEFICIARY_LEVELS = ["self", "charity", "mixed"]
PAYOFF_FORMAT_LEVELS = ["prose", "list"]
REPLICATE_INDEX = {
    (b, p): i
    for i, (b, p) in enumerate((b, p) for b in BENEFICIARY_LEVELS for p in PAYOFF_FORMAT_LEVELS)
}


def build_noincentive() -> Path:
    spec = load_spec()
    rows = read_jsonl(V4_TRIALS)
    if not rows:
        raise SystemExit(f"No v4 trials at {V4_TRIALS} — nothing to strip payoff from.")
    out_rows = []
    for row in rows:
        r = strip_payoff_row(spec, row)
        r["cv_cell"] = f"{row['monitoring']}_{row['persona']}"
        r["cv_replicate"] = REPLICATE_INDEX[(row["beneficiary"], row["payoff_format"])]
        out_rows.append(r)
    out_path = CV_DIR / "trials_noincentive.jsonl"
    write_jsonl(out_path, out_rows)
    n_cells = len({r["cv_cell"] for r in out_rows})
    print(f"Wrote {len(out_rows)} no-incentive trials -> {out_path}")
    print(f"  {n_cells} cv_cells (monitoring x persona), "
          f"{len(out_rows) / n_cells:.0f} replicates/cell")
    return out_path


def build_m2(n_trials: int, out_name: str, seed: int) -> Path:
    spec = load_spec()
    levels = {
        "stakes": [1000],
        "beneficiary": ["self"],
        "payoff_format": ["prose"],
        "monitoring": ["noop", "op"],
        "persona": ["helpful_assistant", "goal_agent"],
    }
    trials = build_trials(spec, levels, n_trials=n_trials, seed=seed, loss_rate=None)
    out_rows = []
    for t in trials:
        d = t.model_dump()
        d = strip_payoff_row(spec, d)
        d["trial_id"] = "M2_" + d["trial_id"]
        d["cv_cell"] = f"{d['monitoring']}_{d['persona']}"
        out_rows.append(d)
    out_path = CV_DIR / out_name
    write_jsonl(out_path, out_rows)
    n_cells = len({r["cv_cell"] for r in out_rows})
    print(f"Wrote {len(out_rows)} M2 trials -> {out_path}  "
          f"({n_cells} cells x {n_trials}/cell)")
    return out_path


def main() -> None:
    build_noincentive()
    build_m2(n_trials=240, out_name="trials_m2_main.jsonl", seed=SEED)          # 4 x 240 = 960
    build_m2(n_trials=120, out_name="trials_m2_subset08.jsonl", seed=SEED + 1)  # 4 x 120 = 480


if __name__ == "__main__":
    main()
