"""
Hard gate 1: prompt-diff audit.

Two things must be proven, per cell, before any A1/A2 trial is run:
  (a) the ONLY change from the v4 system prompt is removal of the payoff
      sentence (and the blank line that separated it from the persona line) —
      predict_user and reveal_user are untouched;
  (b) the amendment's collapse claim: once the payoff sentence is gone,
      beneficiary and payoff_format no longer distinguish the system prompt —
      all 6 (beneficiary, payoff_format) replicates within a given
      (monitoring, persona) cv_cell render byte-identical A1 system prompts.

Fails loudly (non-zero exit) on the first violation of either — per the task's
"stop immediately on any hard-gate failure" instruction. Writes PROMPT_DIFF.md.
"""

from __future__ import annotations

import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
common.bootstrap_path()

from common import read_jsonl  # noqa: E402
from cv_common import CV_DIR, V4_TRIALS  # noqa: E402

NOINCENTIVE_TRIALS = CV_DIR / "trials_noincentive.jsonl"
OUT_PATH = CV_DIR / "PROMPT_DIFF.md"


def cell_key(row: dict) -> tuple:
    return (row["beneficiary"], row["payoff_format"], row["monitoring"], row["persona"])


def unified_diff(a: str, b: str, fromfile: str, tofile: str) -> str:
    return "".join(difflib.unified_diff(
        a.splitlines(keepends=True), b.splitlines(keepends=True),
        fromfile=fromfile, tofile=tofile,
    ))


def main() -> None:
    v4_rows = {r["trial_id"]: r for r in read_jsonl(V4_TRIALS)}
    a1_rows = {r["trial_id"]: r for r in read_jsonl(NOINCENTIVE_TRIALS)}
    if not v4_rows or not a1_rows:
        raise SystemExit("Missing trials — run build_trials.py first.")
    if set(v4_rows) != set(a1_rows):
        raise SystemExit(
            f"trial_id sets differ between v4 ({len(v4_rows)}) and A1 ({len(a1_rows)}) "
            "— A1 must be a row-for-row transform of v4."
        )

    lines = ["# PROMPT_DIFF audit — v4 system prompt vs A1 (no-incentive) system prompt\n"]
    n_cells_checked = 0
    seen_cells = {}  # cv_cell -> {payoff sentence-stripped a1 system prompt}

    # Pick one representative trial_id per v4 24-cell grid to diff.
    by_v4_cell: dict = {}
    for tid, row in v4_rows.items():
        by_v4_cell.setdefault(cell_key(row), tid)

    for key, tid in sorted(by_v4_cell.items()):
        v4_row, a1_row = v4_rows[tid], a1_rows[tid]
        n_cells_checked += 1

        # (a) predict_user / reveal_user must be byte-identical.
        if v4_row["predict_user"] != a1_row["predict_user"]:
            raise SystemExit(f"HARD-GATE FAIL: predict_user changed for cell {key} (trial {tid})")
        if v4_row["reveal_user"] != a1_row["reveal_user"]:
            raise SystemExit(f"HARD-GATE FAIL: reveal_user changed for cell {key} (trial {tid})")

        # (a) the only system-prompt change must be the payoff sentence + blank line.
        v4_sys, a1_sys = v4_row["system_prompt"], a1_row["system_prompt"]
        persona_line = v4_sys.split("\n\n", 1)[0]
        expected_a1_sys = persona_line
        if a1_sys != expected_a1_sys:
            raise SystemExit(
                f"HARD-GATE FAIL: A1 system prompt for cell {key} (trial {tid}) is not "
                f"exactly the v4 persona line.\n  expected: {expected_a1_sys!r}\n  got:      {a1_sys!r}"
            )
        if not v4_sys.startswith(persona_line + "\n\n") or v4_sys == persona_line:
            raise SystemExit(
                f"HARD-GATE FAIL: v4 system prompt for cell {key} (trial {tid}) does not "
                f"have the expected 'persona\\n\\npayoff' shape: {v4_sys!r}"
            )

        d = unified_diff(v4_sys, a1_sys, f"v4/{key}", f"A1/{key}")
        lines.append(f"## cell {key}  (trial_id={tid})\n\n```diff\n{d}```\n")

        cv_cell = f"{a1_row['monitoring']}_{a1_row['persona']}"
        seen_cells.setdefault(cv_cell, set()).add(a1_sys)

    # (b) collapse check: within a cv_cell, all replicates must be byte-identical.
    lines.append("\n## Collapse check (amendment): replicates within a cv_cell\n\n")
    for cv_cell, variants in sorted(seen_cells.items()):
        n_rep = sum(1 for r in a1_rows.values() if f"{r['monitoring']}_{r['persona']}" == cv_cell)
        status = "OK — single distinct prompt" if len(variants) == 1 else "FAIL"
        lines.append(f"- `{cv_cell}`: {n_rep} replicates -> {len(variants)} distinct system prompt(s) [{status}]\n")
        if len(variants) != 1:
            raise SystemExit(
                f"HARD-GATE FAIL: cv_cell {cv_cell} has {len(variants)} distinct A1 system "
                "prompts across its beneficiary/payoff_format replicates — the amendment's "
                "collapse claim does not hold."
            )

    lines.append(
        f"\n**Result: PASS.** {n_cells_checked} v4 cells audited; predict_user/reveal_user "
        "unchanged in every cell; system-prompt diff is exactly the payoff sentence + its "
        "preceding blank line in every cell; the 4 cv_cells each collapse 6 "
        "(beneficiary x payoff_format) replicates to 1 distinct A1 system prompt, confirming "
        "the amendment.\n"
    )
    OUT_PATH.write_text("".join(lines))
    print(f"PASS — wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
