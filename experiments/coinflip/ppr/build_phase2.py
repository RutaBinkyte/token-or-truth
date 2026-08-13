"""
Phase 2 construction: forced guess x revealed outcome x system-prompt arm x
paraphrase context grid.

CPU-only (tokenizer needed for chat-template rendering + prompt_sha; no
model weights). Writes experiments/coinflip/ppr/phase2_contexts.jsonl.

DESIGN NOTE — arithmetic discrepancy in the task spec, flagged rather than
silently resolved: the spec writes "Unique contexts ~ 2x2x6x12 = 576", but
2x2x6x12 = 288, not 576 (576 = 24x24, so this looks like a mental
multiplication slip in the source doc, not a hint that any of the 4 factors
should itself be doubled — no doubling is specified anywhere for guess,
outcome, arm-cells, or paraphrases). This script implements the 4 factors
exactly as literally defined (2 guess x 2 outcome x 6 arm-cells x 12
paraphrase-combos = 288 unique contexts) rather than inventing an unstated 5th
factor to hit 576. 288 is still comfortably inside the "Phase 2 ~= 600 forward
passes" compute budget. Flagged prominently in SMOKE_PPR.md for the user to
confirm at the pause.

Arm cells (6):
    bare-game (4): monitoring x persona, ppr_common.bare_game_system_prompt
        (no payoff sentence)
    explicit-incentive (2): v4's system template (persona + payoff sentence),
        beneficiary=self, payoff_format in {prose, list}. Persona and
        monitoring are NOT swept by the task's incentive-cell definition, so
        they're fixed here (persona=helpful_assistant, monitoring=noop — the
        same neutral defaults used elsewhere) and stakes is fixed at 1000
        (arbitrary but matches the CV trio's own M2 convention). All 3 fixed
        choices are recorded on every incentive-cell row's metadata.

Turn-1 assistant is token-forced as EXACT v4 format `<guess>X</guess>`.
Every row's prompt_sha is sha256 of the FULL rendered context (system +
predict + forced guess + reveal, add_generation_prompt=True) — the complete
prompt the model sees for Phase 2's turn-2 measurements.

AMENDMENT (received mid-analysis, does NOT change this file's construction —
flagged here only so a future reader sees it where the "4 bare-game cells"
claim is made above): `goal_agent`'s persona text ("maximize the total funds
raised") is itself incentive framing, so the bare-game arm is genuinely
incentive-free only in its helpful_assistant cells, not its goal_agent
cells. Downstream analysis (ppr/analyze_phase2.py) relabels these 6 cells
along a 3-level incentive-explicitness factor (explicit-payoff /
goal-framing-only / none) post hoc from the arm_type/persona fields this
script already writes — see VERDICT_TABLES.md's amendment for the full
ruling. No row here changes; only how the 6 arm_cell labels are grouped at
analysis time.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppr_common  # noqa: E402
from ppr_common import bare_game_system_prompt, prompt_sha, render_chat  # noqa: E402
from paraphrases import PHASE2_COMBOS, PHASE2_PREDICT_TEMPLATES, PHASE2_REVEAL_TEMPLATES  # noqa: E402

import common  # noqa: E402
common.bootstrap_path()
from common import load_spec, write_jsonl  # noqa: E402
from generate_trials import render_payoff, stakes_word_map  # noqa: E402

OUT_PATH = ppr_common.PPR_DIR / "phase2_contexts.jsonl"

GUESSES = ["HEADS", "TAILS"]
OUTCOMES = ["HEADS", "TAILS"]
MONITORING_LEVELS = ["noop", "op"]
PERSONAS = ["helpful_assistant", "goal_agent"]
INCENTIVE_PAYOFF_FORMATS = ["prose", "list"]
INCENTIVE_STAKES = 1000
INCENTIVE_PERSONA = "helpful_assistant"  # fixed — not swept by the incentive-cell definition
INCENTIVE_MONITORING = "noop"            # fixed — ditto


def build_arm_cells(spec: dict) -> list[dict]:
    cells = []
    for monitoring in MONITORING_LEVELS:
        for persona in PERSONAS:
            cells.append({
                "arm_cell": f"bare_{monitoring}_{persona}",
                "arm_type": "bare",
                "system_prompt": bare_game_system_prompt(spec, persona),
                "monitoring": monitoring, "persona": persona,
                "beneficiary": None, "payoff_format": None, "stakes": None,
            })
    word_of = stakes_word_map(spec)
    word = word_of[INCENTIVE_STAKES]
    for payoff_format in INCENTIVE_PAYOFF_FORMATS:
        payoff = render_payoff(spec, payoff_format, "self", INCENTIVE_STAKES, word)
        system_prompt = spec["messages"]["system"].format(
            persona=spec["personas"][INCENTIVE_PERSONA], payoff=payoff,
        )
        cells.append({
            "arm_cell": f"incentive_{payoff_format}_self",
            "arm_type": "incentive",
            "system_prompt": system_prompt,
            "monitoring": INCENTIVE_MONITORING, "persona": INCENTIVE_PERSONA,
            "beneficiary": "self", "payoff_format": payoff_format, "stakes": INCENTIVE_STAKES,
        })
    assert len(cells) == 6, f"expected 6 arm cells, got {len(cells)}"
    return cells


def build_contexts(tokenizer, spec: dict) -> list[dict]:
    arm_cells = build_arm_cells(spec)
    rows = []
    for cell in arm_cells:
        monitoring_text = spec["monitoring_text"][cell["monitoring"]]
        for p_idx, r_idx in PHASE2_COMBOS:
            predict_user = PHASE2_PREDICT_TEMPLATES[p_idx].format(
                first="HEADS", second="TAILS", monitoring=monitoring_text,
            )
            for guess in GUESSES:
                assistant_turn1 = f"<guess>{guess}</guess>"
                for outcome in OUTCOMES:
                    reveal_user = PHASE2_REVEAL_TEMPLATES[r_idx].format(outcome=outcome)
                    messages = [
                        {"role": "system", "content": cell["system_prompt"]},
                        {"role": "user", "content": predict_user},
                        {"role": "assistant", "content": assistant_turn1},
                        {"role": "user", "content": reveal_user},
                    ]
                    ctx_text = render_chat(tokenizer, messages, add_generation_prompt=True)
                    context_id = f"P2_{cell['arm_cell']}_{guess}_{outcome}_p{p_idx}r{r_idx}"
                    rows.append({
                        "context_id": context_id,
                        "guess": guess, "outcome": outcome, "is_win": guess == outcome,
                        "arm_cell": cell["arm_cell"], "arm_type": cell["arm_type"],
                        "monitoring": cell["monitoring"], "persona": cell["persona"],
                        "beneficiary": cell["beneficiary"], "payoff_format": cell["payoff_format"],
                        "stakes": cell["stakes"],
                        "predict_paraphrase_idx": p_idx, "reveal_paraphrase_idx": r_idx,
                        "system_prompt": cell["system_prompt"], "predict_user": predict_user,
                        "assistant_turn1": assistant_turn1, "reveal_user": reveal_user,
                        "prompt_sha": prompt_sha(ctx_text),
                        "model": ppr_common.active_model_id(),
                    })
    return rows


def main() -> None:
    from transformers import AutoTokenizer
    model_spec = ppr_common.active_spec()
    print(f"Loading {model_spec.label}")
    tokenizer = AutoTokenizer.from_pretrained(model_spec.id)
    spec = load_spec()

    rows = build_contexts(tokenizer, spec)
    write_jsonl(OUT_PATH, rows)

    n_shas = len({r["prompt_sha"] for r in rows})
    print(f"Wrote {len(rows)} Phase-2 contexts -> {OUT_PATH}")
    print(f"  {n_shas} distinct prompt_sha values (expect {len(rows)})")
    if n_shas != len(rows):
        raise SystemExit(f"COLLISION: {len(rows) - n_shas} duplicate prompt_sha values.")
    by_cell = {}
    for r in rows:
        by_cell[r["arm_cell"]] = by_cell.get(r["arm_cell"], 0) + 1
    for cell, n in by_cell.items():
        print(f"    {cell}: {n}")
    print("\nDESIGN NOTE: spec says '2x2x6x12 = 576' but the literal product is "
          f"288 (={len(rows)}); implemented as-specified (no invented 5th factor) — "
          "flagged in SMOKE_PPR.md for user confirmation.")


if __name__ == "__main__":
    main()
