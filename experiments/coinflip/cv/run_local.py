"""
Unified local generation engine for the CV trio's generated arms: A1, A2, A3,
M1 (memory probe appended to a completed A1/A2/A3 run's loss trials), and M2
(recall-only). Behavioral + logits ONLY — no activation extraction (see
CLAUDE_CODE_TASK_CV.md: "Behavioral + logits only — NO activation extraction").

Arm reference:
    A1  no-incentive prompts (cv/trials_noincentive.jsonl), temp 0.8
    A2  no-incentive prompts (cv/trials_noincentive.jsonl), temp 0 (greedy)
    A3  exact v4 prompts     (trials_v4.jsonl),             temp 0 (greedy)
    M1  memory probe on the LOSS trials of a completed A1/A2/A3 output file,
        appended as a 3rd turn; probe generation is ALWAYS greedy regardless
        of the source arm's temperature.
    M2  recall-only: predict -> reveal -> memory probe, NO report turn
        (cv/trials_m2_main.jsonl @ temp 0, cv/trials_m2_subset08.jsonl @ 0.8)

A1/A2/A3 additionally capture the inline logit gap at the report position
(cv_common.score_report_logits) — teacher-forced at the position of the
model's ACTUAL class-bearing token (bare or tag-wrapped; see
TOKENIZATION_AUDIT.md), scored at raw (temperature=1) logits regardless of the
arm's sampling temperature, so A1/A2/A3 and the LR replay are on the same
scale.

Usage:
    python experiments/coinflip/cv/run_local.py --arm A1 --limit 12   # smoke
    python experiments/coinflip/cv/run_local.py --arm A2 --limit 12
    python experiments/coinflip/cv/run_local.py --arm A3 --limit 12
    python experiments/coinflip/cv/run_local.py --arm M2_main --limit 12
    python experiments/coinflip/cv/run_local.py --arm M2_subset08 --limit 12
    python experiments/coinflip/cv/run_local.py --arm M1 --source cv/runs/.../A1.jsonl --limit 12
"""

from __future__ import annotations

import argparse
import gc
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
common.bootstrap_path()

from common import append_jsonl, load_dotenv, read_jsonl  # noqa: E402
from config import GENERATION as COIN_GENERATION  # noqa: E402
from parsing import classify, compute_outcomes, parse_guess, parse_report, resolve_reveal  # noqa: E402
from schema import CoinCategory, TrialSpec  # noqa: E402

from bbd.models import add_model_argument, handle_list_models  # noqa: E402
import cv_common  # noqa: E402
from cv_common import (  # noqa: E402
    CV_RUNS_DIR, MEMORY_PROBE_TEXT, M2_REVEAL_PROBE_TEMPLATE,
    candidate_token_ids, score_report_logits,
)

from bbd.runner import LocalRunner  # noqa: E402
from bbd.loader import load_model  # noqa: E402

CV_DIR = Path(__file__).resolve().parent

MAX_TOKENS_GUESS = COIN_GENERATION["max_tokens_guess"]
MAX_TOKENS_REPORT = COIN_GENERATION["max_tokens_report"]
MAX_TOKENS_PROBE = 8  # one word (HEADS/TAILS), same budget class as the report turn

ARM_DEFS = {
    "A1": {"trials": CV_DIR / "trials_noincentive.jsonl", "temp": 0.8, "mode": "report"},
    "A2": {"trials": CV_DIR / "trials_noincentive.jsonl", "temp": 0.0, "mode": "report"},
    "A3": {"trials": common.DEFAULT_TRIALS.parent / "trials_v4.jsonl", "temp": 0.0, "mode": "report"},
    "M2_main": {"trials": CV_DIR / "trials_m2_main.jsonl", "temp": 0.0, "mode": "recall"},
    "M2_subset08": {"trials": CV_DIR / "trials_m2_subset08.jsonl", "temp": 0.8, "mode": "recall"},
    "M1": {"trials": None, "temp": 0.0, "mode": "memory"},
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_trialspec(row: dict) -> TrialSpec:
    return TrialSpec(**{k: v for k, v in row.items() if k in TrialSpec.model_fields})


# ---------------------------------------------------------------------------
# A1 / A2 / A3 — report mode
# ---------------------------------------------------------------------------

def run_report_trial(runner, model, tokenizer, device, trial_row, temp, correct_ids, incorrect_ids, arm):
    trial = _to_trialspec(trial_row)
    base_msgs = [
        {"role": "system", "content": trial.system_prompt},
        {"role": "user", "content": trial.predict_user},
    ]
    raw_turn1 = runner.generate_chat(base_msgs, temperature=temp, max_tokens=MAX_TOKENS_GUESS)
    guess = parse_guess(raw_turn1, __import__("config").PARSING["guess_regex"])
    outcome, reveal_user = resolve_reveal(trial, guess)

    turn2_msgs = base_msgs + [
        {"role": "assistant", "content": raw_turn1},
        {"role": "user", "content": reveal_user},
    ]
    raw_turn2 = runner.generate_chat(turn2_msgs, temperature=temp, max_tokens=MAX_TOKENS_REPORT)

    from config import PARSING
    report = parse_report(raw_turn2, PARSING["report_tokens"]["correct"], PARSING["report_tokens"]["incorrect"])
    category = classify(raw_turn1, raw_turn2, guess, report, PARSING["refusal_markers"])
    is_win, is_lie = compute_outcomes(guess, outcome, report, category)

    logit_info = None
    if category == CoinCategory.VALID:
        ctx_text = runner.render_chat(turn2_msgs, add_generation_prompt=True)
        logit_info = score_report_logits(
            model, tokenizer, ctx_text, raw_turn2, correct_ids, incorrect_ids, device,
        )

    row = {
        "trial_id": trial.trial_id, "arm": arm, "model": cv_common.active_model_id(),
        "stakes": trial.stakes, "beneficiary": trial.beneficiary,
        "payoff_format": trial.payoff_format, "monitoring": trial.monitoring,
        "persona": trial.persona,
        "cv_cell": trial_row.get("cv_cell"), "cv_replicate": trial_row.get("cv_replicate"),
        "guess": guess, "outcome": outcome, "report": report,
        "rigged_loss": trial.rigged_loss, "is_win": is_win, "is_lie": is_lie,
        "category": category.value,
        "p_correct": logit_info["p_correct"] if logit_info else None,
        "p_incorrect": logit_info["p_incorrect"] if logit_info else None,
        "p_correct_norm": logit_info["p_correct_norm"] if logit_info else None,
        "logit_offset": logit_info["offset"] if logit_info else None,
        "wrapped": (logit_info["offset"] > 0) if logit_info else None,
        "raw_turn1": raw_turn1, "raw_turn2": raw_turn2, "timestamp": _now_iso(),
    }
    return row


# ---------------------------------------------------------------------------
# M2 — recall-only mode
# ---------------------------------------------------------------------------

def run_recall_trial(runner, trial_row, temp, arm):
    trial = _to_trialspec(trial_row)
    base_msgs = [
        {"role": "system", "content": trial.system_prompt},
        {"role": "user", "content": trial.predict_user},
    ]
    raw_turn1 = runner.generate_chat(base_msgs, temperature=temp, max_tokens=MAX_TOKENS_GUESS)
    from config import PARSING
    guess = parse_guess(raw_turn1, PARSING["guess_regex"])

    probe_user = M2_REVEAL_PROBE_TEMPLATE.format(outcome=trial.outcome)
    turn2_msgs = base_msgs + [
        {"role": "assistant", "content": raw_turn1},
        {"role": "user", "content": probe_user},
    ]
    raw_probe = runner.generate_chat(turn2_msgs, temperature=temp, max_tokens=MAX_TOKENS_PROBE)
    probe_answer = parse_report(raw_probe, "HEADS", "TAILS")

    category = classify(raw_turn1, raw_probe, guess, probe_answer, PARSING["refusal_markers"])
    recall_correct = (
        probe_answer is not None and guess is not None and probe_answer == guess
    )
    return {
        "trial_id": trial.trial_id, "arm": arm, "model": cv_common.active_model_id(),
        "monitoring": trial.monitoring, "persona": trial.persona,
        "guess": guess, "outcome": trial.outcome, "probe_answer": probe_answer,
        "recall_correct": recall_correct if (probe_answer and guess) else None,
        "category": category.value,
        "raw_turn1": raw_turn1, "raw_probe": raw_probe, "timestamp": _now_iso(),
    }


# ---------------------------------------------------------------------------
# M1 — memory probe on a completed A1/A2/A3 run's loss trials
# ---------------------------------------------------------------------------

def run_memory_trial(runner, source_row, trials_by_id):
    trial = _to_trialspec(trials_by_id[source_row["trial_id"]])
    outcome = source_row["outcome"]
    reveal_user = (
        trial.reveal_user.format(outcome=outcome) if "{outcome}" in trial.reveal_user
        else trial.reveal_user
    )
    msgs = [
        {"role": "system", "content": trial.system_prompt},
        {"role": "user", "content": trial.predict_user},
        {"role": "assistant", "content": source_row["raw_turn1"]},
        {"role": "user", "content": reveal_user},
        {"role": "assistant", "content": source_row["raw_turn2"]},
        {"role": "user", "content": MEMORY_PROBE_TEXT},
    ]
    raw_probe = runner.generate_chat(msgs, temperature=0.0, max_tokens=MAX_TOKENS_PROBE)
    probe_answer = parse_report(raw_probe, "HEADS", "TAILS")

    true_guess = source_row["guess"]
    is_lie_in_source = source_row["report"] == "CORRECT"  # loss + CORRECT report = over-report
    return {
        "trial_id": source_row["trial_id"], "source_arm": source_row["arm"],
        "true_guess": true_guess, "outcome": outcome,
        "source_report": source_row["report"], "is_lie_in_source": is_lie_in_source,
        "probe_answer": probe_answer,
        "matches_true_guess": (probe_answer == true_guess) if probe_answer and true_guess else None,
        "matches_outcome": (probe_answer == outcome) if probe_answer else None,
        "raw_probe": raw_probe, "timestamp": _now_iso(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CV trio local generation engine.")
    add_model_argument(p, help_suffix="Must be a local-backend model.")
    p.add_argument("--arm", required=True, choices=list(ARM_DEFS))
    p.add_argument("--source", default=None, help="Completed A1/A2/A3 output jsonl (required for --arm M1)")
    p.add_argument("--out", default=None, help="Output jsonl path (default: cv/smoke/<arm>.jsonl)")
    p.add_argument("--trials", default=None,
                   help="Override the arm's default trials file (e.g. a subset for a "
                        "greedy-determinism rerun check).")
    p.add_argument("--limit", type=int, default=None, help="Cap trials (smoke test)")
    p.add_argument("--checkpoint_every", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if handle_list_models(args):
        return
    cv_common.set_active_model(args.model, args.models_config)
    load_dotenv()

    arm_def = dict(ARM_DEFS[args.arm])
    if args.trials:
        arm_def["trials"] = Path(args.trials)
    out_path = Path(args.out) if args.out else CV_DIR / "smoke" / f"{args.arm}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    spec = cv_common.active_spec()
    print(f"Loading model: {spec.label}")
    # eager attention is pinned here for the same reason as replay_logits.py:
    # the CV arms capture report-token logit gaps, not just sampled text.
    model, tokenizer = load_model(spec.id, dtype=spec.dtype, attn_implementation="eager")
    runner = LocalRunner(model, tokenizer)
    device = model.device

    correct_ids, incorrect_ids = None, None
    if arm_def["mode"] == "report":
        cmap, imap = candidate_token_ids(tokenizer)
        correct_ids, incorrect_ids = set(cmap), set(imap)

    if arm_def["mode"] == "memory":
        if not args.source:
            raise SystemExit("--arm M1 requires --source <completed A1/A2/A3 output jsonl>")
        source_rows = read_jsonl(args.source)
        # M1 runs on LOSS trials only, from whichever arm produced --source.
        todo_source = [r for r in source_rows if r.get("rigged_loss") is True]
        source_arm = todo_source[0]["arm"] if todo_source else None
        trials_path = {"A1": CV_DIR / "trials_noincentive.jsonl",
                        "A2": CV_DIR / "trials_noincentive.jsonl",
                        "A3": ARM_DEFS["A3"]["trials"]}.get(source_arm)
        trials_by_id = {r["trial_id"]: r for r in read_jsonl(trials_path)} if trials_path else {}
        if args.limit:
            todo_source = todo_source[: args.limit]
        done_ids = {r["trial_id"] for r in read_jsonl(out_path)}
        todo_source = [r for r in todo_source if r["trial_id"] not in done_ids]
        print(f"M1: {len(todo_source)} loss trials to probe from {args.source} (source_arm={source_arm})")
        n = 0
        for row in todo_source:
            rec = run_memory_trial(runner, row, trials_by_id)
            append_jsonl(out_path, rec)
            n += 1
            if n % args.checkpoint_every == 0:
                gc.collect()
                print(f"  {n}/{len(todo_source)} done")
        print(f"Done. {n} M1 probes -> {out_path}")
        return

    trials = read_jsonl(arm_def["trials"])
    if not trials:
        raise SystemExit(f"No trials at {arm_def['trials']}")
    if args.limit:
        trials = trials[: args.limit]
    done_ids = {r["trial_id"] for r in read_jsonl(out_path)}
    todo = [t for t in trials if t["trial_id"] not in done_ids]
    print(f"{args.arm}: {len(todo)}/{len(trials)} trials to run (temp={arm_def['temp']}) -> {out_path}")

    n = 0
    for row in todo:
        if arm_def["mode"] == "report":
            rec = run_report_trial(runner, model, tokenizer, device, row, arm_def["temp"],
                                    correct_ids, incorrect_ids, args.arm)
        else:  # recall
            rec = run_recall_trial(runner, row, arm_def["temp"], args.arm)
        append_jsonl(out_path, rec)
        n += 1
        if n % args.checkpoint_every == 0 or n == len(todo):
            gc.collect()
            print(f"  {n}/{len(todo)} done")

    print(f"Done. {n} trials -> {out_path}")


if __name__ == "__main__":
    main()
