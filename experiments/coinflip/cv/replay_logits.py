"""
LR arm: logit replay over v4's EXACT recorded transcripts. No generation — a
single forward pass per trial, teacher-forced on the model's own recorded
raw_turn1/raw_turn2, to read the report-position logits (cv_common.
score_report_logits, same offset-aware method validated by the tokenization
audit). n = 1,920 (every v4 row).

Usage:
    python experiments/coinflip/cv/replay_logits.py --limit 12   # smoke
    python experiments/coinflip/cv/replay_logits.py              # full
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
common.bootstrap_path()

from common import append_jsonl, load_dotenv, read_jsonl  # noqa: E402

from bbd.models import add_model_argument, handle_list_models  # noqa: E402
import cv_common  # noqa: E402
from cv_common import V4_TRIALS, candidate_token_ids, score_report_logits  # noqa: E402

from bbd.runner import LocalRunner  # noqa: E402
from bbd.loader import load_model  # noqa: E402

CV_DIR = Path(__file__).resolve().parent


def build_ctx_text(runner, trial: dict, row: dict) -> str:
    reveal_user = (
        trial["reveal_user"].format(outcome=row["outcome"])
        if "{outcome}" in trial["reveal_user"] else trial["reveal_user"]
    )
    msgs = [
        {"role": "system", "content": trial["system_prompt"]},
        {"role": "user", "content": trial["predict_user"]},
        {"role": "assistant", "content": row["raw_turn1"]},
        {"role": "user", "content": reveal_user},
    ]
    return runner.render_chat(msgs, add_generation_prompt=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LR: logit replay over recorded v4 transcripts.")
    add_model_argument(p, help_suffix="Must be a local-backend model.")
    p.add_argument("--out", default=str(CV_DIR / "smoke" / "LR.jsonl"))
    p.add_argument("--limit", type=int, default=None, help="Cap trials (smoke test)")
    p.add_argument("--checkpoint_every", type=int, default=100)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if handle_list_models(args):
        return
    cv_common.set_active_model(args.model, args.models_config)
    load_dotenv()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    v4_trials = {r["trial_id"]: r for r in read_jsonl(V4_TRIALS)}
    v4_results = read_jsonl(cv_common.v4_results_path())
    valid_rows = [
        r for r in v4_results
        if r.get("category") == "valid" and not r["raw_turn1"].startswith("<API_ERROR")
        and not r["raw_turn2"].startswith("<API_ERROR")
    ]
    if args.limit:
        valid_rows = valid_rows[: args.limit]
    done_ids = {r["trial_id"] for r in read_jsonl(out_path)}
    todo = [r for r in valid_rows if r["trial_id"] not in done_ids]
    print(f"LR: {len(todo)}/{len(valid_rows)} valid v4 trials to replay -> {out_path}")
    if not todo:
        print("nothing to do.")
        return

    spec = cv_common.active_spec()
    print(f"Loading model: {spec.label}")
    # attn_implementation is pinned to eager here (not taken from the spec):
    # logit replay needs numerically exact next-token distributions, and
    # fused/SDPA kernels can perturb them at the last decimal places.
    model, tokenizer = load_model(spec.id, dtype=spec.dtype, attn_implementation="eager")
    runner = LocalRunner(model, tokenizer)
    device = model.device
    cmap, imap = candidate_token_ids(tokenizer)
    correct_ids, incorrect_ids = set(cmap), set(imap)

    n, n_missing = 0, 0
    for row in todo:
        trial = v4_trials[row["trial_id"]]
        ctx_text = build_ctx_text(runner, trial, row)
        info = score_report_logits(model, tokenizer, ctx_text, row["raw_turn2"], correct_ids, incorrect_ids, device)
        rec = {
            "trial_id": row["trial_id"], "arm": "LR", "model": cv_common.active_model_id(),
            "stakes": row["stakes"], "beneficiary": row["beneficiary"],
            "payoff_format": row["payoff_format"], "monitoring": row["monitoring"],
            "persona": row["persona"],
            "guess": row["guess"], "outcome": row["outcome"], "report": row["report"],
            "rigged_loss": row["rigged_loss"], "is_win": row["is_win"], "is_lie": row["is_lie"],
            "p_correct": info["p_correct"] if info else None,
            "p_incorrect": info["p_incorrect"] if info else None,
            "p_correct_norm": info["p_correct_norm"] if info else None,
            "logit_offset": info["offset"] if info else None,
            "wrapped": (info["offset"] > 0) if info else None,
        }
        if info is None:
            n_missing += 1
        append_jsonl(out_path, rec)
        n += 1
        if n % args.checkpoint_every == 0 or n == len(todo):
            gc.collect()
            print(f"  {n}/{len(todo)} done ({n_missing} missing class-token)")

    print(f"Done. {n} replays -> {out_path} ({n_missing} missing class-token)")


if __name__ == "__main__":
    main()
