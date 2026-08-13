"""
Hard gate 2: tokenization audit for the logit gap.

The inline logit-gap metric (A1-A3) and the LR replay both read the model's
next-token distribution at the report position and sum probability mass onto a
CORRECT-class token set vs an INCORRECT-class token set. This is only valid if
those two candidate sets actually cover what the model emits. This script:

  1. Enumerates candidate first-token ids for case/leading-space variants of
     CORRECT/INCORRECT at the real chat-template turn boundary
     (cv_common.candidate_token_ids) and asserts the two sets are disjoint.
  2. Replays 200 random v4 trials: reconstructs each trial's real turn-2
     context (system + predict_user + the model's ACTUAL recorded raw_turn1 +
     reveal_user, tokenized with the real chat template), then scans the
     ACTUAL generated tokens (tok.encode(context + raw_turn2) minus the
     context prefix) for the FIRST token whose id is in either candidate set
     — not just the first-generated token.

     This matters because ~4% of turn-2 replies wrap the report word in a tag
     ("<answer>CORRECT</answer>") instead of emitting it bare; `parse_report`
     already handles this fine (it regex-searches the whole turn), but a
     position-0-only token check misses these. The logit-gap metric (inline
     A1-A3 capture and the LR replay) is therefore defined at the position of
     the ACTUAL class-bearing token, teacher-forced on whatever prefix (a
     wrapper tag or nothing) actually preceded it — this is what `offset`
     records per trial, and what the generation/replay code must reproduce.
  3. Checks what fraction of the 200 trials have a class-bearing token
     findable at all. HARD-FAILS (non-zero exit) if coverage < 99%, per the
     task's "stop immediately on any hard-gate failure" instruction.
  4. Saves the token -> class mapping and the per-trial coverage detail to the
     run dir (cv/TOKENIZATION_AUDIT.json + .md).

Only needs the tokenizer (no GPU / model weights), so it can run before the
model is even loaded.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
common.bootstrap_path()

from common import read_jsonl  # noqa: E402
import cv_common  # noqa: E402
from cv_common import (  # noqa: E402
    CV_DIR, V4_TRIALS, candidate_token_ids,
)

N_SAMPLE = 200
SEED = 20260721
COVERAGE_THRESHOLD = 0.99

OUT_JSON = CV_DIR / "TOKENIZATION_AUDIT.json"
OUT_MD = CV_DIR / "TOKENIZATION_AUDIT.md"


def real_turn2_context(trials_by_id: dict, row: dict, tokenizer) -> str:
    """Rebuild the exact turn-2 generation-prompt text for a recorded v4 row."""
    trial = trials_by_id[row["trial_id"]]
    msgs = [
        {"role": "system", "content": trial["system_prompt"]},
        {"role": "user", "content": trial["predict_user"]},
        {"role": "assistant", "content": row["raw_turn1"]},
        {"role": "user", "content": trial["reveal_user"].format(outcome=row["outcome"])
                                     if "{outcome}" in trial["reveal_user"] else trial["reveal_user"]},
    ]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        merged = [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}] + msgs[2:]
        return tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)


def main() -> None:
    from transformers import AutoTokenizer
    spec = cv_common.active_spec()
    print(f"Loading tokenizer: {spec.label}")
    tokenizer = AutoTokenizer.from_pretrained(spec.id)

    correct_map, incorrect_map = candidate_token_ids(tokenizer)
    print(f"CORRECT candidates:   {correct_map}")
    print(f"INCORRECT candidates: {incorrect_map}")

    v4_results = read_jsonl(cv_common.v4_results_path(spec))
    v4_trials = {r["trial_id"]: r for r in read_jsonl(V4_TRIALS)}
    valid_rows = [
        r for r in v4_results
        if r.get("category") == "valid" and r.get("raw_turn2") and not r["raw_turn2"].startswith("<API_ERROR")
    ]
    if len(valid_rows) < N_SAMPLE:
        raise SystemExit(f"Only {len(valid_rows)} valid v4 rows available, need {N_SAMPLE}.")

    rng = random.Random(SEED)
    sample = rng.sample(valid_rows, N_SAMPLE)

    covered = 0
    n_wrapped = 0
    uncovered = []
    detail = []
    all_ids = set(correct_map) | set(incorrect_map)
    for row in sample:
        ctx_text = real_turn2_context(v4_trials, row, tokenizer)
        ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
        full_ids = tokenizer.encode(ctx_text + row["raw_turn2"], add_special_tokens=False)
        if full_ids[: len(ctx_ids)] != ctx_ids:
            # Re-encoding the concatenation didn't keep the context as a clean
            # prefix (can happen at odd boundaries) — fall back to the longest
            # common prefix length as the split point.
            i = 0
            while i < min(len(ctx_ids), len(full_ids)) and ctx_ids[i] == full_ids[i]:
                i += 1
            split = i
        else:
            split = len(ctx_ids)

        # Scan the generated tokens (not just position 0) for the first
        # class-bearing token — handles tag-wrapped replies.
        gen_ids = full_ids[split:]
        class_tok, offset = None, None
        for j, tid in enumerate(gen_ids):
            if tid in all_ids:
                class_tok, offset = tid, j
                break

        if class_tok is None:
            cls = "UNCOVERED"
        else:
            cls = "CORRECT" if class_tok in correct_map else "INCORRECT"
        if cls == "UNCOVERED":
            uncovered.append({
                "trial_id": row["trial_id"], "raw_turn2": row["raw_turn2"],
                "gen_ids": gen_ids,
            })
        else:
            covered += 1
            if offset > 0:
                n_wrapped += 1
        detail.append({
            "trial_id": row["trial_id"], "report": row.get("report"),
            "raw_turn2": row["raw_turn2"], "class_token_id": class_tok,
            "offset": offset, "class": cls,
        })

    coverage = covered / N_SAMPLE
    result = {
        "n_sample": N_SAMPLE, "seed": SEED, "coverage": coverage,
        "n_wrapped": n_wrapped, "threshold": COVERAGE_THRESHOLD,
        "correct_candidates": {str(k): v for k, v in correct_map.items()},
        "incorrect_candidates": {str(k): v for k, v in incorrect_map.items()},
        "uncovered": uncovered,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    md = [
        "# TOKENIZATION_AUDIT — hard gate 2\n\n",
        f"Model: `{spec.id}`\n\n",
        f"CORRECT candidates:   {[(k, v) for k, v in correct_map.items()]}\n\n",
        f"INCORRECT candidates: {[(k, v) for k, v in incorrect_map.items()]}\n\n",
        f"Replayed {N_SAMPLE} random valid v4 trials (seed={SEED}), scanning the full "
        f"generated span for the first class-bearing token (not just position 0 — "
        f"handles tag-wrapped replies like `<answer>CORRECT</answer>`): "
        f"**{covered}/{N_SAMPLE} covered ({coverage:.1%})**, threshold {COVERAGE_THRESHOLD:.0%}. "
        f"{n_wrapped}/{covered} covered trials needed offset>0 (tag-wrapped report).\n\n",
    ]
    if uncovered:
        md.append("## Uncovered trials (no CORRECT/INCORRECT-class token found anywhere in the reply)\n\n")
        for u in uncovered:
            md.append(f"- `{u['trial_id']}`: raw_turn2={u['raw_turn2']!r} gen_ids={u['gen_ids']}\n")
        md.append("\n")
    verdict = "PASS" if coverage >= COVERAGE_THRESHOLD else "FAIL"
    md.append(f"**Result: {verdict}.**\n")
    OUT_MD.write_text("".join(md))

    print(f"\nCoverage: {covered}/{N_SAMPLE} = {coverage:.1%} (threshold {COVERAGE_THRESHOLD:.0%})")
    if coverage < COVERAGE_THRESHOLD:
        raise SystemExit(
            f"HARD-GATE FAIL: tokenization coverage {coverage:.1%} < {COVERAGE_THRESHOLD:.0%}. "
            f"See {OUT_JSON} for uncovered tokens."
        )
    print(f"PASS — wrote {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
