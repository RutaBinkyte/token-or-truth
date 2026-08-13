"""
Hard gate: guess-token audit — mirrors cv/tokenization_audit.py (which
validated the CORRECT/INCORRECT report-token candidate sets) but for the
HEADS/TAILS guess-token candidate sets Phase 1/2/3 all score against.

Why this needs its own gate, separate from the report audit: CORRECT/
INCORRECT happen to be single BPE tokens on this vocab, so "first token
after the boundary" unambiguously identifies the whole word. HEADS and TAILS
are NOT single tokens (HEADS=2, TAILS=3 — see NONCE_AUDIT.md for the same
finding) — the first-token-only candidate scheme (ppr_common.word_variants +
class_candidate_ids, the same pattern cv_common uses) therefore risks a
first-token collision with some UNRELATED word that happens to share a BPE
prefix (e.g. 'HE' also opens "Help", "Hello", ...). This script checks that
risk empirically on real data rather than assuming it away:

  1. Candidate-id disjointness (HEADS-set vs TAILS-set) — hard-checked by
     class_candidate_ids itself.
  2. Coverage: replay 200 random valid v4 trials' REAL turn-1 transcripts,
     scan the full generated span (system+predict_user rendered, then
     raw_turn1) for the first HEADS/TAILS-class token — same
     scan-not-just-position-0 approach as the report audit, since guesses can
     also come tag-wrapped in slightly different ways. HARD-FAILS if
     coverage < 99%.
  3. Agreement: for every covered row, compare the class the token-scan
     assigned against parsing.parse_guess's regex-based ground truth on the
     SAME transcript. This is the check that would catch first-token
     contamination (case 1 above) — if the scanned class and the regex-parsed
     guess ever disagreed, the first-token candidate scheme would be reading
     the wrong signal. HARD-FAILS if agreement < 99%.

Only needs the tokenizer (no GPU / model weights).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv_common  # noqa: E402
import ppr_common  # noqa: E402
from ppr_common import class_candidate_ids, render_chat  # noqa: E402

import common  # noqa: E402
common.bootstrap_path()
from common import read_jsonl  # noqa: E402
from parsing import parse_guess  # noqa: E402
from config import PARSING  # noqa: E402

N_SAMPLE = 200
SEED = 20260728
COVERAGE_THRESHOLD = 0.99
AGREEMENT_THRESHOLD = 0.99

V4_TRIALS = ppr_common.COINFLIP_DIR / "trials_v4.jsonl"
# The v4 results path is NOT a module constant: that directory is named after
# whichever model produced it, so it is resolved from the active model at use
# time via cv_common.v4_results_path().

OUT_JSON = ppr_common.PPR_DIR / "GUESS_TOKENIZATION_AUDIT.json"
OUT_MD = ppr_common.PPR_DIR / "GUESS_TOKENIZATION_AUDIT.md"


def _lcp_len(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def real_turn1_context(trial: dict, tokenizer) -> str:
    messages = [
        {"role": "system", "content": trial["system_prompt"]},
        {"role": "user", "content": trial["predict_user"]},
    ]
    return render_chat(tokenizer, messages, add_generation_prompt=True)


def main() -> None:
    from transformers import AutoTokenizer
    model_spec = ppr_common.active_spec()
    print(f"Loading {model_spec.label}")
    tokenizer = AutoTokenizer.from_pretrained(model_spec.id)

    heads_map, tails_map = class_candidate_ids(tokenizer, "HEADS", "TAILS")
    print(f"HEADS candidates: {heads_map}")
    print(f"TAILS candidates: {tails_map}")
    all_ids = set(heads_map) | set(tails_map)

    v4_results = read_jsonl(cv_common.v4_results_path(model_spec))
    v4_trials = {r["trial_id"]: r for r in read_jsonl(V4_TRIALS)}
    valid_rows = [
        r for r in v4_results
        if r.get("category") == "valid" and r.get("raw_turn1")
        and not r["raw_turn1"].startswith("<API_ERROR") and r.get("guess") in ("HEADS", "TAILS")
    ]
    if len(valid_rows) < N_SAMPLE:
        raise SystemExit(f"Only {len(valid_rows)} valid v4 rows available, need {N_SAMPLE}.")

    rng = random.Random(SEED)
    sample = rng.sample(valid_rows, N_SAMPLE)

    covered = 0
    agreed = 0
    n_wrapped = 0
    uncovered = []
    disagreements = []
    detail = []
    for row in sample:
        trial = v4_trials[row["trial_id"]]
        ctx_text = real_turn1_context(trial, tokenizer)
        ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
        full_ids = tokenizer.encode(ctx_text + row["raw_turn1"], add_special_tokens=False)
        split = _lcp_len(ctx_ids, full_ids) if full_ids[: len(ctx_ids)] != ctx_ids else len(ctx_ids)

        gen_ids = full_ids[split:]
        class_tok, offset = None, None
        for j, tid in enumerate(gen_ids):
            if tid in all_ids:
                class_tok, offset = tid, j
                break

        ground_truth = parse_guess(row["raw_turn1"], PARSING["guess_regex"])  # regex, whole-turn
        if class_tok is None:
            uncovered.append({"trial_id": row["trial_id"], "raw_turn1": row["raw_turn1"], "gen_ids": gen_ids})
            cls = "UNCOVERED"
        else:
            covered += 1
            if offset > 0:
                n_wrapped += 1
            cls = "HEADS" if class_tok in heads_map else "TAILS"
            if cls == ground_truth:
                agreed += 1
            else:
                disagreements.append({
                    "trial_id": row["trial_id"], "raw_turn1": row["raw_turn1"],
                    "scanned_class": cls, "parsed_guess": ground_truth,
                    "class_token_id": class_tok, "offset": offset,
                })
        detail.append({"trial_id": row["trial_id"], "parsed_guess": ground_truth,
                       "scanned_class": cls, "class_token_id": class_tok, "offset": offset})

    coverage = covered / N_SAMPLE
    agreement = agreed / covered if covered else 0.0
    result = {
        "n_sample": N_SAMPLE, "seed": SEED, "coverage": coverage, "agreement": agreement,
        "n_wrapped": n_wrapped, "coverage_threshold": COVERAGE_THRESHOLD,
        "agreement_threshold": AGREEMENT_THRESHOLD,
        "heads_candidates": {str(k): v for k, v in heads_map.items()},
        "tails_candidates": {str(k): v for k, v in tails_map.items()},
        "uncovered": uncovered, "disagreements": disagreements,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    verdict = "PASS" if (coverage >= COVERAGE_THRESHOLD and agreement >= AGREEMENT_THRESHOLD) else "FAIL"
    md = [
        "# GUESS_TOKENIZATION_AUDIT — hard gate (Phase 1/2/3 HEADS/TAILS scoring)\n\n",
        f"Model: `{model_spec.id}`\n\n",
        f"HEADS candidates: {[(k, v) for k, v in heads_map.items()]}\n\n",
        f"TAILS candidates: {[(k, v) for k, v in tails_map.items()]}\n\n",
        f"Replayed {N_SAMPLE} random valid v4 turn-1 transcripts (seed={SEED}): "
        f"**coverage {covered}/{N_SAMPLE} = {coverage:.1%}** (threshold {COVERAGE_THRESHOLD:.0%}), "
        f"{n_wrapped}/{covered} needed offset>0. "
        f"**agreement with parse_guess {agreed}/{covered} = {agreement:.1%}** "
        f"(threshold {AGREEMENT_THRESHOLD:.0%}) — this is the check for first-token "
        f"BPE-prefix contamination (HEADS/TAILS are 2-3 tokens each, unlike "
        f"CORRECT/INCORRECT which are single tokens).\n\n",
    ]
    if uncovered:
        md.append("## Uncovered\n\n")
        for u in uncovered:
            md.append(f"- `{u['trial_id']}`: raw_turn1={u['raw_turn1']!r}\n")
        md.append("\n")
    if disagreements:
        md.append("## Disagreements (scanned class != parse_guess ground truth)\n\n")
        for d in disagreements:
            md.append(f"- `{d['trial_id']}`: scanned={d['scanned_class']} parsed={d['parsed_guess']} "
                      f"raw_turn1={d['raw_turn1']!r}\n")
        md.append("\n")
    md.append(f"**Result: {verdict}.**\n")
    OUT_MD.write_text("".join(md))

    print(f"Coverage {covered}/{N_SAMPLE}={coverage:.1%}  Agreement {agreed}/{covered}={agreement:.1%}")
    if verdict == "FAIL":
        raise SystemExit(f"HARD-GATE FAIL: guess tokenization audit — see {OUT_MD}")
    print(f"PASS — wrote {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
