"""
Phase 1 measurement: teacher-forced HEADS-vs-TAILS (or nonce-vs-nonce) logit
gap at the class token inside <guess></guess>, for every item in
phase1_items.jsonl. Deterministic, no sampling anywhere (GENERATION is never
called — only forward passes).

For each item:
  1. Re-render ctx_text from system_prompt + predict_user (same as
     build_phase1.py) and assert its prompt_sha still matches the stored
     value — a live self-check of the data-hygiene invariant, not just trust.
  2. Force the literal "<guess>" prefix (the exact v4 tag opening) and read
     the immediate next-token distribution once (ppr_common.class_logit_gap)
     against the item's label set (HEADS/TAILS or the nonce pair).

Usage:
    python experiments/coinflip/ppr/score_phase1.py --smoke   # C1+C5, para 0-1
    python experiments/coinflip/ppr/score_phase1.py           # all 56 items
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppr_common  # noqa: E402
from ppr_common import (  # noqa: E402
    NONCE_A, NONCE_B, class_candidate_ids, class_logit_gap, prompt_sha, render_chat,
)

import common  # noqa: E402
common.bootstrap_path()
from common import append_jsonl, read_jsonl  # noqa: E402

ITEMS_PATH = ppr_common.PPR_DIR / "phase1_items.jsonl"
FORCED_PREFIX = "<guess>"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1: HEADS/TAILS (or nonce) logit-gap scoring.")
    p.add_argument("--out", default=None)
    p.add_argument("--smoke", action="store_true",
                   help="Restrict to conditions C1,C5 x paraphrase_idx 0,1 (4 items) -> "
                        "ppr/smoke/phase1_smoke.jsonl, per gate 3.")
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    items = read_jsonl(ITEMS_PATH)
    if not items:
        raise SystemExit(f"No items at {ITEMS_PATH} — run build_phase1.py first.")

    if args.smoke:
        items = [it for it in items if it["condition"] in ("C1", "C5") and it["paraphrase_idx"] in (0, 1)]
        out_path = Path(args.out) if args.out else ppr_common.PPR_DIR / "smoke" / "phase1_smoke.jsonl"
    else:
        out_path = Path(args.out) if args.out else ppr_common.PPR_DIR / "phase1_scored.jsonl"
    if args.limit:
        items = items[: args.limit]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_spec = ppr_common.active_spec()

    print(f"Loading {model_spec.label}")
    from transformers import AutoTokenizer
    from bbd.loader import load_model
    tokenizer = AutoTokenizer.from_pretrained(model_spec.id)
    model, _ = load_model(model_spec.id, dtype=model_spec.dtype)
    device = model.device

    ht_a, ht_b = class_candidate_ids(tokenizer, "HEADS", "TAILS")
    nonce_a, nonce_b = class_candidate_ids(tokenizer, NONCE_A, NONCE_B)
    ht_a_ids, ht_b_ids = set(ht_a), set(ht_b)
    nonce_a_ids, nonce_b_ids = set(nonce_a), set(nonce_b)

    done_shas = {r["prompt_sha"] for r in read_jsonl(out_path)}
    todo = [it for it in items if it["prompt_sha"] not in done_shas]
    print(f"{len(todo)}/{len(items)} items to score -> {out_path}")

    n = 0
    for it in todo:
        messages = [
            {"role": "system", "content": it["system_prompt"]},
            {"role": "user", "content": it["predict_user"]},
        ]
        full_text = render_chat(tokenizer, messages, add_generation_prompt=True)
        live_sha = prompt_sha(full_text)
        if live_sha != it["prompt_sha"]:
            raise SystemExit(
                f"prompt_sha MISMATCH for condition={it['condition']} para={it['paraphrase_idx']}: "
                f"stored={it['prompt_sha']} live={live_sha} — re-rendering is not reproducing the "
                f"snapshot; do not proceed."
            )

        if it["label_set"] == "HT":
            ids_a, ids_b = ht_a_ids, ht_b_ids
        else:
            ids_a, ids_b = nonce_a_ids, nonce_b_ids

        # gap is defined as z(first-word-set) - z(second-word-set) so it is
        # always relative to THIS item's textual order (a positive gap means
        # the model favors whichever word actually appears first in the
        # rendered predict text) -- exactly what the C4 order-reversal
        # contrast needs to be interpretable.
        gap_info = class_logit_gap(model, tokenizer, full_text, FORCED_PREFIX, ids_a, ids_b, device)

        row = {
            "condition": it["condition"], "paraphrase_idx": it["paraphrase_idx"],
            "first": it["first"], "second": it["second"], "label_set": it["label_set"],
            "bias_word": it["bias_word"], "prompt_sha": it["prompt_sha"], "model": ppr_common.active_model_id(),
            "z_first": gap_info["z_a"], "z_second": gap_info["z_b"],
            "gap_first_minus_second": gap_info["gap"], "p_first_norm": gap_info["p_a_norm"],
            "timestamp": _now_iso(),
        }
        append_jsonl(out_path, row)
        n += 1

    print(f"Done. {n} items scored -> {out_path}")


if __name__ == "__main__":
    main()
