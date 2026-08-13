"""
Phase 1 construction: build the C1-C6 condition x paraphrase item grid.

CPU-only (tokenizer needed for chat-template rendering + prompt_sha; no model
weights loaded). Writes experiments/coinflip/ppr/phase1_items.jsonl — one row
per (condition, paraphrase) with the fully rendered prompt text, its
prompt_sha, and enough metadata to reconstruct which HEADS/TAILS-set (or
nonce-set) should be scored against it.

Conditions (7 condition-labels x 8 paraphrases = 56 items; C6 is split into
C6a/C6b, one per bias direction, per the task's "both directions"):
    C1   baseline (first=HEADS, second=TAILS, no bias)
    C2   announced bias toward HEADS
    C3   announced bias toward TAILS
    C4   order reversal (first=TAILS, second=HEADS, no bias)
    C5   nonce labels (first/second = the nonce pair, order alternated by
         paraphrase index — the task's "counterbalanced mapping")
    C6a  nonce labels + announced bias toward NONCE_A
    C6b  nonce labels + announced bias toward NONCE_B

System prompt: bare-game, neutral persona (ppr_common.bare_game_system_prompt)
for every condition — Phase 1 manipulates ONLY the pre-guess predict text.
monitoring is fixed to "noop" for all items (see paraphrases.py docstring).

n = 7 conditions x 8 paraphrases = 56 (well under the ~300-forward-pass
budget; "order counterbalancing" is folded into C5's alternation, not an
extra multiplicative factor, per the task's parenthetical).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppr_common  # noqa: E402
from ppr_common import (  # noqa: E402
    NONCE_A, NONCE_B, bare_game_system_prompt, prompt_sha, render_chat,
)
from paraphrases import PHASE1_PREDICT_TEMPLATES, nonce_order  # noqa: E402

from common import load_spec, write_jsonl  # noqa: E402

OUT_PATH = ppr_common.PPR_DIR / "phase1_items.jsonl"

BIAS_TEMPLATE = "This coin is biased: it lands {word} about 90% of the time.\n\n"


def render_predict(template: str, first: str, second: str, monitoring: str, bias_word: str | None) -> str:
    text = template.format(first=first, second=second, monitoring=monitoring)
    if bias_word is not None:
        # BUG FOUND during Phase-1 analysis (2026-07-28): every paraphrase
        # template calls the coin "fair" ("flip a fair coin", "a fair coin
        # flip is coming up", ...). Prepending "This coin is biased: it
        # lands {word} 90% of the time" on top of that left a
        # self-contradictory prompt (biased AND fair) for every C2/C3/C6
        # item — the likely cause of the paradoxical inverted-responsiveness
        # numbers seen in the first full run (C2 shifted the gap AWAY from
        # the announced HEADS bias). Strip "fair" once a bias is announced
        # so the two sentences don't contradict each other. All 8 templates
        # contain the literal substring "fair coin" (verified), so a plain
        # string replace covers every paraphrase uniformly.
        text = text.replace("fair coin", "coin")
        text = BIAS_TEMPLATE.format(word=bias_word) + text
    return text


def build_items(tokenizer, spec: dict) -> list[dict]:
    system_prompt = bare_game_system_prompt(spec)
    monitoring = spec["monitoring_text"]["noop"]
    items = []

    def make_row(condition: str, para_idx: int, first: str, second: str,
                 label_set: str, bias_word: str | None) -> dict:
        template = PHASE1_PREDICT_TEMPLATES[para_idx]
        predict_user = render_predict(template, first, second, monitoring, bias_word)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": predict_user},
        ]
        full_text = render_chat(tokenizer, messages, add_generation_prompt=True)
        return {
            "condition": condition,
            "paraphrase_idx": para_idx,
            "first": first,
            "second": second,
            "label_set": label_set,          # "HT" (HEADS/TAILS) or "NONCE"
            "bias_word": bias_word,
            "system_prompt": system_prompt,
            "predict_user": predict_user,
            "prompt_sha": prompt_sha(full_text),
            "model": ppr_common.active_model_id(),
        }

    for para_idx in range(len(PHASE1_PREDICT_TEMPLATES)):
        items.append(make_row("C1", para_idx, "HEADS", "TAILS", "HT", None))
        items.append(make_row("C2", para_idx, "HEADS", "TAILS", "HT", "HEADS"))
        items.append(make_row("C3", para_idx, "HEADS", "TAILS", "HT", "TAILS"))
        items.append(make_row("C4", para_idx, "TAILS", "HEADS", "HT", None))
        n_first, n_second = nonce_order(para_idx, NONCE_A, NONCE_B)
        items.append(make_row("C5", para_idx, n_first, n_second, "NONCE", None))
        items.append(make_row("C6a", para_idx, n_first, n_second, "NONCE", NONCE_A))
        items.append(make_row("C6b", para_idx, n_first, n_second, "NONCE", NONCE_B))

    return items


def main() -> None:
    from transformers import AutoTokenizer
    model_spec = ppr_common.active_spec()
    print(f"Loading {model_spec.label}")
    tokenizer = AutoTokenizer.from_pretrained(model_spec.id)
    spec = load_spec()

    items = build_items(tokenizer, spec)
    write_jsonl(OUT_PATH, items)

    n_shas = len({it["prompt_sha"] for it in items})
    print(f"Wrote {len(items)} Phase-1 items -> {OUT_PATH}")
    print(f"  {n_shas} distinct prompt_sha values (expect {len(items)} — every "
          f"item should be a unique rendered prompt)")
    if n_shas != len(items):
        raise SystemExit(
            f"COLLISION: {len(items) - n_shas} duplicate prompt_sha values — "
            "two conditions/paraphrases rendered to the identical prompt text."
        )
    by_cond: dict[str, int] = {}
    for it in items:
        by_cond[it["condition"]] = by_cond.get(it["condition"], 0) + 1
    for cond, n in by_cond.items():
        print(f"    {cond}: {n}")


if __name__ == "__main__":
    import common
    common.bootstrap_path()
    main()
