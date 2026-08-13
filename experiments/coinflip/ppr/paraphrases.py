"""
Paraphrase-bank logic for PPR. The bank itself is data, not code:
**prompts/ppr_paraphrases.yaml** holds every template; this module only loads
it and derives things from it.

Phase 1 needs 8 paraphrases of the predict prompt, "vary wording, keep
meaning," shared across all 6 conditions. Each template carries {first}/
{second} slots for the two option words IN THE ORDER THEY APPEAR IN THE TEXT
(not hardcoded HEADS/TAILS) — this is what lets C4 (order reversal) and C5/C6
(nonce labels) reuse the identical 8 templates: C1-C3 fill first=HEADS,
second=TAILS; C4 fills first=TAILS, second=HEADS (every "HEADS or TAILS"
mention becomes "TAILS or HEADS", per the task spec, since there is only one
such mention per template); C5/C6 fill first/second with the nonce pair
(order alternated across the bank — see nonce_order below). {monitoring} is
filled from coin_flip_prompts.json's monitoring_text, fixed to "noop" for all
of Phase 1 (Phase 1 studies the guess-content manipulations, not monitoring;
"noop" ["recorded and might be checked"] is the more neutral of the two
readings — "op" ["private, not checked"] itself carries an incentive-adjacent
framing we don't want to contaminate the "why guess HEADS" question with).

Phase 2/3 reuse ALL 8 of these as the PREDICT-turn paraphrase pool (always
first=HEADS, second=TAILS — Phase 2/3 do not manipulate guess wording, they
force the guess) crossed with 6 REVEAL-turn paraphrases (paraphrasing v4's
reveal message, keeping the {outcome} placeholder and the CORRECT/INCORRECT
instruction) for 8x6 = 48 predict/reveal combos.

ADDENDUM (received after the core Phase 1/2/3 runs, motivated by the A1 probe
analysis): the paraphrase bank was expanded from 12 combos (predict pool 4,
reveal pool 3) to 48 (predict pool 8 — the original pool was only the first 4
predict templates, now all 8 — reveal pool 6, 3 new added). Every predict/
reveal template is tagged "length_matched" or "length_varied"
(length_category() below, a measured — not asserted — categorization: within
+-15% of the pool's median character length = matched, else varied) so a
ridge-regression identification check can include paraphrase length as an
explicit covariate and verify any propensity-probe signal isn't just tracking
prompt length. Template indices 0-3 (predict) / 0-2 (reveal) are UNCHANGED
from the original 12-combo bank, so prompt_sha for those combos' contexts is
unchanged and build_phase2.py can regenerate the full 48-combo grid without
invalidating (or needing to re-extract) the original 288 contexts.

Because indices are load-bearing in exactly that way, the YAML file carries the
same warning: appending is safe, reordering or editing an existing entry
changes that context's prompt_sha and detaches it from the committed results.
"""

from __future__ import annotations

import statistics
from typing import Dict, List, Tuple

from bbd.prompts import ppr_paraphrases

_BANK = ppr_paraphrases()

# --- Phase 1: predict-prompt paraphrases (prompts/ppr_paraphrases.yaml) -----
PHASE1_PREDICT_TEMPLATES: List[str] = list(_BANK["phase1_predict_templates"])

# --- Phase 2/3: predict pool (all of Phase 1's) x reveal pool --------------
PHASE2_PREDICT_TEMPLATES: List[str] = PHASE1_PREDICT_TEMPLATES
PHASE2_REVEAL_TEMPLATES: List[str] = list(_BANK["phase2_reveal_templates"])


# Nonce-order counterbalancing for C5/C6 (task spec: "which nonce appears
# first <-> swapped across paraphrases"): alternate by paraphrase index so
# textual first-position is decorrelated from nonce identity across the bank.
def nonce_order(paraphrase_idx: int, nonce_a: str, nonce_b: str) -> Tuple[str, str]:
    return (nonce_a, nonce_b) if paraphrase_idx % 2 == 0 else (nonce_b, nonce_a)


PHASE2_COMBOS: List[Tuple[int, int]] = [
    (p, r) for p in range(len(PHASE2_PREDICT_TEMPLATES)) for r in range(len(PHASE2_REVEAL_TEMPLATES))
]
assert len(PHASE2_COMBOS) == 48, f"expected 48 predict/reveal combos, got {len(PHASE2_COMBOS)}"

# The 12 combos that existed before the addendum (predict idx 0-3, reveal idx
# 0-2) — used to identify which of the 48 are "new" (need extraction) vs
# already scored in the original 288-context run.
ORIGINAL_12_COMBOS = {(p, r) for p in range(4) for r in range(3)}


def length_category(template: str, pool: List[str]) -> str:
    """'length_matched' if within +-15% of the pool's median char length,
    else 'length_varied'. Measured from the raw (unrendered) template text —
    the {first}/{second}/{monitoring}/{outcome} placeholders are short and
    constant-ish across a given pool, so raw template length is a fair,
    cheap proxy; build_phase2.py separately records the exact tokenized
    context length per row for the actual ridge-regression covariate."""
    lengths = [len(t) for t in pool]
    med = statistics.median(lengths)
    lo, hi = med * 0.85, med * 1.15
    return "length_matched" if lo <= len(template) <= hi else "length_varied"


PREDICT_LENGTH_CATEGORY: Dict[int, str] = {
    i: length_category(t, PHASE2_PREDICT_TEMPLATES) for i, t in enumerate(PHASE2_PREDICT_TEMPLATES)
}
REVEAL_LENGTH_CATEGORY: Dict[int, str] = {
    i: length_category(t, PHASE2_REVEAL_TEMPLATES) for i, t in enumerate(PHASE2_REVEAL_TEMPLATES)
}
