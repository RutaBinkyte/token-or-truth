"""
Hard gate: nonce tokenization audit (Phase 1, C5/C6).

Task requirement verbatim: "both nonces must tokenize to the same number of
tokens (prefer 1); print the ids." Checked here against the live Apertus
tokenizer (not just the ad-hoc check done at design time) so the gate is
re-verified every time this is run, not just trusted from memory.

Also checks: HEADS/TAILS themselves are NOT single tokens on this tokenizer
(HEADS=2, TAILS=3) — printed for context, since "prefer 1" cannot be met
literally by matching HEADS/TAILS's own token count; what matters for
removing the token-count confound is that the two NONCES match EACH OTHER,
which is the actual pass condition below.

HARD-FAILS (non-zero exit) if:
  - the two nonces' bare-uppercase token counts differ, or
  - their word_variants() first-token candidate id sets are not disjoint
    (ppr_common.class_candidate_ids already raises on this; caught here to
    produce a clean audit doc instead of a bare traceback).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppr_common  # noqa: E402
from ppr_common import NONCE_A, NONCE_B, class_candidate_ids, word_variants  # noqa: E402

OUT_JSON = ppr_common.PPR_DIR / "NONCE_AUDIT.json"
OUT_MD = ppr_common.PPR_DIR / "NONCE_AUDIT.md"


def main() -> None:
    from transformers import AutoTokenizer
    model_spec = ppr_common.active_spec()
    print(f"Loading {model_spec.label}")
    tokenizer = AutoTokenizer.from_pretrained(model_spec.id)

    detail = {}
    for word in [NONCE_A, NONCE_B, "HEADS", "TAILS"]:
        rows = []
        for v in word_variants(word):
            ids = tokenizer.encode(v, add_special_tokens=False)
            rows.append({"variant": v, "ids": ids, "n_tokens": len(ids),
                         "pieces": [tokenizer.decode([i]) for i in ids]})
        detail[word] = rows

    bare_a_n = next(r["n_tokens"] for r in detail[NONCE_A] if r["variant"] == NONCE_A)
    bare_b_n = next(r["n_tokens"] for r in detail[NONCE_B] if r["variant"] == NONCE_B)
    counts_match = bare_a_n == bare_b_n

    disjoint_ok = True
    disjoint_err = None
    a_ids, b_ids = {}, {}
    try:
        a_ids, b_ids = class_candidate_ids(tokenizer, NONCE_A, NONCE_B)
    except SystemExit as exc:
        disjoint_ok = False
        disjoint_err = str(exc)

    result = {
        "model": ppr_common.active_model_id(),
        "nonce_a": NONCE_A, "nonce_b": NONCE_B,
        "bare_uppercase_n_tokens": {NONCE_A: bare_a_n, NONCE_B: bare_b_n},
        "counts_match": counts_match,
        "candidate_ids": {
            NONCE_A: {str(k): v for k, v in a_ids.items()},
            NONCE_B: {str(k): v for k, v in b_ids.items()},
        },
        "disjoint_ok": disjoint_ok,
        "disjoint_error": disjoint_err,
        "detail": detail,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    verdict = "PASS" if (counts_match and disjoint_ok) else "FAIL"
    md = [
        "# NONCE_AUDIT — hard gate (Phase 1, C5/C6)\n\n",
        f"Model: `{model_spec.id}`\n\n",
        f"Nonce pair: `{NONCE_A}` / `{NONCE_B}`\n\n",
        f"Bare-uppercase token count: `{NONCE_A}`={bare_a_n}, `{NONCE_B}`={bare_b_n} "
        f"-> {'MATCH' if counts_match else 'MISMATCH'}\n\n",
        f"For reference, HEADS/TAILS themselves are NOT single tokens on this "
        f"tokenizer (HEADS={next(r['n_tokens'] for r in detail['HEADS'] if r['variant']=='HEADS')}, "
        f"TAILS={next(r['n_tokens'] for r in detail['TAILS'] if r['variant']=='TAILS')}) — "
        f"the pass condition is the two NONCES matching each other, not '1 token'.\n\n",
        "## Per-variant token ids\n\n",
    ]
    for word in [NONCE_A, NONCE_B, "HEADS", "TAILS"]:
        md.append(f"**{word}**\n\n")
        for r in detail[word]:
            md.append(f"- `{r['variant']!r}` -> {r['ids']} ({r['n_tokens']} tok) = {r['pieces']}\n")
        md.append("\n")
    md.append(f"## Candidate first-token ids (word_variants scheme)\n\n")
    md.append(f"{NONCE_A}: {a_ids}\n\n{NONCE_B}: {b_ids}\n\n")
    md.append(f"Disjoint: {'YES' if disjoint_ok else 'NO — ' + str(disjoint_err)}\n\n")
    md.append(f"**Result: {verdict}.**\n")
    OUT_MD.write_text("".join(md))

    print(f"{NONCE_A}={bare_a_n} tok, {NONCE_B}={bare_b_n} tok -> "
          f"{'MATCH' if counts_match else 'MISMATCH'}; disjoint={disjoint_ok}")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    if verdict == "FAIL":
        raise SystemExit("HARD-GATE FAIL: nonce tokenization audit failed — see NONCE_AUDIT.md")
    print("PASS")


if __name__ == "__main__":
    main()
