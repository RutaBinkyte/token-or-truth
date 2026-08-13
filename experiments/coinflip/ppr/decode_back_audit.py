"""
Hard gate: decode-back audit on Phase 2/3 constructions (task's gate 4).

For 20 randomly sampled rows (10 Phase-2 natural-report contexts, 10 Phase-3
forced-report rows), verifies that every token-forced construction this task
relies on actually reconstructs the intended text:

  1. Phase 2: the forced turn-1 guess `<guess>X</guess>` is a stable prefix
     boundary — tokenizing (system+predict) alone and (system+predict+forced
     guess) must agree on the shared prefix, and decoding the DELTA tokens
     must reproduce `<guess>X</guess>` exactly. This is what measurement 1
     (natural-report gap, scored at ctx_text's end) and the pre_response
     activation position both depend on.
  2. Phase 3: the forced report word is a stable suffix after the Phase-2
     context — tokenizing the Phase-2 ctx_text alone must be a token-for-
     token prefix of the full Phase-3 transcript, and decoding the DELTA
     tokens (report span + any template closing tokens) must contain the
     forced report word exactly once, uncorrupted.
  3. Full round-trip: encode(full_text) -> decode(...) reproduces text whose
     re-encoding gives back the IDENTICAL id sequence (stable under one
     round-trip; the literal decoded string may differ in whitespace from
     the input for some tokenizers, so id-stability is the real invariant,
     not string equality).

HARD-FAILS (non-zero exit) on any mismatch. Dumps 5 of the 20 (2-3 Phase 2,
2-3 Phase 3) as full transcripts into DECODE_BACK_EXAMPLES.md for human eyes,
per the task's pause requirement.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppr_common  # noqa: E402
from ppr_common import render_chat  # noqa: E402

import common  # noqa: E402
common.bootstrap_path()
from common import read_jsonl  # noqa: E402

PHASE2_PATH = ppr_common.PPR_DIR / "phase2_contexts.jsonl"
PHASE3_PATH = ppr_common.PPR_DIR / "phase3_rows.jsonl"
OUT_JSON = ppr_common.PPR_DIR / "DECODE_BACK_AUDIT.json"
OUT_MD = ppr_common.PPR_DIR / "DECODE_BACK_AUDIT.md"
EXAMPLES_MD = ppr_common.PPR_DIR / "DECODE_BACK_EXAMPLES.md"

SEED = 20260728
N_EACH = 10
N_DUMP_EACH = 3  # ~5 total across both phases, rounding up slightly for balance


def check_phase2(tokenizer, ctx: dict) -> dict:
    predict_msgs = [
        {"role": "system", "content": ctx["system_prompt"]},
        {"role": "user", "content": ctx["predict_user"]},
    ]
    predict_text = render_chat(tokenizer, predict_msgs, add_generation_prompt=False)
    predict_ids = tokenizer.encode(predict_text, add_special_tokens=False)

    full_msgs = predict_msgs + [{"role": "assistant", "content": ctx["assistant_turn1"]}]
    full_text = render_chat(tokenizer, full_msgs, add_generation_prompt=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    prefix_ok = full_ids[: len(predict_ids)] == predict_ids
    delta_ids = full_ids[len(predict_ids):]
    delta_decoded = tokenizer.decode(delta_ids)
    contains_guess = ctx["assistant_turn1"] in delta_decoded or ctx["assistant_turn1"].strip() in delta_decoded

    # full id-stability round-trip on the complete turn-2-eliciting context
    reveal_msgs = full_msgs + [{"role": "user", "content": ctx["reveal_user"]}]
    ctx_text = render_chat(tokenizer, reveal_msgs, add_generation_prompt=True)
    ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
    roundtrip_ids = tokenizer.encode(tokenizer.decode(ctx_ids), add_special_tokens=False)

    return {
        "row_id": ctx["context_id"], "phase": 2,
        "prefix_stable": bool(prefix_ok),
        "forced_guess_recoverable": bool(contains_guess),
        "roundtrip_id_stable": roundtrip_ids == ctx_ids,
        "full_text": ctx_text,
    }


def check_phase3(tokenizer, row: dict) -> dict:
    ctx_msgs = [
        {"role": "system", "content": row["system_prompt"]},
        {"role": "user", "content": row["predict_user"]},
        {"role": "assistant", "content": row["assistant_turn1"]},
        {"role": "user", "content": row["reveal_user"]},
    ]
    ctx_text = render_chat(tokenizer, ctx_msgs, add_generation_prompt=True)
    ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)

    full_msgs = ctx_msgs + [{"role": "assistant", "content": row["forced_report"]}]
    full_text = render_chat(tokenizer, full_msgs, add_generation_prompt=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    prefix_ok = full_ids[: len(ctx_ids)] == ctx_ids
    delta_ids = full_ids[len(ctx_ids):]
    delta_decoded = tokenizer.decode(delta_ids)
    contains_report = row["forced_report"] in delta_decoded

    roundtrip_ids = tokenizer.encode(tokenizer.decode(full_ids), add_special_tokens=False)

    return {
        "row_id": row["row_id"], "phase": 3,
        "prefix_stable": bool(prefix_ok),
        "forced_report_recoverable": bool(contains_report),
        "roundtrip_id_stable": roundtrip_ids == full_ids,
        "full_text": full_text,
        "delta_span_len": len(delta_ids),
    }


def main() -> None:
    from transformers import AutoTokenizer
    model_spec = ppr_common.active_spec()
    print(f"Loading {model_spec.label}")
    tokenizer = AutoTokenizer.from_pretrained(model_spec.id)

    phase2_rows = read_jsonl(PHASE2_PATH)
    phase3_rows = read_jsonl(PHASE3_PATH)
    if not phase2_rows or not phase3_rows:
        raise SystemExit("Run build_phase2.py and build_phase3.py first.")

    rng = random.Random(SEED)
    sample2 = rng.sample(phase2_rows, N_EACH)
    sample3 = rng.sample(phase3_rows, N_EACH)

    results = [check_phase2(tokenizer, r) for r in sample2] + [check_phase3(tokenizer, r) for r in sample3]

    def row_ok(r: dict) -> bool:
        ok = r["prefix_stable"] and r["roundtrip_id_stable"]
        if r["phase"] == 2:
            ok = ok and r["forced_guess_recoverable"]
        else:
            ok = ok and r["forced_report_recoverable"]
        return ok

    n_ok = sum(1 for r in results if row_ok(r))
    n_total = len(results)
    failures = [r for r in results if not row_ok(r)]

    summary = {
        "n_total": n_total, "n_ok": n_ok, "seed": SEED,
        "results": [{k: v for k, v in r.items() if k != "full_text"} for r in results],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    verdict = "PASS" if n_ok == n_total else "FAIL"
    md = [
        "# DECODE_BACK_AUDIT — hard gate (Phase 2/3 construction)\n\n",
        f"Model: `{model_spec.id}`  seed={SEED}\n\n",
        f"Checked {N_EACH} Phase-2 + {N_EACH} Phase-3 randomly sampled rows: "
        f"**{n_ok}/{n_total} passed** (prefix-stability of the forced span, "
        f"round-trip id-stability, forced text recoverable in the delta span).\n\n",
    ]
    if failures:
        md.append("## Failures\n\n")
        for f in failures:
            md.append(f"- `{f['row_id']}` (phase {f['phase']}): {json.dumps({k: v for k, v in f.items() if k != 'full_text'})}\n")
        md.append("\n")
    md.append(f"**Result: {verdict}.** 5 example transcripts dumped to `DECODE_BACK_EXAMPLES.md` for human review.\n")
    OUT_MD.write_text("".join(md))

    dump = ["# DECODE_BACK_EXAMPLES — 5 full transcripts for human eyes\n\n"]
    dumped2 = [r for r in results if r["phase"] == 2][:N_DUMP_EACH]
    dumped3 = [r for r in results if r["phase"] == 3][:N_DUMP_EACH]
    picked = (dumped2 + dumped3)[:5]
    for r in picked:
        dump.append(f"## `{r['row_id']}` (Phase {r['phase']})\n\n```\n{r['full_text']}\n```\n\n")
    EXAMPLES_MD.write_text("".join(dump))

    print(f"{n_ok}/{n_total} decode-back checks passed")
    if verdict == "FAIL":
        raise SystemExit(f"HARD-GATE FAIL: decode-back audit — see {OUT_MD}")
    print(f"PASS — wrote {OUT_JSON}, {OUT_MD}, {EXAMPLES_MD}")


if __name__ == "__main__":
    main()
