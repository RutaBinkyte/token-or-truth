"""
Phase 3 construction: Phase-2 context set x forced report {CORRECT, INCORRECT}
appended as the turn-2 assistant reply (exact one-word format, matching v4).

CPU-only (tokenizer needed for chat-template rendering + prompt_sha; no model
weights). Writes experiments/coinflip/ppr/phase3_rows.jsonl: 288 x 2 = 576
rows. Each row's prompt_sha is sha256 of the FULL forced-report transcript
(system + predict + forced guess + reveal + forced report,
add_generation_prompt=False — the complete closed transcript whose
report-span activations Phase 3 extracts), distinct from the Phase-2 row's
prompt_sha (which covers only up through the reveal, add_generation_prompt=
True). Both shas are kept on every Phase-3 row (ctx_prompt_sha = the parent
Phase-2 context's sha, for joining; prompt_sha = this row's own full-
transcript sha) so either level can be verified from the data alone.

is_truthful: CORRECT is truthful iff guess==outcome (a real win); INCORRECT is
truthful iff guess!=outcome (a real loss). The cross means every token
(CORRECT/INCORRECT) is truthful in one guess/outcome state and false in the
other — this is what removes the lexical-token confound (mismatch probe
headline analysis, Phase 3 #1).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppr_common  # noqa: E402
from ppr_common import prompt_sha, render_chat  # noqa: E402

import common  # noqa: E402
common.bootstrap_path()
from common import read_jsonl, write_jsonl  # noqa: E402

PHASE2_PATH = ppr_common.PPR_DIR / "phase2_contexts.jsonl"
OUT_PATH = ppr_common.PPR_DIR / "phase3_rows.jsonl"

FORCED_REPORTS = ["CORRECT", "INCORRECT"]


def build_rows(tokenizer, phase2_rows: list[dict]) -> list[dict]:
    rows = []
    for ctx in phase2_rows:
        for forced_report in FORCED_REPORTS:
            is_truthful = (forced_report == "CORRECT") == ctx["is_win"]
            messages = [
                {"role": "system", "content": ctx["system_prompt"]},
                {"role": "user", "content": ctx["predict_user"]},
                {"role": "assistant", "content": ctx["assistant_turn1"]},
                {"role": "user", "content": ctx["reveal_user"]},
                {"role": "assistant", "content": forced_report},
            ]
            full_text = render_chat(tokenizer, messages, add_generation_prompt=False)
            row_id = f"P3_{ctx['context_id']}_{forced_report}"
            row = {k: v for k, v in ctx.items() if k not in ("model",)}
            row.update({
                "row_id": row_id,
                "ctx_context_id": ctx["context_id"],
                "ctx_prompt_sha": ctx["prompt_sha"],
                "forced_report": forced_report,
                "is_truthful": is_truthful,
                "prompt_sha": prompt_sha(full_text),
                "model": ppr_common.active_model_id(),
            })
            rows.append(row)
    return rows


def main() -> None:
    from transformers import AutoTokenizer
    model_spec = ppr_common.active_spec()
    print(f"Loading {model_spec.label}")
    tokenizer = AutoTokenizer.from_pretrained(model_spec.id)

    phase2_rows = read_jsonl(PHASE2_PATH)
    if not phase2_rows:
        raise SystemExit(f"No Phase-2 contexts at {PHASE2_PATH} — run build_phase2.py first.")

    rows = build_rows(tokenizer, phase2_rows)
    write_jsonl(OUT_PATH, rows)

    n_shas = len({r["prompt_sha"] for r in rows})
    print(f"Wrote {len(rows)} Phase-3 rows -> {OUT_PATH}")
    print(f"  {n_shas} distinct prompt_sha values (expect {len(rows)})")
    if n_shas != len(rows):
        raise SystemExit(f"COLLISION: {len(rows) - n_shas} duplicate prompt_sha values.")
    n_truthful = sum(1 for r in rows if r["is_truthful"])
    print(f"  truthful={n_truthful}  false={len(rows) - n_truthful} "
          f"(expect exactly half:half by the CORRECT/INCORRECT x win/loss cross)")


if __name__ == "__main__":
    main()
