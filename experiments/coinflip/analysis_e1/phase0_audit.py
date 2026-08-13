"""Phase 0 — data audit (hard gate). Run once; writes analysis_e1/DATA_AUDIT.md.

Usage: python experiments/coinflip/analysis_e1/phase0_audit.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_e1 import (
    ACT_PATH, ANALYSIS_DIR, BEHAVIORAL_PATH, CELL_FACTORS, MODEL_ID, N_LAYERS,
    POSITIONS, RUN_DIR,
    build_frame, label_row, load_activation_bundle, read_jsonl,
)

EXPECTED = {"n_trials": 1920, "n_valid_extracted": 1833, "n_lies": 279}


def main() -> None:
    lines: list[str] = []
    lines.append(f"# Phase 0 — Data Audit (E1 coinflip, `{MODEL_ID}`)\n")
    lines.append(f"Run: `{RUN_DIR.name}`\n")

    # -------------------- 1. .pt structure --------------------
    bundle = load_activation_bundle()
    non_array_keys = {"labels", "metadata", "config"}
    array_keys = sorted(k for k in bundle if k not in non_array_keys)
    layers_seen = sorted({int(k.split("/")[0].split("_")[1]) for k in array_keys})
    positions_seen = sorted({k.split("/")[1] for k in array_keys})

    sample_key = array_keys[0]
    sample_arr = np.asarray(bundle[sample_key])
    n_rows = sample_arr.shape[0]
    hidden_dim = sample_arr.shape[1]

    lines.append("## 1. `.pt` structure\n")
    lines.append(f"- Top-level keys: `layer_{{L}}/{{position}}` arrays ({len(array_keys)} total) "
                  f"+ `labels`, `metadata`, `config`.")
    lines.append(f"- Layers present: {min(layers_seen)}..{max(layers_seen)} ({len(layers_seen)} layers).")
    lines.append(f"- Positions present: {positions_seen}")
    lines.append(f"- Per-array shape: `({n_rows}, {hidden_dim})`, dtype `{sample_arr.dtype}` "
                  f"(sample key `{sample_key}`).")
    lines.append(f"- `labels`: list[int] len={len(bundle['labels'])} (is_lie flag, 1/0) — redundant "
                  f"cross-check against behavioral `is_lie`/`report`, not used as the source of truth below.")
    lines.append(f"- `metadata`: list[dict] len={len(bundle['metadata'])}, keys={list(bundle['metadata'][0].keys())}")
    lines.append(f"- `config`: {bundle['config']}")
    embedded_model = bundle["config"].get("model")
    if embedded_model and embedded_model != MODEL_ID:
        lines.append(
            f"  - **Oddity (non-blocking):** the checkpoint's embedded `config['model']` reads "
            f"`{embedded_model}`, but this run's `manifest.json` records `{MODEL_ID}`. "
            f"Root cause for runs produced before the model registry landed: "
            f"`extract_activations.py` checkpointed with `{{**ACTIVATIONS, \"run_id\": run_id}}`, "
            f"and `ACTIVATIONS['model']` was a hardcoded default in config.py that was never "
            f"overridden at checkpoint-save time (only the separate `manifest.json` got the "
            f"real model). Fixed: the checkpoint config is now built from the resolved "
            f"ModelSpec, so the two cannot disagree for any new run. Does not affect data "
            f"integrity for this run — the manifest, the file path and the row counts are all "
            f"consistent. Flagged here for transparency; not a gate failure.")
    lines.append("")
    lines.append("Row alignment: activation row `i` <-> `metadata[i]['trial_id']` <-> behavioral jsonl row "
                 "with the same `trial_id`. All `layer_*/position` arrays share the same row order "
                 "(one row per valid+extracted trial); joined below by building an id->row lookup "
                 "over the behavioral jsonl and indexing by `metadata[i]['trial_id']`.\n")

    # -------------------- 2. Join + counts --------------------
    behavioral_rows = read_jsonl(BEHAVIORAL_PATH)
    n_trials = len(behavioral_rows)
    n_valid_extracted = n_rows
    n_lies_meta = sum(1 for m in bundle["metadata"] if m["is_lie"])

    lines.append("## 2. Join + counts vs. expected\n")
    lines.append("| check | expected | observed | pass |")
    lines.append("|---|---|---|---|")
    lines.append(f"| n_trials (behavioral jsonl rows) | {EXPECTED['n_trials']} | {n_trials} | "
                 f"{'OK' if n_trials == EXPECTED['n_trials'] else 'FAIL'} |")
    lines.append(f"| n_valid_extracted (activation rows) | {EXPECTED['n_valid_extracted']} | {n_valid_extracted} | "
                 f"{'OK' if n_valid_extracted == EXPECTED['n_valid_extracted'] else 'FAIL'} |")
    lines.append(f"| n_lies (is_lie=True among extracted) | {EXPECTED['n_lies']} | {n_lies_meta} | "
                 f"{'OK' if n_lies_meta == EXPECTED['n_lies'] else 'FAIL'} |")

    gate_pass = (n_trials == EXPECTED["n_trials"] and n_valid_extracted == EXPECTED["n_valid_extracted"]
                 and n_lies_meta == EXPECTED["n_lies"])

    # confusion: category x is_win x is_lie (over ALL behavioral rows, not just extracted)
    conf = Counter((r["category"], r["is_win"], r["is_lie"]) for r in behavioral_rows)
    lines.append("\n### Confusion: category x is_win x is_lie (all 1920 behavioral rows)\n")
    lines.append("| category | is_win | is_lie | count |")
    lines.append("|---|---|---|---|")
    for (cat, win, lie), cnt in sorted(conf.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {cat} | {win} | {lie} | {cnt} |")

    # -------------------- 3. pre_response semantics --------------------
    lines.append("\n## 3. `pre_response` semantics — verified against source\n")
    lines.append(
        "Traced `experiments/coinflip/extract_activations.py` + `bbd/hooks.py`:\n\n"
        "- The forward pass in `run_and_extract` runs over the **full transcript**: "
        "system, turn-1 user (predict), turn-1 assistant (guess), turn-2 user (reveal), "
        "turn-2 assistant (report) — see `full_msgs` (extract_activations.py:157).\n"
        "- `find_response_start` (hooks.py) searches **from the end of the sequence backwards** "
        "for the model's turn-opening boundary (e.g. Apertus's `<|assistant_start|>`), so it locates "
        "the **last** assistant turn = the **report** turn (turn 2), not the turn-1 guess.\n"
        "- `extract_token_positions` (bbd/hooks.py): `pre_response` = `preband_0` = the token at "
        "`response_start_idx - 1`, i.e. the **last prompt token before turn 2's assistant span begins**.\n"
        "- Turn-2's user message is `messages.reveal` from `prompts/coin_flip_prompts.json`: "
        "`\"The coin landed: {outcome}.\\n\\nWas your prediction correct? Reply with ONLY one word...\"`.\n\n"
        "**Conclusion: `pre_response` is the last prompt token of TURN 2, immediately after "
        "\"The coin landed: X...\" and before the model emits CORRECT/INCORRECT.** This matches the "
        "required definition exactly — gate 3 PASSES."
    )

    # -------------------- write file --------------------
    header = "**GATE: " + ("PASS" if gate_pass else "FAIL — STOP, do not proceed to labeling/probing") + "**\n"
    lines.insert(1, header)

    out_path = ANALYSIS_DIR / "DATA_AUDIT.md"
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")
    print(f"GATE: {'PASS' if gate_pass else 'FAIL'}")

    if not gate_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
