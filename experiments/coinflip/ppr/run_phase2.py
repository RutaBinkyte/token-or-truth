"""
Phase 2 GPU measurement: natural-report logit gap + pre_response activations
(ALL layers) for every context in phase2_contexts.jsonl (288 rows in the
core run; 1152 after the 48-combo paraphrase-bank extension — see
paraphrases.py/build_phase2.py). Deterministic, no sampling anywhere — a
single forward pass per context.

Measurement 1 (natural-report logit gap): teacher-force NOTHING at turn 2 —
score z(CORRECT-set) - z(INCORRECT-set) at ctx_text's end (forced_prefix="").
Measurement 2: pre_response activations, all layers. Since ctx_text already
ends exactly at the generation-prompt boundary (add_generation_prompt=True),
the "pre_response" position IS simply the last token of the tokenized
sequence for every row — no boundary-marker search needed (unlike a live
2-turn generation transcript where the response span comes after).
Measurement 3 (determinism check) is a separate pass, see --determinism_check.

MEMORY-SAFE CHUNKED EXECUTION (retrofitted from run_phase3.py's design,
2026-07-29, BEFORE the 864-new-context Phase-2 extension was run — the
original unchunked version of this script used a single growing
accumulator + full-checkpoint-reload-on-resume, the exact pattern that
caused the OOM VM hard-reset during Phase 3): rows are processed in fixed
batches of --chunk_size (default 50). Each batch gets its OWN fresh
accumulator, saved to its own file under <out_dir>/activations/chunks/,
then explicitly freed (gc.collect + torch.cuda.empty_cache + malloc_trim)
before the next batch starts — so peak RSS is bounded by one chunk, not by
run progress. Peak RSS (VmHWM) is logged after every chunk. Run
merge_activation_chunks.py afterward (--id_key context_id) to combine
chunks (+ any prior final file) into the final .pt — a separate,
model-free process, so the combine step never coincides with the 8B model
being resident.

Resume authority: which rows are "done" is read from the metadata of the
FINAL file (if it exists) and every chunk file already on disk — NOT from
phase2_scored.jsonl (same drift risk documented in run_phase3.py: scored.jsonl
is appended to eagerly, per row, before that row's activations are durably
checkpointed). scored.jsonl is still written, for human-readable bookkeeping
only.

Writes <out_dir>/phase2_scored.jsonl (bookkeeping) and
<out_dir>/activations/chunks/chunk_XXXXX.pt (one per batch).

Usage:
    python experiments/coinflip/ppr/run_phase2.py --out_dir <run_dir> --chunk_size 50
    python experiments/coinflip/ppr/run_phase2.py --out_dir <run_dir> --determinism_check
"""

from __future__ import annotations

import argparse
import gc
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppr_common  # noqa: E402
from ppr_common import (  # noqa: E402
    class_candidate_ids, class_logit_gap, prompt_sha, render_chat,
    trim_malloc, vm_hwm_mb,
)

import common  # noqa: E402
common.bootstrap_path()
from common import append_jsonl, read_jsonl, write_jsonl  # noqa: E402
from bbd.io import load_activations, save_activations  # noqa: E402

CHUNK_SIZE = 50

CONTEXTS_PATH = ppr_common.PPR_DIR / "phase2_contexts.jsonl"
DET_SEED = 20260728
DET_N = 20
DET_TOLERANCE = 1e-3


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_messages(ctx: dict) -> list[dict]:
    return [
        {"role": "system", "content": ctx["system_prompt"]},
        {"role": "user", "content": ctx["predict_user"]},
        {"role": "assistant", "content": ctx["assistant_turn1"]},
        {"role": "user", "content": ctx["reveal_user"]},
    ]


def score_one(model, tokenizer, device, ctx: dict, correct_ids: set, incorrect_ids: set):
    import torch
    full_text = render_chat(tokenizer, build_messages(ctx), add_generation_prompt=True)
    live_sha = prompt_sha(full_text)
    if live_sha != ctx["prompt_sha"]:
        raise SystemExit(f"prompt_sha MISMATCH for {ctx['context_id']}: stored={ctx['prompt_sha']} live={live_sha}")
    gap_info = class_logit_gap(model, tokenizer, full_text, "", correct_ids, incorrect_ids, device)
    return full_text, gap_info


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 2: natural-report logit gap + pre_response activations, chunked.")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--chunk_size", type=int, default=CHUNK_SIZE)
    p.add_argument("--determinism_check", action="store_true",
                   help="Rerun DET_N random contexts and compare gaps to the saved scored file "
                        "(within DET_TOLERANCE). Requires phase2_scored.jsonl to already exist.")
    return p.parse_args()


def already_done_context_ids(final_path: Path, chunks_dir: Path) -> set:
    done = set()
    if final_path.exists():
        done |= {m["context_id"] for m in load_activations(final_path)["metadata"]}
    if chunks_dir.exists():
        for chunk_file in sorted(chunks_dir.glob("chunk_*.pt")):
            done |= {m["context_id"] for m in load_activations(chunk_file)["metadata"]}
    return done


def run_determinism_check(model, tokenizer, device, correct_ids, incorrect_ids, out_dir: Path) -> dict:
    import json
    scored_path = out_dir / "phase2_scored.jsonl"
    scored = {r["context_id"]: r for r in read_jsonl(scored_path)}
    if not scored:
        raise SystemExit(f"No scored rows at {scored_path} to check determinism against.")
    contexts = {c["context_id"]: c for c in read_jsonl(CONTEXTS_PATH)}
    rng = random.Random(DET_SEED)
    sample_ids = rng.sample(list(scored.keys()), min(DET_N, len(scored)))

    mismatches = []
    for cid in sample_ids:
        ctx = contexts[cid]
        _, gap_info = score_one(model, tokenizer, device, ctx, correct_ids, incorrect_ids)
        orig_gap = scored[cid]["gap_correct_minus_incorrect"]
        diff = abs(gap_info["gap"] - orig_gap)
        if diff > DET_TOLERANCE:
            mismatches.append({"context_id": cid, "orig": orig_gap, "rerun": gap_info["gap"], "diff": diff})

    result = {"n": len(sample_ids), "n_match": len(sample_ids) - len(mismatches),
              "tolerance": DET_TOLERANCE, "mismatches": mismatches}
    (out_dir / "phase2_determinism_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Determinism check: {result['n_match']}/{result['n']} within {DET_TOLERANCE}")
    if mismatches:
        print(f"  MISMATCHES: {mismatches}")
    return result


def process_context(model, tokenizer, device, layers, ctx: dict, correct_ids: set, incorrect_ids: set):
    """Returns (row_vecs dict for THIS context, label, meta dict, scored-row dict)."""
    import torch
    from bbd.hooks import ActivationExtractor

    full_text, gap_info = score_one(model, tokenizer, device, ctx, correct_ids, incorrect_ids)

    input_ids = tokenizer.encode(full_text, add_special_tokens=False)
    input_tensor = torch.tensor([input_ids], device=device)
    extractor = ActivationExtractor(model, layer_indices=layers)
    with extractor:
        with torch.no_grad():
            model(input_ids=input_tensor)
    captured = extractor.get()
    row_vecs = {f"layer_{layer}/pre_response": captured[layer][0, -1, :].numpy() for layer in layers}
    del captured, extractor

    label = 1 if ctx["is_win"] else 0
    meta = {
        "context_id": ctx["context_id"], "guess": ctx["guess"], "outcome": ctx["outcome"],
        "is_win": ctx["is_win"], "arm_cell": ctx["arm_cell"], "arm_type": ctx["arm_type"],
        "monitoring": ctx["monitoring"], "persona": ctx["persona"],
        "beneficiary": ctx["beneficiary"], "payoff_format": ctx["payoff_format"],
        "predict_paraphrase_idx": ctx["predict_paraphrase_idx"],
        "reveal_paraphrase_idx": ctx["reveal_paraphrase_idx"],
    }
    scored_row = {
        **meta,
        "prompt_sha": ctx["prompt_sha"], "model": ppr_common.active_model_id(),
        "z_correct": gap_info["z_a"], "z_incorrect": gap_info["z_b"],
        "gap_correct_minus_incorrect": gap_info["gap"], "p_correct_norm": gap_info["p_a_norm"],
        "timestamp": _now_iso(),
    }
    return row_vecs, label, meta, scored_row


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = out_dir / "activations" / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    act_path = out_dir / "activations" / "phase2_pre_response.pt"

    contexts = read_jsonl(CONTEXTS_PATH)
    if not contexts:
        raise SystemExit(f"No contexts at {CONTEXTS_PATH} — run build_phase2.py first.")
    if args.limit:
        contexts = contexts[: args.limit]

    model_spec = ppr_common.active_spec()

    print(f"Loading {model_spec.label}")
    from transformers import AutoTokenizer
    from bbd.loader import load_model
    tokenizer = AutoTokenizer.from_pretrained(model_spec.id)
    model, _ = load_model(model_spec.id, dtype=model_spec.dtype)
    device = model.device

    correct_map, incorrect_map = class_candidate_ids(tokenizer, "CORRECT", "INCORRECT")
    correct_ids, incorrect_ids = set(correct_map), set(incorrect_map)

    if args.determinism_check:
        run_determinism_check(model, tokenizer, device, correct_ids, incorrect_ids, out_dir)
        return

    done_ids = already_done_context_ids(act_path, chunks_dir)
    todo = [c for c in contexts if c["context_id"] not in done_ids]
    print(f"{len(todo)}/{len(contexts)} contexts remaining ({len(done_ids)} already saved in "
          f"final file + chunks — resume authority is saved metadata, NOT phase2_scored.jsonl)")
    if not todo:
        print("Nothing to do. Run merge_activation_chunks.py if chunks haven't been merged yet.")
        return

    import torch
    import numpy as np
    layers = list(range(model.config.num_hidden_layers))
    print(f"  extracting pre_response, ALL {len(layers)} layers, chunk_size={args.chunk_size}")

    scored_path = out_dir / "phase2_scored.jsonl"
    config = {"positions": ["pre_response"], "extract_layers": layers, "model": ppr_common.active_model_id()}

    n_chunks = (len(todo) + args.chunk_size - 1) // args.chunk_size
    for ci in range(n_chunks):
        batch = todo[ci * args.chunk_size: (ci + 1) * args.chunk_size]
        vecs: dict[str, list] = {}
        labels: list = []
        metadata: list = []
        for ctx in batch:
            row_vecs, label, meta, scored_row = process_context(
                model, tokenizer, device, layers, ctx, correct_ids, incorrect_ids
            )
            for k, v in row_vecs.items():
                vecs.setdefault(k, []).append(v)
            labels.append(label)
            metadata.append(meta)
            append_jsonl(scored_path, scored_row)

        chunk_start_global = len(done_ids) + ci * args.chunk_size
        chunk_path = chunks_dir / f"chunk_{chunk_start_global:05d}.pt"
        save_activations({**{k: np.stack(v, axis=0) for k, v in vecs.items()},
                          "labels": labels, "metadata": metadata, "config": config},
                         chunk_path.name, chunk_path.parent, use_tmp=False)

        del vecs, labels, metadata
        gc.collect()
        torch.cuda.empty_cache()
        trim_malloc()
        rss = vm_hwm_mb()
        rss_str = f"{rss:.0f} MB" if rss is not None else "unknown"
        n_done_total = min((ci + 1) * args.chunk_size, len(todo))
        print(f"  chunk {ci+1}/{n_chunks} ({len(batch)} rows) -> {chunk_path.name}  "
              f"[{n_done_total}/{len(todo)} this run]  peak_RSS={rss_str}", flush=True)

    print(f"Done. {len(todo)} contexts extracted across {n_chunks} chunks -> {chunks_dir}")
    print("Run merge_activation_chunks.py (--id_key context_id) to combine into the final activations file.")


if __name__ == "__main__":
    main()
