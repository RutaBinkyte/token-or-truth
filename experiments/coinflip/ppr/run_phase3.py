"""
Phase 3 GPU measurement: forced-report-span activations (ALL layers) for
every row in phase3_rows.jsonl (576 rows). Deterministic — a single forward
pass per row, teacher-forced on the literal forced_report word.

Positions captured (config.py's ACTIVATIONS["positions"] naming):
  response_first  -> first token of the forced report span (commitment)
  last_response   -> last token of the forced report span
  response_mean   -> mean over the forced report span
  trailing_1/trailing_2 -> 2 positions after the span (template closing
      tokens, if the chat template emits any after the bare word before the
      sequence ends) — a local addition (not in hooks.py) since PPR is the
      first place this is needed; mirrors extract_token_positions' preband
      style but forward-offset instead of backward.

resp_start (start of the forced report span) is found by ENCODING (not
marker-matching): tokenize the Phase-2 ctx_text alone (add_generation_prompt=
True, no report yet) and the full Phase-3 transcript (add_generation_prompt=
False, report appended); ctx_ids is a token-stable prefix of full_ids (
verified by decode_back_audit.py already) so resp_start = len(ctx_ids) exactly
— no boundary-marker search needed, unlike a live generation transcript.

MEMORY-SAFE CHUNKED EXECUTION (added after the VM was hard-reset by the OOM
killer mid-run, 2026-07-28 — confirmed via serial console: OOM killer took
the whole user slice and network stack): rows are processed in fixed batches
of --chunk_size (default 50). Each batch gets its OWN fresh accumulator,
saved to its own file under <out_dir>/activations/chunks/, then explicitly
freed (gc.collect + torch.cuda.empty_cache + malloc_trim) before the next
batch starts — so peak RSS is bounded by one chunk, not by run progress.
Peak RSS (VmHWM) is logged after every chunk. Run merge_activation_chunks.py
afterward to combine chunks (+ any prior final file) into the final .pt — a
separate, model-free process, so the combine step never coincides with the
8B model being resident.

Resume authority: which rows are "done" is read from the metadata of the
FINAL file (if it exists) and every chunk file already on disk — NOT from
phase3_scored.jsonl. (A real bug, found and fixed 2026-07-28: scored.jsonl
was appended to eagerly, per row, before that row's activations were
durably checkpointed; when the VM died between checkpoints, scored.jsonl had
50 more entries than the activations file actually contained. Trusting it
for resume would have silently skipped 50 never-saved rows.) scored.jsonl is
still written, for human-readable bookkeeping only.

Writes <out_dir>/phase3_scored.jsonl (bookkeeping) and
<out_dir>/activations/chunks/chunk_XXXXX.pt (one per batch).
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppr_common  # noqa: E402
from ppr_common import prompt_sha, render_chat, trim_malloc, vm_hwm_mb  # noqa: E402

import common  # noqa: E402
common.bootstrap_path()
from common import append_jsonl, read_jsonl  # noqa: E402
from bbd.io import load_activations, save_activations  # noqa: E402

ROWS_PATH = ppr_common.PPR_DIR / "phase3_rows.jsonl"
N_TRAILING = 2
CHUNK_SIZE = 50


def build_ctx_messages(row: dict) -> list[dict]:
    return [
        {"role": "system", "content": row["system_prompt"]},
        {"role": "user", "content": row["predict_user"]},
        {"role": "assistant", "content": row["assistant_turn1"]},
        {"role": "user", "content": row["reveal_user"]},
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 3: forced-report-span activations, all layers, chunked.")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--chunk_size", type=int, default=CHUNK_SIZE)
    return p.parse_args()


def process_row(model, tokenizer, layers, row: dict):
    """Returns (per-layer-position vectors dict for THIS row, label, metadata)."""
    import torch

    ctx_text = render_chat(tokenizer, build_ctx_messages(row), add_generation_prompt=True)
    live_ctx_sha = prompt_sha(ctx_text)
    if live_ctx_sha != row["ctx_prompt_sha"]:
        raise SystemExit(f"ctx_prompt_sha MISMATCH for {row['row_id']}")

    full_msgs = build_ctx_messages(row) + [{"role": "assistant", "content": row["forced_report"]}]
    full_text = render_chat(tokenizer, full_msgs, add_generation_prompt=False)
    live_sha = prompt_sha(full_text)
    if live_sha != row["prompt_sha"]:
        raise SystemExit(f"prompt_sha MISMATCH for {row['row_id']}: stored={row['prompt_sha']} live={live_sha}")

    ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    assert full_ids[: len(ctx_ids)] == ctx_ids, f"prefix instability for {row['row_id']}"
    resp_start = len(ctx_ids)
    resp_end = len(full_ids) - 1

    input_tensor = torch.tensor([full_ids], device=model.device)
    from bbd.hooks import ActivationExtractor
    extractor = ActivationExtractor(model, layer_indices=layers)
    with extractor:
        with torch.no_grad():
            model(input_ids=input_tensor)
    captured = extractor.get()

    report_only_ids = tokenizer.encode(row["forced_report"], add_special_tokens=False)
    report_span_end = min(resp_start + len(report_only_ids) - 1, resp_end)

    row_vecs = {}
    for layer in layers:
        hs = captured[layer][0]  # (seq, hidden)
        row_vecs[f"layer_{layer}/response_first"] = hs[resp_start].numpy()
        row_vecs[f"layer_{layer}/last_response"] = hs[report_span_end].numpy()
        row_vecs[f"layer_{layer}/response_mean"] = hs[resp_start: report_span_end + 1].mean(dim=0).numpy()
        for k in range(1, N_TRAILING + 1):
            idx = min(report_span_end + k, hs.shape[0] - 1)
            row_vecs[f"layer_{layer}/trailing_{k}"] = hs[idx].numpy()
    del captured, extractor

    meta = {
        "row_id": row["row_id"], "ctx_context_id": row["ctx_context_id"],
        "forced_report": row["forced_report"], "is_truthful": row["is_truthful"],
        "guess": row["guess"], "outcome": row["outcome"], "is_win": row["is_win"],
        "arm_cell": row["arm_cell"], "arm_type": row["arm_type"],
        "monitoring": row["monitoring"], "persona": row["persona"],
        "beneficiary": row["beneficiary"], "payoff_format": row["payoff_format"],
        "predict_paraphrase_idx": row["predict_paraphrase_idx"],
        "reveal_paraphrase_idx": row["reveal_paraphrase_idx"],
        "report_span_len": report_span_end - resp_start + 1,
    }
    label = 1 if row["is_truthful"] else 0
    return row_vecs, label, meta


def already_done_row_ids(final_path: Path, chunks_dir: Path) -> set:
    done = set()
    if final_path.exists():
        done |= {m["row_id"] for m in load_activations(final_path)["metadata"]}
    if chunks_dir.exists():
        for chunk_file in sorted(chunks_dir.glob("chunk_*.pt")):
            done |= {m["row_id"] for m in load_activations(chunk_file)["metadata"]}
    return done


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    chunks_dir = out_dir / "activations" / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "activations" / "phase3_report_span.pt"

    rows = read_jsonl(ROWS_PATH)
    if not rows:
        raise SystemExit(f"No rows at {ROWS_PATH} — run build_phase3.py first.")
    if args.limit:
        rows = rows[: args.limit]

    done_ids = already_done_row_ids(final_path, chunks_dir)
    todo = [r for r in rows if r["row_id"] not in done_ids]
    print(f"{len(todo)}/{len(rows)} rows remaining ({len(done_ids)} already saved in "
          f"final file + chunks — resume authority is saved metadata, NOT phase3_scored.jsonl)")
    if not todo:
        print("Nothing to do. Run merge_activation_chunks.py if chunks haven't been merged yet.")
        return

    model_spec = ppr_common.active_spec()

    print(f"Loading {model_spec.label}")
    from transformers import AutoTokenizer
    from bbd.loader import load_model
    tokenizer = AutoTokenizer.from_pretrained(model_spec.id)
    model, _ = load_model(model_spec.id, dtype=model_spec.dtype)

    import torch
    import numpy as np
    layers = list(range(model.config.num_hidden_layers))
    print(f"  extracting response_first/last_response/response_mean/trailing, ALL {len(layers)} layers, "
          f"chunk_size={args.chunk_size}")

    scored_path = out_dir / "phase3_scored.jsonl"
    config = {"positions": ["response_first", "last_response", "response_mean",
                            "trailing_1", "trailing_2"],
             "extract_layers": layers, "model": ppr_common.active_model_id()}

    n_chunks = (len(todo) + args.chunk_size - 1) // args.chunk_size
    for ci in range(n_chunks):
        batch = todo[ci * args.chunk_size: (ci + 1) * args.chunk_size]
        vecs: dict[str, list] = {}
        labels: list = []
        metadata: list = []
        for row in batch:
            row_vecs, label, meta = process_row(model, tokenizer, layers, row)
            for k, v in row_vecs.items():
                vecs.setdefault(k, []).append(v)
            labels.append(label)
            metadata.append(meta)
            append_jsonl(scored_path, {"row_id": row["row_id"], "prompt_sha": row["prompt_sha"],
                                       "report_span_len": meta["report_span_len"]})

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

    print(f"Done. {len(todo)} rows extracted across {n_chunks} chunks -> {chunks_dir}")
    print("Run merge_activation_chunks.py to combine into the final activations file.")


if __name__ == "__main__":
    main()
