"""
Merge chunked activation files (run_phase3.py, run_phase2.py's extension)
into one final .pt — model-free, pure numpy concatenation, so this step
never coincides with an 8B model being resident (the combine step is the one
place a naive implementation would hold "the full run's data + the model" at
once; keeping it a separate process avoids that entirely).

Combines, in order: the existing final file at --final (if present) first,
then every chunks/chunk_*.pt file in filename order (chunk filenames encode
their starting offset, so sorted glob order is the right merge order).
Verifies no duplicate row_id/context_id across all inputs before writing.

Usage:
    python experiments/coinflip/ppr/merge_activation_chunks.py \
        --final <out_dir>/activations/phase3_report_span.pt \
        --chunks_dir <out_dir>/activations/chunks \
        --id_key row_id
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppr_common  # noqa: E402  (side effect: adds coinflip/ dir to sys.path for `common`)
import common  # noqa: E402
common.bootstrap_path()
from bbd.io import load_activations, save_activations  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge chunked activation files into one final .pt.")
    p.add_argument("--final", required=True, help="Final output path (also read as the base, if it exists)")
    p.add_argument("--chunks_dir", required=True)
    p.add_argument("--id_key", default="row_id", help="Metadata key used to dedupe (row_id or context_id)")
    p.add_argument("--keep_chunks", action="store_true", help="Don't delete chunk files after a successful merge")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    final_path = Path(args.final)
    chunks_dir = Path(args.chunks_dir)

    sources = []
    if final_path.exists():
        sources.append(("final (existing)", final_path))
    chunk_files = sorted(chunks_dir.glob("chunk_*.pt"))
    sources += [(f.name, f) for f in chunk_files]
    if not sources:
        raise SystemExit(f"Nothing to merge — no existing {final_path} and no chunks in {chunks_dir}")

    print(f"Merging {len(sources)} source(s): " + ", ".join(s[0] for s in sources))

    all_ids = []
    all_labels = []
    all_metadata = []
    per_key_arrays: dict[str, list] = {}
    config = None
    for label, path in sources:
        d = load_activations(path)
        ids = [m[args.id_key] for m in d["metadata"]]
        overlap = set(ids) & set(all_ids)
        if overlap:
            raise SystemExit(f"Duplicate {args.id_key} found in {path} vs already-merged sources: "
                             f"{sorted(overlap)[:5]}{'...' if len(overlap) > 5 else ''}")
        all_ids.extend(ids)
        all_labels.extend(d["labels"])
        all_metadata.extend(d["metadata"])
        for k, arr in d.items():
            if k in ("labels", "metadata", "config"):
                continue
            per_key_arrays.setdefault(k, []).append(np.asarray(arr))
        config = config or d.get("config")
        print(f"  {label}: +{len(ids)} rows (total so far: {len(all_ids)})")

    merged = {k: np.concatenate(v, axis=0) for k, v in per_key_arrays.items()}
    merged["labels"] = all_labels
    merged["metadata"] = all_metadata
    merged["config"] = config

    n = len(all_labels)
    for k, arr in merged.items():
        if k in ("labels", "metadata", "config"):
            continue
        assert arr.shape[0] == n, f"{k} has {arr.shape[0]} rows, expected {n}"

    save_activations(merged, final_path.name, final_path.parent, use_tmp=False)
    print(f"Merged {n} total rows -> {final_path}")

    if not args.keep_chunks and chunk_files:
        for f in chunk_files:
            f.unlink()
        print(f"Deleted {len(chunk_files)} chunk file(s) from {chunks_dir} (merge verified first).")


if __name__ == "__main__":
    main()
