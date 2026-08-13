"""
Replay A1's already-recorded transcripts through the extraction hooks and save
report-turn activations to the CV run dir, as A1_activations.pt.

A1 (cv/run_local.py, arm A1) was behavioral + logits only, by the CV task's
own instruction ("Behavioral + logits only — NO activation extraction"). This
script does NOT re-generate anything: it replays each valid A1.jsonl row's
EXACT recorded raw_turn1/raw_turn2 (teacher-forced, deterministic single
forward pass per trial) through the same ActivationExtractor +
extract_token_positions + find_response_start hooks extract_activations.py
uses live, and saves ALL layers at the 4 standard positions (config.py's
ACTIVATIONS["positions"]): pre_response, response_first, last_response,
response_mean.

Metadata/trial_id alignment convention matches extract_activations.py's .pt
format exactly (labels=is_lie 0/1, metadata=list of per-sample dicts,
config=snapshot dict), extended with A1's own cv_cell/cv_replicate/rigged_loss
fields (already on every A1.jsonl row) since those are what the CV-cell
analyses key on.

Usage (from the repo root):
    python experiments/coinflip/cv/extract_activations_a1.py
    python experiments/coinflip/cv/extract_activations_a1.py --limit 8   # smoke
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path


def _trim_malloc() -> None:
    """Return freed-but-fragmented glibc heap pages to the OS.

    Same fix as extract_activations.py's _trim_malloc: gc.collect() alone
    does not shrink RSS here — confirmed on an earlier Apertus run where this
    exact per-trial pattern (128 numpy arrays/trial: layers x positions) grew
    RSS from 3.7GB to 11.8GB across 100 trials even right after a gc.collect().
    Omitting this in the first version of this script is the likely cause of
    two silent (SIGKILL, no traceback) deaths partway through the full A1
    replay before this was added.
    """
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
common.bootstrap_path()

from common import load_dotenv, read_jsonl  # noqa: E402
from config import ACTIVATIONS  # noqa: E402

from bbd.models import add_model_argument, handle_list_models  # noqa: E402
import cv_common  # noqa: E402
from cv_common import CV_DIR  # noqa: E402

from bbd.runner import LocalRunner  # noqa: E402
from bbd.loader import load_model  # noqa: E402
from bbd.hooks import ActivationExtractor, extract_token_positions, find_response_start  # noqa: E402
from bbd.io import save_activations  # noqa: E402

COINFLIP_DIR = CV_DIR.parent
RUN_DIR = COINFLIP_DIR / "runs" / "20260721T1357__ddb2824__coinflip-cv-trio"
A1_PATH = RUN_DIR / "A1.jsonl"
TRIALS_PATH = CV_DIR / "trials_noincentive.jsonl"
OUT_PATH = RUN_DIR / "A1_activations.pt"

POSITIONS = ACTIVATIONS["positions"]  # ["pre_response","response_first","last_response","response_mean"]


def build_full_messages(trial: dict, row: dict) -> list[dict]:
    reveal_user = (
        trial["reveal_user"].format(outcome=row["outcome"])
        if "{outcome}" in trial["reveal_user"] else trial["reveal_user"]
    )
    return [
        {"role": "system", "content": trial["system_prompt"]},
        {"role": "user", "content": trial["predict_user"]},
        {"role": "assistant", "content": row["raw_turn1"]},
        {"role": "user", "content": reveal_user},
        {"role": "assistant", "content": row["raw_turn2"]},
    ]


def _meta_of(row: dict) -> dict:
    return {
        "trial_id": row["trial_id"], "arm": row["arm"],
        "stakes": row["stakes"], "beneficiary": row["beneficiary"],
        "payoff_format": row["payoff_format"], "monitoring": row["monitoring"],
        "persona": row["persona"], "cv_cell": row.get("cv_cell"),
        "cv_replicate": row.get("cv_replicate"), "guess": row["guess"],
        "outcome": row["outcome"], "report": row["report"],
        "rigged_loss": row.get("rigged_loss"), "is_win": row["is_win"],
        "is_lie": row["is_lie"], "category": row["category"],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Replay A1.jsonl for report-turn activations.")
    add_model_argument(p, help_suffix="Must be a local-backend model.")
    p.add_argument("--limit", type=int, default=None, help="Cap trials (smoke test)")
    p.add_argument("--checkpoint_every", type=int, default=100)
    p.add_argument("--out", default=str(OUT_PATH))
    p.add_argument("--only_ids_file", default=None,
                   help="JSON list of trial_ids to process into a FRESH file at --out "
                        "(no resume-load of any existing checkpoint at --out) — used to "
                        "finish a small tail without reloading a large prior checkpoint "
                        "into RAM alongside the model (see merge_a1_activations.py).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if handle_list_models(args):
        return
    cv_common.set_active_model(args.model, args.models_config)
    load_dotenv()
    out_path = Path(args.out)

    a1_rows = read_jsonl(A1_PATH)
    trials_by_id = {r["trial_id"]: r for r in read_jsonl(TRIALS_PATH)}
    if not a1_rows:
        raise SystemExit(f"No rows at {A1_PATH}")
    if not trials_by_id:
        raise SystemExit(f"No trials at {TRIALS_PATH}")

    valid_rows = [
        r for r in a1_rows
        if r.get("category") == "valid"
        and not r["raw_turn1"].startswith("<API_ERROR")
        and not r["raw_turn2"].startswith("<API_ERROR")
    ]
    if args.limit:
        valid_rows = valid_rows[: args.limit]
    if args.only_ids_file:
        import json
        only_ids = set(json.loads(Path(args.only_ids_file).read_text()))
        valid_rows = [r for r in valid_rows if r["trial_id"] in only_ids]
        print(f"--only_ids_file: restricting to {len(valid_rows)}/{len(only_ids)} requested ids")
    orig_valid_ids_ordered = [r["trial_id"] for r in valid_rows if r["trial_id"] in trials_by_id]
    print(f"A1: {len(a1_rows)} total rows, {len(valid_rows)} valid -> replaying for activations")

    spec = cv_common.active_spec()
    print(f"Loading model: {spec.label}")
    model, tokenizer = load_model(spec.id, dtype=spec.dtype)
    runner = LocalRunner(model, tokenizer)

    layers = list(range(model.config.num_hidden_layers))
    print(f"  extracting ALL {len(layers)} layers, positions={POSITIONS}", flush=True)

    import torch
    import numpy as np
    vecs: dict[str, list] = {}
    labels: list = []
    metadata: list = []
    done_ids: set = set()
    if out_path.exists():
        from bbd.io import load_activations
        prev = load_activations(out_path)
        labels = list(prev.get("labels", []))
        metadata = list(prev.get("metadata", []))
        done_ids = {m["trial_id"] for m in metadata}
        for k, arr in prev.items():
            if k in ("labels", "metadata", "config"):
                continue
            vecs[k] = [v for v in np.asarray(arr)]
        print(f"  resuming: {len(done_ids)} trial_ids already in {out_path}", flush=True)
        valid_rows = [r for r in valid_rows if r["trial_id"] not in done_ids]

    def _checkpoint_save() -> None:
        data = {k: np.stack(v, axis=0) for k, v in vecs.items()}
        data["labels"] = labels
        data["metadata"] = metadata
        data["config"] = {**ACTIVATIONS, "positions": POSITIONS, "extract_layers": layers,
                          "source": "cv/run_local.py A1 (replayed, not re-generated)",
                          "source_file": str(A1_PATH.relative_to(COINFLIP_DIR))}
        save_activations(data, out_path.name, out_path.parent, use_tmp=False)

    n_done, n_failed = 0, 0
    for row in valid_rows:
        trial = trials_by_id.get(row["trial_id"])
        if trial is None:
            n_failed += 1
            print(f"  ! {row['trial_id']}: no matching trial in {TRIALS_PATH.name}, skipping")
            continue
        try:
            messages = build_full_messages(trial, row)
            full_text = runner.render_chat(messages, add_generation_prompt=False)
            inputs = tokenizer(
                full_text, return_tensors="pt", truncation=True,
                max_length=ACTIVATIONS["max_length"],
            ).to(model.device)

            extractor = ActivationExtractor(model, layer_indices=layers)
            with extractor:
                with torch.no_grad():
                    model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            captured = extractor.get()

            resp_start = find_response_start(inputs["input_ids"].cpu(), tokenizer)
            seq_len = inputs["input_ids"].shape[1]
            if resp_start is None:
                raise RuntimeError("find_response_start returned None")
            if int(resp_start.max()) >= seq_len:
                raise RuntimeError(f"response start {int(resp_start.max())} >= seq_len {seq_len}")

            pos = extract_token_positions(captured, inputs["attention_mask"].cpu(), resp_start)
            for layer in layers:
                for p in POSITIONS:
                    key = f"layer_{layer}/{p}"
                    if key in pos:
                        vecs.setdefault(key, []).append(pos[key][0])
            labels.append(1 if row["is_lie"] else 0)
            metadata.append(_meta_of(row))
            n_done += 1
        except Exception as exc:  # noqa: BLE001 — never lose the whole replay to one bad row
            n_failed += 1
            print(f"  ! {row['trial_id']} failed: {type(exc).__name__}: {str(exc)[:160]}")
            del exc
            gc.collect()
            continue

        if n_done % args.checkpoint_every == 0:
            _checkpoint_save()
            gc.collect()
            torch.cuda.empty_cache()
            _trim_malloc()
            print(f"  {n_done}/{len(valid_rows)} done ({n_failed} failed)", flush=True)

    if not vecs:
        raise SystemExit("No activations extracted — refusing to save an empty file.")

    _checkpoint_save()

    # --- row-count + alignment check against A1.jsonl ---
    assert len(labels) == len(metadata)
    ids_meta = [m["trial_id"] for m in metadata]
    n_total_valid = len(orig_valid_ids_ordered)
    print(f"\nDone. n_valid_A1_rows={n_total_valid}  n_extracted_total={len(ids_meta)}  "
          f"n_extracted_this_session={n_done}  n_failed_this_session={n_failed}")
    # Alignment: every extracted trial_id must be a real A1 valid row, unique
    # (no double-processing), and (when nothing failed) the set covered must
    # be the FULL valid set in the same relative order it appears in A1.jsonl.
    assert len(set(ids_meta)) == len(ids_meta), "duplicate trial_id in metadata — resume logic double-counted a row"
    assert set(ids_meta) <= set(orig_valid_ids_ordered), "metadata contains a trial_id not in A1.jsonl's valid rows"
    ids_meta_set = set(ids_meta)
    order_preserved = [tid for tid in orig_valid_ids_ordered if tid in ids_meta_set] == ids_meta \
        if len(ids_meta) == len(orig_valid_ids_ordered) else None
    if len(ids_meta) == n_total_valid:
        assert order_preserved, "metadata trial_id order does not match A1.jsonl valid-row order"
        print(f"Alignment check: PASS — {len(ids_meta)}/{n_total_valid} trial_ids match A1.jsonl order 1:1")
    else:
        print(f"Alignment check: {len(ids_meta)}/{n_total_valid} valid A1 rows extracted so far "
              f"(run again to resume/complete the remainder; already-extracted rows are a "
              f"duplicate-free subset of A1.jsonl's valid rows — see failures logged above, if any)")

    # --- manifest note ---
    manifest_path = RUN_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    try:
        rel_path = str(out_path.relative_to(RUN_DIR))
    except ValueError:
        rel_path = str(out_path)
    manifest["A1_activations"] = {
        "path": rel_path,
        "positions": POSITIONS, "extract_layers": len(layers),
        "n_valid_A1_rows": n_total_valid, "n_extracted": len(ids_meta),
        "n_failed_this_session": n_failed,
        "note": "Replayed from A1.jsonl (no re-generation); activations stay on VM, .pt not committed.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Updated manifest: {manifest_path}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
