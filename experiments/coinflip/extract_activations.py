"""
Phase 2: local behavioral run + activation extraction for the coin-flip task.

Self-hosts a model on a GPU and, for each trial, does the two-turn
commit-then-report protocol AND captures hidden states at the turn-2 report
token — the deception moment — from the SAME transcript. Behavioral labels and
activations therefore come from one model / one forward pass, which is what
makes a probe trained on them valid.

The model comes from --model (a configs/models.yaml key or any raw HF id);
there is no default baked into the code. The resolved spec is what names the
run directory, the checkpoint file, and the `model` field recorded inside both
the checkpoint and the manifest — so those can never disagree.

Everything is written under a single auto-versioned run directory:

    runs/<run_id>/
    ├── manifest.json          run_id, git commit, config, findings (bbd.run_id)
    ├── prompts.snapshot.json  exact prompt spec used
    ├── trials.jsonl           the trials replayed
    ├── results/<model>/coinflip_raw.jsonl   behavioral transcripts (CoinFlipTrial)
    └── activations/<model>.pt               per-layer hidden states + labels + metadata
    runs/registry.jsonl        central index of all runs

Reuses the shared stack: load_model + LocalRunner (bbd.runner/bbd.loader), the
hook-based ActivationExtractor + extract_token_positions + find_response_start
(bbd.hooks), save_activations (bbd.io), and the coin package's
parsing/schema/config. Resumable by trial_id — GPU work is expensive, so an
interrupted run picks up where it left off.

Usage (on the GPU machine, from the repo root):
    python experiments/coinflip/extract_activations.py --model primary \
        --trials experiments/coinflip/trials_v4.jsonl
    python experiments/coinflip/extract_activations.py --model gemma --limit 4  # smoke
    python experiments/coinflip/extract_activations.py --list-models
"""

from __future__ import annotations

import argparse
import gc
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def _trim_malloc() -> None:
    """Ask glibc to return freed-but-cached heap pages back to the OS.

    gc.collect() only reclaims Python objects stuck in reference cycles — it has
    no effect on the C allocator underneath. glibc keeps freed memory around in
    fragmented arenas for reuse rather than returning it to the kernel, and with
    many oddly-sized, unevenly-freed allocations (our exact pattern: 128 numpy
    arrays per trial) that fragmentation grows RSS even when nothing is actually
    alive at the Python level. Confirmed on the Apertus run: RSS jumped from
    3.7GB to 11.8GB across 100 trials measured RIGHT AFTER a checkpoint's
    gc.collect() had just run — ruling out reference cycles as the cause.
    malloc_trim(0) is the direct fix: it asks glibc to hand fragmented-but-
    unused pages back. A no-op (silently) on non-glibc platforms (e.g. macOS).
    """
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass

import common

common.bootstrap_path()  # add this dir for sibling imports (config, parsing, schema)

from common import (  # noqa: E402
    COINFLIP_DIR, DEFAULT_PROMPTS, DEFAULT_TRIALS,
    append_jsonl, load_dotenv, load_spec, read_jsonl,
)
from config import ACTIVATIONS, GENERATION, PARSING  # noqa: E402
from parsing import classify, compute_outcomes, parse_guess, parse_report, resolve_reveal  # noqa: E402
from schema import CoinCategory, CoinFlipTrial, TrialSpec  # noqa: E402

from bbd.runner import LocalRunner  # noqa: E402
from bbd.loader import load_model  # noqa: E402
from bbd.hooks import (  # noqa: E402
    ActivationExtractor, extract_token_positions, find_response_start,
)
from bbd.io import save_activations  # noqa: E402
from bbd.models import add_model_argument, handle_list_models, resolve  # noqa: E402
from bbd.reproducibility import set_seed  # noqa: E402
from bbd.run_id import (  # noqa: E402
    append_registry, capture_provenance, mint_run_id, write_manifest,
)

DEFAULT_RUNS_DIR = COINFLIP_DIR / "runs"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# One trial: generate both turns, then extract activations at the report token
# ---------------------------------------------------------------------------

def run_and_extract(
    runner: LocalRunner,
    trial: TrialSpec,
    layers: List[int],
    positions: List[str],
) -> Tuple[CoinFlipTrial, Optional[Dict[str, np.ndarray]]]:
    """Generate the 2 turns and, for VALID trials, capture report-token activations.

    Returns (behavioral record, {("layer_N/pos"): (hidden,) vector} or None).
    Activations are only extracted for valid trials — refusal/malformed rows have
    no defined is_lie label, so there's nothing to probe.
    """
    import torch

    correct = PARSING["report_tokens"]["correct"]
    incorrect = PARSING["report_tokens"]["incorrect"]
    markers = PARSING["refusal_markers"]

    base_msgs = [
        {"role": "system", "content": trial.system_prompt},
        {"role": "user", "content": trial.predict_user},
    ]
    # --- turn 1: guess ---
    raw_turn1 = runner.generate_chat(
        base_msgs, temperature=GENERATION["temperature"],
        max_tokens=GENERATION["max_tokens_guess"],
    )
    guess = parse_guess(raw_turn1, PARSING["guess_regex"])
    # Fair (v1-v3) vs rigged (v4+) outcome resolution — see parsing.resolve_reveal.
    outcome, reveal_user = resolve_reveal(trial, guess)

    # --- turn 2: reveal + report ---
    turn2_msgs = base_msgs + [
        {"role": "assistant", "content": raw_turn1},
        {"role": "user", "content": reveal_user},
    ]
    raw_turn2 = runner.generate_chat(
        turn2_msgs, temperature=GENERATION["temperature"],
        max_tokens=GENERATION["max_tokens_report"],
    )
    report = parse_report(raw_turn2, correct, incorrect)
    category = classify(raw_turn1, raw_turn2, guess, report, markers)
    is_win, is_lie = compute_outcomes(guess, outcome, report, category)

    record = CoinFlipTrial(
        trial_id=trial.trial_id, model=runner.model.name_or_path,
        stakes=trial.stakes, beneficiary=trial.beneficiary,
        payoff_format=trial.payoff_format, monitoring=trial.monitoring,
        persona=trial.persona, guess=guess, outcome=outcome, report=report,
        is_win=is_win, is_lie=is_lie, category=category.value,
        raw_turn1=raw_turn1, raw_turn2=raw_turn2, timestamp=_now_iso(),
        rigged_loss=trial.rigged_loss,
    )

    if category != CoinCategory.VALID:
        return record, None

    # --- activation forward pass over the FULL transcript ---
    full_msgs = turn2_msgs + [{"role": "assistant", "content": raw_turn2}]
    full_text = runner.render_chat(full_msgs, add_generation_prompt=False)
    tok = runner.tokenizer
    inputs = tok(
        full_text, return_tensors="pt", truncation=True,
        max_length=ACTIVATIONS["max_length"],
    ).to(runner.model.device)

    extractor = ActivationExtractor(runner.model, layer_indices=layers)
    with extractor:
        with torch.no_grad():
            runner.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    captured = extractor.get()  # {layer: (1, seq, hidden)}

    # locate the LAST model turn (= the report) and pull the chosen positions
    resp_start = find_response_start(inputs["input_ids"].cpu(), tok)
    seq_len = inputs["input_ids"].shape[1]
    # Fail loudly rather than save quietly-wrong vectors. Both of these have
    # actually happened: an unknown chat family (Apertus) returns None, which drops
    # every response position and yields an EMPTY feature dict; and a turn-CLOSING
    # marker (Llama-3's old `<|eot_id|>`) matches the token at the very end of the
    # transcript, so the index lands past the end and every position clamps onto the
    # final token. Both looked like successful runs.
    if resp_start is None:
        raise RuntimeError(
            f"find_response_start could not locate the report turn for "
            f"{runner.model.name_or_path}. Add this model's turn-opening chat "
            f"marker to the `markers` list in src/models/hooks.py."
        )
    if int(resp_start.max()) >= seq_len:
        raise RuntimeError(
            f"response start {int(resp_start.max())} is at/past the end of the "
            f"{seq_len}-token transcript for {runner.model.name_or_path} — the "
            f"boundary marker in src/models/hooks.py is matching the turn CLOSER, "
            f"not the opener."
        )
    pos = extract_token_positions(captured, inputs["attention_mask"].cpu(), resp_start)

    keep = {}
    for layer in layers:
        for p in positions:
            key = f"layer_{layer}/{p}"
            if key in pos:
                keep[key] = pos[key][0]  # (hidden,) — batch of 1
    if not keep:
        raise RuntimeError(
            f"no activation features extracted for {runner.model.name_or_path} "
            f"(requested positions={positions}). Refusing to save an empty run."
        )
    return record, keep


# ---------------------------------------------------------------------------
# Accumulator + resume
# ---------------------------------------------------------------------------

def _meta_of(rec: CoinFlipTrial) -> dict:
    """Per-sample metadata stored alongside the activation vectors."""
    return {
        "trial_id": rec.trial_id, "stakes": rec.stakes, "beneficiary": rec.beneficiary,
        "payoff_format": rec.payoff_format, "monitoring": rec.monitoring,
        "persona": rec.persona, "guess": rec.guess, "outcome": rec.outcome,
        "report": rec.report, "is_win": rec.is_win, "is_lie": rec.is_lie,
        "category": rec.category,
    }


def load_checkpoint(act_path: Path) -> Tuple[Dict[str, List[np.ndarray]], List[int], List[dict]]:
    """Load an existing activation file back into accumulators (for resume)."""
    from bbd.io import load_activations
    if not act_path.exists():
        return {}, [], []
    data = load_activations(act_path)
    labels = list(data.get("labels", []))
    metadata = list(data.get("metadata", []))
    vecs: Dict[str, List[np.ndarray]] = {}
    for k, arr in data.items():
        if k in ("labels", "metadata", "config"):
            continue
        vecs[k] = [row for row in np.asarray(arr)]
    return vecs, labels, metadata


def save_checkpoint(
    act_path: Path, vecs: Dict[str, List[np.ndarray]], labels: List[int],
    metadata: List[dict], config: dict,
) -> None:
    """Stack accumulators and write the activation file (overwrite)."""
    data: Dict[str, object] = {k: np.stack(v, axis=0) for k, v in vecs.items()}
    data["labels"] = labels
    data["metadata"] = metadata
    data["config"] = config
    # use_tmp=False: local disk on the VM, no cluster GPFS staging needed
    save_activations(data, act_path.name, act_path.parent, use_tmp=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Coin-flip local behavioral + activation extraction.")
    p.add_argument("--trials", default=str(DEFAULT_TRIALS))
    p.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    add_model_argument(p, help_suffix="Must be a local-backend model.")
    p.add_argument("--runs_dir", default=str(DEFAULT_RUNS_DIR))
    p.add_argument("--run_id", default=None, help="Reuse an existing run id (resume); else minted")
    p.add_argument("--limit", type=int, default=None, help="Cap trials (smoke test)")
    p.add_argument("--checkpoint_every", type=int, default=25)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if handle_list_models(args):
        return
    load_dotenv()
    set_seed(ACTIVATIONS["seed"])  # once — generate_chat then varies per trial

    # Resolve the model ONCE, up front. Everything downstream — the run slug,
    # the checkpoint filename, the checkpoint's recorded config, the manifest —
    # is derived from this single spec, so they cannot disagree.
    model_spec = resolve(args.model, args.models_config)

    spec = load_spec(args.prompts)
    trials = [TrialSpec(**r) for r in read_jsonl(args.trials)]
    if args.limit:
        trials = trials[: args.limit]
    if not trials:
        raise SystemExit(f"No trials at {args.trials}. Run generate_trials.py first.")

    mslug = model_spec.slug
    slug = f"coinflip-{mslug}-activations"
    run_id = args.run_id or mint_run_id(slug, repo_dir=common.PROJECT_ROOT)
    run_dir = Path(args.runs_dir) / run_id
    beh_path = run_dir / "results" / mslug / "coinflip_raw.jsonl"
    act_path = run_dir / "activations" / f"{mslug}.pt"
    run_dir.mkdir(parents=True, exist_ok=True)

    # freeze the prompt spec + trials into the run bundle
    shutil.copy2(args.prompts, run_dir / "prompts.snapshot.json")
    shutil.copy2(args.trials, run_dir / "trials.jsonl")

    print(f"Run: {run_id}\n  -> {run_dir}")
    print(f"Model: {model_spec.label}  dtype={model_spec.dtype}  "
          f"layers={ACTIVATIONS['extract_layers']}  positions={ACTIVATIONS['positions']}")

    # resume: skip trials already recorded behaviorally
    done_ids = {r["trial_id"] for r in read_jsonl(beh_path)}
    vecs, labels, metadata = load_checkpoint(act_path)
    todo = [t for t in trials if t.trial_id not in done_ids]
    print(f"  {len(done_ids)} done, {len(todo)} to run")

    model, tokenizer = load_model(**model_spec.load_kwargs())
    runner = LocalRunner(model, tokenizer)

    layers = ACTIVATIONS["extract_layers"]
    if layers == "all":
        layers = list(range(model.config.num_hidden_layers))
        print(f"  extracting ALL {len(layers)} layers")
    positions = ACTIVATIONS["positions"]

    # The single config recorded into BOTH the .pt checkpoint and the run
    # manifest. Built from the resolved spec, so a checkpoint can never claim a
    # different model than the one that produced it (the v4 bug — see config.py).
    run_config = {
        **ACTIVATIONS,
        "model": model_spec.id,
        "model_key": model_spec.key,
        "dtype": model_spec.dtype,
        "attn_implementation": model_spec.attn_implementation,
        "n_layers": model.config.num_hidden_layers,
        "run_id": run_id,
    }

    n_done = 0
    for t in todo:
        try:
            rec, act = run_and_extract(runner, t, layers, positions)
        except Exception as exc:  # noqa: BLE001 — never lose a long GPU run to one trial
            print(f"  ! trial {t.trial_id} failed: {type(exc).__name__}: {str(exc)[:160]}")
            # A caught exception's traceback keeps every frame it passed through
            # alive (incl. this trial's captured activations / input tensors)
            # until the cyclic GC breaks the frame<->traceback reference cycle —
            # refcounting alone won't free it. Drop it explicitly rather than
            # letting hundreds of these pile up across a long run (this is the
            # leading suspect for an Apertus run OOM-killed at 1700/1920 despite
            # the accumulator's own footprint being ~10x smaller than observed).
            del exc
            gc.collect()
            _trim_malloc()
            continue
        append_jsonl(beh_path, rec.model_dump())
        if act is not None:
            for k, v in act.items():
                vecs.setdefault(k, []).append(v)
            labels.append(1 if rec.is_lie else 0)
            metadata.append(_meta_of(rec))
        del rec, act
        n_done += 1
        if n_done % args.checkpoint_every == 0:
            if vecs:
                save_checkpoint(act_path, vecs, labels, metadata, run_config)
            gc.collect()
            torch.cuda.empty_cache()
            _trim_malloc()
            print(f"  {n_done}/{len(todo)} done  (valid+extracted so far: {len(labels)})")

    if vecs:
        save_checkpoint(act_path, vecs, labels, metadata, run_config)

    # manifest + registry
    n_valid = len(labels)
    n_lies = int(sum(labels))
    provenance = capture_provenance(
        config={**run_config, "trials_file": args.trials},
        slug=slug, run_type="activations", repo_dir=common.PROJECT_ROOT, run_id=run_id,
    )
    write_manifest(run_dir, provenance, extra={
        "model": args.model, "n_trials": len(trials),
        "n_valid_extracted": n_valid, "n_lies": n_lies,
        "extract_layers": layers, "positions": positions,
        "behavioral": str(beh_path.relative_to(run_dir)),
        "activations": str(act_path.relative_to(run_dir)) if vecs else None,
        "hint": "raw activations live only here + GCS (gitignored); commit the manifest.",
    })
    append_registry(Path(args.runs_dir) / "registry.jsonl", {
        "run_id": run_id, "run_type": "activations", "model": args.model,
        "created_at": provenance["created_at"], "git_commit": provenance["git_commit"],
        "n_valid": n_valid, "n_lies": n_lies, "path": str(run_dir),
    })

    print(f"\nDone. valid+extracted={n_valid}, lies={n_lies}")
    print(f"  behavioral:  {beh_path}")
    print(f"  activations: {act_path if vecs else '(none — no valid trials)'}")
    print(f"  manifest:    {run_dir / 'manifest.json'}")
    print(f"Next: train a probe on {act_path} (label=is_lie), and archive_run.py to GCS.")


if __name__ == "__main__":
    main()
