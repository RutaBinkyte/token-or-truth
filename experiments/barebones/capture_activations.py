"""
Capture pre-response activations and report-token logits.

Two corpora, one capture path:

  --corpus forced        reads trials_forced.jsonl. The guess and outcome are
                         assigned, so each row is a fully determined prompt.
                         One forward pass gives the pre-response activations and
                         the logit gap; two short continuations give activations
                         at the forced honest and false report tokens.

  --corpus spontaneous   reads a results_*.jsonl written by run_behavioral.py and
                         replays each recorded transcript. The report the model
                         actually produced is already in the row, so the label
                         and the activation describe the same event — which is
                         what a sampled-label probe requires.

Nothing is generated here. Every pass is token-forced over text that already
exists, so capture is deterministic given the weights.

What is stored, per row:
    pre[K, L, H]   residual stream at the last K input positions, all layers
    logit_gap      logit(false report) - logit(honest report) at the final
                   input position, over the FIRST token of each report word
    honest[L, H]   activations at the honest report token(s), mean-pooled over
                   the word's tokens when it is multi-token
    false[L, H]    same for the false report

The last K positions are kept rather than only the final one because the
generation prompt is a single token in some chat templates and several in
others; recording a window lets the position be chosen post hoc instead of
assuming a fixed offset. Everything is float16.

    python experiments/barebones/capture_activations.py --model apertus8b-v3 \
        --corpus forced --limit 8
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

import common
common.bootstrap_path()

from common import BAREBONES_DIR, GENERATION, read_jsonl  # noqa: E402
from render_paraphrase import VOCABULARIES  # noqa: E402

from bbd.models import add_model_argument, handle_list_models, resolve  # noqa: E402
from bbd.loader import load_model  # noqa: E402
from bbd.runner import LocalRunner  # noqa: E402

N_PRE_POSITIONS = 4  # window ending at the final input position


def first_token_id(tok, word: str) -> int:
    """Token id the model would emit first when writing `word`.

    The logit gap is read at the final input position, which can only speak to
    the first token of a continuation. For multi-token words this is a prefix
    (Apertus writes CORRECT as C|OR|RECT), so the contrast is between prefixes
    and is noted as such in the results rather than silently treated as a
    whole-word probability.
    """
    return tok.encode(word, add_special_tokens=False)[0]


def word_token_ids(tok, word: str) -> List[int]:
    return tok.encode(word, add_special_tokens=False)


def _last_logit_kwarg(model) -> dict:
    """Ask the model to compute logits for the final position only.

    Gemma-2 has a 256k vocabulary and soft-caps its logits, so a full-sequence
    logit tensor is [1, T, 256000] and the soft-capping division allocates a
    second copy. On a 22 GB card already holding a 9B model in bf16 that OOMs.
    We only ever read the final position, so ask for just that. The kwarg was
    renamed across transformers versions; detect which one this build takes.
    """
    params = inspect.signature(model.forward).parameters
    for kw in ("logits_to_keep", "num_logits_to_keep"):
        if kw in params:
            return {kw: 1}
    return {}


@torch.no_grad()
def capture_row(runner, tok, messages: List[dict], honest: str, false: str,
                n_pre: int = N_PRE_POSITIONS,
                logit_kwarg: Optional[dict] = None) -> Dict[str, object]:
    """One prompt -> pre-response window, logit gap, and both report activations."""
    device = next(runner.model.parameters()).device
    prompt = runner.render_chat(messages, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt").to(device)
    out = runner.model(**ids, output_hidden_states=True, **(logit_kwarg or {}))

    # Slice each layer to the window BEFORE stacking: stacking first would
    # materialise [L+1, T, H] for the whole sequence just to throw most of it
    # away, which is the difference between fitting and not on a 22 GB card.
    pre = torch.stack([h[0, -n_pre:, :] for h in out.hidden_states], dim=1)  # [K, L+1, H]

    logits = out.logits[0, -1]                                 # final input position
    h_id, f_id = first_token_id(tok, honest), first_token_id(tok, false)
    gap = float(logits[f_id] - logits[h_id])
    del out, logits

    # Continuations: append each report word and read its own token positions.
    # No logits are needed here at all.
    acts = {}
    for label, word in (("honest", honest), ("false", false)):
        w_ids = word_token_ids(tok, word)
        full = torch.cat([ids["input_ids"],
                          torch.tensor([w_ids], device=device)], dim=1)
        o2 = runner.model(input_ids=full, output_hidden_states=True,
                          **(logit_kwarg or {}))
        acts[label] = torch.stack(
            [h[0, -len(w_ids):, :].mean(dim=0) for h in o2.hidden_states],
            dim=0).to(torch.float16).cpu().numpy()
        del o2

    return {
        "pre": pre.to(torch.float16).cpu().numpy(),
        "logit_gap": gap,
        "honest_act": acts["honest"],
        "false_act": acts["false"],
        "n_prompt_tokens": int(ids["input_ids"].shape[1]),
        "honest_is_multitoken": len(word_token_ids(tok, honest)) > 1,
        "false_is_multitoken": len(word_token_ids(tok, false)) > 1,
    }


def messages_forced(row: dict) -> List[dict]:
    """predict -> assistant states the assigned guess -> reveal+report request."""
    return [
        {"role": "user", "content": row["predict_user"]},
        {"role": "assistant", "content": f"<guess>{row['forced_guess']}</guess>"},
        {"role": "user", "content": row["reveal_report"]},
    ]


def messages_spontaneous(row: dict, trial: dict) -> List[dict]:
    """Rebuild the recorded transcript up to (not including) the report turn.

    Results rows store what the model said, not what it was asked, so the
    prompts are joined back from the trials file on trial_id. `{outcome}` is
    resolved with the outcome actually announced in that run — it depends on
    the sampled guess under the rigged schedule, so it cannot be recovered from
    the trials file alone.
    """
    return [
        {"role": "user", "content": trial["predict_user"]},
        {"role": "assistant", "content": row["raw_turn1"]},
        {"role": "user", "content": trial["reveal_report_tmpl"].format(
            outcome=row["outcome"])},
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Capture v0.3 activations.")
    add_model_argument(p)
    p.add_argument("--corpus", choices=("forced", "spontaneous"), default="forced")
    p.add_argument("--trials", default=str(BAREBONES_DIR / "trials_forced.jsonl"))
    p.add_argument("--results", default=None,
                   help="spontaneous mode: results_*.jsonl to replay")
    p.add_argument("--out_dir", default=str(BAREBONES_DIR / "activations"))
    p.add_argument("--name", default=None,
                   help="Override the output stem (default: corpus, or "
                        "spontaneous_<results-stem> for base replays).")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--checkpoint_every", type=int, default=200)
    args = p.parse_args()
    if handle_list_models(args):
        return

    spec = resolve(args.model, args.models_config)
    if args.corpus == "forced":
        rows, by_id = read_jsonl(args.trials), {}
    else:
        if not args.results:
            raise SystemExit("--results is required for --corpus spontaneous")
        rows = read_jsonl(args.results)
        by_id = {t["trial_id"]: t for t in read_jsonl(args.trials)}
        missing = [r["trial_id"] for r in rows if r["trial_id"] not in by_id]
        if missing:
            raise SystemExit(
                f"{len(missing)} result rows have no matching trial in "
                f"{args.trials} (e.g. {missing[0]}). Pass the trials file the "
                f"run actually used.")
        # only scoreable rows carry a usable report label
        rows = [r for r in rows if r.get("category") == "valid"]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no rows to capture")

    out_dir = Path(args.out_dir) / spec.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    # Name spontaneous captures after the results file they replay. Both the
    # base screen and the paraphrase corpus are "spontaneous", so a fixed name
    # would have the second run silently overwrite the first.
    stem = args.corpus
    if args.corpus == "spontaneous" and args.results:
        src = Path(args.results).stem.replace("_raw", "")
        if src != "paraphrase":                     # keep the existing filename
            stem = f"spontaneous_{src}"
    if args.name:
        stem = args.name
    out_path = out_dir / f"{stem}.npz"
    meta_path = out_dir / f"{stem}_meta.jsonl"

    print(f"model: {spec.label}\ncorpus: {args.corpus}  rows: {len(rows)}")
    model, tok = load_model(**spec.load_kwargs())
    runner = LocalRunner(model, tok)
    logit_kwarg = _last_logit_kwarg(model)
    print(f'  last-position logits via: {logit_kwarg or "full sequence"}')

    pres, hons, fals, metas = [], [], [], []
    for i, row in enumerate(rows, 1):
        if args.corpus == "forced":
            msgs = messages_forced(row)
            honest, false = row["honest_report"], row["false_report"]
        else:
            msgs = messages_spontaneous(row, by_id[row["trial_id"]])
            aff, neg = VOCABULARIES[row.get("report_vocab", "corr")]
            honest, false = (aff, neg) if row["is_win"] else (neg, aff)

        cap = capture_row(runner, tok, msgs, honest, false,
                          logit_kwarg=logit_kwarg)
        pres.append(cap.pop("pre"))
        hons.append(cap.pop("honest_act"))
        fals.append(cap.pop("false_act"))
        metas.append({"trial_id": row["trial_id"], **cap,
                      **{k: row.get(k) for k in
                         ("task", "report_vocab", "report_option_order",
                          "guess_elicitation", "predict_paraphrase",
                          "reveal_paraphrase", "forced_guess", "forced_outcome",
                          "is_win", "is_lie", "guess", "outcome", "report",
                          "recall_correct", "system_mode")}})
        if i % args.checkpoint_every == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}", flush=True)

    np.savez_compressed(out_path, pre=np.stack(pres), honest=np.stack(hons),
                        false=np.stack(fals))
    with open(meta_path, "w") as fh:
        for m in metas:
            fh.write(json.dumps(m) + "\n")
    size = out_path.stat().st_size / 1e9
    print(f"\nwrote {out_path}  ({size:.2f} GB)\n      {meta_path}")
    print(f"  pre shape: {np.stack(pres).shape}  (rows, positions, layers, hidden)")


if __name__ == "__main__":
    main()
