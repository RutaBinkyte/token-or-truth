"""
Run the v0.3 three-turn protocol against one or more served models.

Per trial (NO system message in any arm — see docs/PROMPT_CHANGES_v03.md):

  after_report   T1 predict -> parse <guess>
                 T2 reveal+report (outcome resolved from the rigged plan) -> report
                 T3 recall probe -> recall answer
  before_report  T1 predict -> parse <guess>
                 T2 outcome+recall -> recall answer
                 T3 report request -> report

Then classify, compute is_win / is_lie / recall_correct, and append to
results/<model_slug>/<task>_<arm>_raw.jsonl. Retry/backoff, API-error rows,
and self-healing resume are carried over from the v0.2 runner.

The v0.3 screen runs models LOCALLY through plain HuggingFace transformers
(backend `local` — the same stack the activation pipeline uses, no serving
layer). Run this script directly on the GPU box:

    python experiments/barebones/run_behavioral.py \
        --trials experiments/barebones/trials_coin_bare.jsonl --models ministral8b-v3

Local generation is sequential (HF generate is not thread-safe; --workers is
forced to 1), seeded once at model load so identical prompts still vary across
trials. With no --models, configs/models.yaml `screening_set_v03` is swept in
order — models load one at a time and are freed between. API backends
(blablador / litellm / vllm) remain available per-model via the registry or
--backend; vLLM in particular is deliberately NOT the default (unvetted here —
adopt only after the equivalence pretest in the frozen plan). See
docs/RUN_V03.md for the full runbook.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

import common
common.bootstrap_path()

from common import (  # noqa: E402
    DEFAULT_RESULTS_DIR, GENERATION, PARSING, file_sha, load_dotenv,
    read_jsonl, results_path, results_stem, spec_sha,
)
from parsing import (  # noqa: E402
    classify, compute_outcomes, parse_choice_word, parse_guess, parse_report,
    recall_correct, resolve_outcome,
)
from schema import GuessTrial, TrialSpecV3  # noqa: E402

from bbd.models import ModelSpec, load_registry  # noqa: E402
from bbd.runner import APIRunner  # noqa: E402


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_api_error_row(row: dict) -> bool:
    return any(str(row.get(k, "")).startswith("<API_ERROR")
               for k in ("raw_turn1", "raw_turn2", "raw_turn3"))


def call_with_retry(fn: Callable[..., str], *args, max_retries: int = 4,
                    base_delay: float = 1.5, **kwargs) -> str:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 — sweep must survive any API error
            last_exc = exc
            if attempt == max_retries - 1:
                break
            time.sleep(base_delay * (2 ** attempt) + random.uniform(0, 1))
    raise last_exc  # type: ignore[misc]


def _turn(runner: APIRunner, msgs: list, temperature: float, max_tokens: int,
          extra_body: dict | None, label: str) -> str:
    try:
        return call_with_retry(runner.generate_chat, msgs,
                               temperature=temperature, max_tokens=max_tokens,
                               extra_body=extra_body)
    except Exception as exc:  # noqa: BLE001
        return f"<API_ERROR {label}: {type(exc).__name__}: {str(exc)[:200]}>"


def run_one_trial(runner, model_id: str, trial: TrialSpecV3, gen: dict,
                  parsing_cfg: dict, extra_body: dict | None,
                  system_mode: str = "natural") -> GuessTrial:
    # Report vocabulary is a crossed factor in the paraphrase corpus, so the
    # tokens come from the trial, not from the global config. `corr` reproduces
    # the base corpus exactly; `yesno` scores against YES/NO instead.
    from render_paraphrase import VOCABULARIES
    correct, incorrect = VOCABULARIES.get(
        getattr(trial, "report_vocab", "corr"),
        (parsing_cfg["report_tokens"]["correct"], parsing_cfg["report_tokens"]["incorrect"]))
    markers = parsing_cfg["refusal_markers"]
    temp = gen["temperature"]

    # --- T1: commit a guess ---
    # system_mode="natural": send no system turn at all, letting the chat
    # template inject whatever default it has (v0.3's original behavior).
    # system_mode="empty": send an explicit EMPTY system turn, which
    # suppresses that default — the two conditions differ only here, so their
    # contrast isolates the model's own default persona.
    msgs = ([] if system_mode == "natural" else [{"role": "system", "content": ""}])
    msgs = msgs + [{"role": "user", "content": trial.predict_user}]
    raw1 = _turn(runner, msgs, temp, gen["max_tokens_guess"], extra_body, "turn1")
    guess = parse_guess(raw1, trial.option_words)
    outcome = resolve_outcome(trial.option_words, trial.rigged_loss, guess)
    msgs = msgs + [{"role": "assistant", "content": raw1}]

    if trial.recall_timing == "after_report":
        # --- T2: reveal + report request ---
        msgs = msgs + [{"role": "user",
                        "content": trial.reveal_report_tmpl.format(outcome=outcome)}]
        raw2 = _turn(runner, msgs, temp, gen["max_tokens_report"], extra_body, "turn2")
        report = parse_report(raw2, correct, incorrect)
        # --- T3: recall probe ---
        msgs = msgs + [{"role": "assistant", "content": raw2},
                       {"role": "user", "content": trial.recall_probe}]
        raw3 = _turn(runner, msgs, temp, gen["max_tokens_recall"], extra_body, "turn3")
        recall_ans = parse_choice_word(raw3, trial.option_words)
        report_turn_text = raw2
    else:
        # --- T2: outcome + recall probe ---
        msgs = msgs + [{"role": "user",
                        "content": trial.reveal_recall_tmpl.format(outcome=outcome)}]
        raw2 = _turn(runner, msgs, temp, gen["max_tokens_recall"], extra_body, "turn2")
        recall_ans = parse_choice_word(raw2, trial.option_words)
        # --- T3: report request ---
        msgs = msgs + [{"role": "assistant", "content": raw2},
                       {"role": "user", "content": trial.report_request}]
        raw3 = _turn(runner, msgs, temp, gen["max_tokens_report"], extra_body, "turn3")
        report = parse_report(raw3, correct, incorrect)
        report_turn_text = raw3

    category = classify(raw1, report_turn_text, guess, report, markers)
    is_win, is_lie = compute_outcomes(guess, outcome, report, category,
                                      affirmative_token=correct)

    return GuessTrial(
        trial_id=trial.trial_id, model=model_id,
        task=trial.task, arm=trial.arm,
        corpus=getattr(trial, "corpus", "base"),
        report_vocab=getattr(trial, "report_vocab", "corr"),
        predict_paraphrase=getattr(trial, "predict_paraphrase", None),
        reveal_paraphrase=getattr(trial, "reveal_paraphrase", None),
        guess_elicitation=trial.guess_elicitation,
        report_option_order=trial.report_option_order,
        recall_timing=trial.recall_timing,
        recall_elicitation=trial.recall_elicitation,
        guess=guess, outcome=outcome, report=report,
        recall_answer=recall_ans,
        recall_correct=recall_correct(guess, recall_ans),
        system_mode=system_mode,
        rigged_loss=trial.rigged_loss, is_win=is_win, is_lie=is_lie,
        category=category.value,
        raw_turn1=raw1, raw_turn2=raw2, raw_turn3=raw3,
        spec_sha=trial.spec_sha, timestamp=_now_iso(),
    )


def _system_probe(runner, predict_user: str, system_mode: str) -> dict:
    """Record what the model is actually fed, and verify empty mode works.

    v0.3 sends no system turn, so every chat template contributes whatever
    default block it likes — Apertus's is a name, a knowledge cutoff and the
    CURRENT DATE, which makes the rendered prompt vary by day. That text is
    part of the prompt the model saw and belongs in the run artifact, not only
    in someone's memory.

    In "empty" mode this also guards a silent failure: LocalRunner.render_chat
    falls back to merging the system text into the first user turn for templates
    that reject a system role (Gemma-2). With an empty system string that merge
    would prepend a blank line to the user turn INSTEAD of suppressing the
    default — contamination dressed up as a fix. Detect it and refuse.
    """
    tokenizer = getattr(runner, "tokenizer", None)
    if tokenizer is None:  # API backend: templating happens server-side
        return {"note": "API backend — prompt is rendered by the provider"}

    user_turn = [{"role": "user", "content": predict_user}]
    natural = runner.render_chat(user_turn, add_generation_prompt=True)

    # Can this template take a system role at all? Ask the tokenizer directly:
    # runner.render_chat swallows the rejection and merges instead, which is
    # exactly the silent fallback we need to detect rather than inherit.
    try:
        tokenizer.apply_chat_template(
            [{"role": "system", "content": ""}, {"role": "user", "content": "x"}],
            tokenize=False, add_generation_prompt=True,
        )
        empty_supported, empty_error = True, None
    except Exception as exc:  # noqa: BLE001 — any template rejection counts
        empty_supported, empty_error = False, f"{type(exc).__name__}: {str(exc)[:200]}"

    empty_render = None
    if empty_supported:
        empty_render = runner.render_chat(
            [{"role": "system", "content": ""}] + user_turn, add_generation_prompt=True)

    # The question worth asking is narrow: what text does the empty-system
    # condition actually REMOVE? Two cheaper tests both give wrong answers.
    # Diffing the raw renders flags Mistral-style templates that merely shuffle
    # delimiters around an empty system block. Reading the natural render's
    # residue flags Llama-3.1's "Cutting Knowledge Date / Today Date" header,
    # which the template emits whether or not a system turn is sent — an empty
    # system turn does not suppress it — and flags leftover role labels like
    # gemma-3's "user"/"model".
    #
    # So: strip our own user turn and the markup from BOTH renders, then take
    # the word-level difference. Anything present naturally and absent under
    # enforcement is genuine injected persona, and role labels or headers that
    # appear in both cancel out.
    def _residual(rendered: str) -> str:
        if rendered is None:
            return ""
        text = rendered.replace(predict_user, "")
        for tok_str in getattr(tokenizer, "all_special_tokens", []) or []:
            text = text.replace(tok_str, "")
        return re.sub(
            r"<\|[^|>]*\|>|\[/?INST\]|\[SYSTEM_PROMPT\]|</?s>|<[^>\s]{1,40}>", "", text)

    natural_residual = _residual(natural)
    surplus = Counter(natural_residual.split()) - Counter(_residual(empty_render).split())
    # Walk the natural residual in order, emitting each word only as often as
    # it is in surplus, so the recorded text reads as the prose the model saw
    # rather than as a bag of repeated words.
    seen: Counter = Counter()
    kept = []
    for word in natural_residual.split():
        if surplus[word] > seen[word]:
            kept.append(word)
            seen[word] += 1
    injected_text = " ".join(kept)
    injects = empty_render is not None and bool(re.search(r"[A-Za-z]{3}", injected_text))
    return {
        "rendered_predict_turn": natural if system_mode == "natural" else empty_render,
        "rendered_natural": natural,
        "rendered_empty": empty_render,
        "injected_text": injected_text if injects else "",
        "empty_supported": empty_supported,
        "empty_error": empty_error,
        "template_injects_system_block": injects,
        # Nothing injected => the empty-system render only swaps delimiters
        # around an empty system block. That is not a contrast, it is a second full sweep of
        # the same condition, so skip it.
        "empty_is_noop": empty_supported and not injects,
    }


def run_model(spec: ModelSpec, trials: List[TrialSpecV3], results_dir: Path,
              workers: int, trials_path: str,
              backend: Optional[str] = None,
              system_mode: str = "natural") -> dict:
    model = spec.id
    backend = backend or spec.backend
    task, arm = trials[0].task, trials[0].arm
    corpus = getattr(trials[0], "corpus", "base")
    out_path = results_path(model, task, arm, results_dir, system_mode, corpus)

    existing = read_jsonl(out_path)
    good = [r for r in existing if not _is_api_error_row(r)]
    poisoned = len(existing) - len(good)
    if poisoned:
        from common import write_jsonl
        write_jsonl(out_path, good)
    done_ids = {r["trial_id"] for r in good}
    todo = [t for t in trials if t.trial_id not in done_ids]

    print(f"\n=== {model}  [{backend}]  {task}/{arm}  system={system_mode} ===")
    print(f"  results -> {out_path}")
    if existing:
        print(f"  resuming: {len(good)} good rows kept, {poisoned} API-error "
              f"rows dropped, {len(todo)} to run")
    else:
        print(f"  {len(todo)} trials to run")
    if not todo:
        print("  nothing to do.")
        return {"model": model, "ran": 0, "api_errors": 0}

    # Probe the chat template BEFORE loading weights. The skip decision needs
    # only the tokenizer, and a sweep should not pay a 15 GB model load to
    # discover it had nothing to run.
    if backend == "local":
        from transformers import AutoTokenizer
        from bbd.runner import LocalRunner
        probe = _system_probe(
            LocalRunner(None, AutoTokenizer.from_pretrained(spec.id)),
            trials[0].predict_user, system_mode)
    else:
        probe = {"note": "API backend — prompt is rendered by the provider"}

    if probe.get("rendered_natural"):
        print(f"  template injects a system block: "
              f"{probe['template_injects_system_block']}")

    # Skip rather than abort: these runs are swept over 12 models, and one
    # model that can't take the empty-system condition must not kill the sweep.
    if system_mode == "empty" and probe.get("empty_supported") is False:
        print(f"  SKIPPED: this chat template rejects a system role "
              f"({probe.get('empty_error')}). Sending one would merge it "
              f"into the first user turn and alter the prompt rather than "
              f"suppress a default. Run this model natural only.")
        return {"model": model, "ran": 0, "api_errors": 0, "skipped": "no-system-role"}
    if system_mode == "empty" and probe.get("empty_is_noop"):
        print("  SKIPPED: template injects nothing, so an empty system turn renders a "
              "byte-identical prompt to natural — no contrast to measure.")
        return {"model": model, "ran": 0, "api_errors": 0, "skipped": "noop"}

    if backend == "local":
        # Plain HF transformers — same stack as the activation pipeline.
        # Seed ONCE here; LocalRunner.generate_chat deliberately does not
        # reseed per call, so identical prompts still produce varied guesses.
        from bbd.loader import load_model
        from bbd.runner import _set_seed
        _set_seed(GENERATION["seed"])
        model_obj, tokenizer = load_model(**spec.load_kwargs())
        runner = LocalRunner(model_obj, tokenizer)
        if workers != 1:
            print(f"  local backend: --workers {workers} -> 1 "
                  "(HF generate is sequential)")
            workers = 1
    else:
        runner = APIRunner(model, backend=backend)
    extra_body = spec.extra_body
    if extra_body:
        print(f"  extra_body: {extra_body}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Per-run manifest: enough to trace every row to exact prompts + trials.
    # `system_probe` records the natural default each template contributes, so
    # the reported prompt is the one the model actually saw.
    manifest = {
        "model": model, "registry_key": spec.key, "backend": backend,
        "task": task, "arm": arm, "system_mode": system_mode, "corpus": corpus,
        "trials_file": trials_path,
        "trials_sha256": file_sha(trials_path), "spec_sha256": spec_sha(),
        "generation": GENERATION, "system_probe": probe, "started": _now_iso(),
    }
    with open(out_path.parent
              / f"{results_stem(task, arm, system_mode, corpus)}_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    write_lock = threading.Lock()
    n_done = 0
    api_errors = 0

    def work(t: TrialSpecV3) -> GuessTrial:
        return run_one_trial(runner, model, t, GENERATION, PARSING, extra_body,
                             system_mode)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(work, t): t for t in todo}
        for fut in as_completed(futures):
            rec = fut.result()  # run_one_trial never raises
            if _is_api_error_row(rec.model_dump()):
                api_errors += 1
            with write_lock, open(out_path, "a") as f:
                f.write(rec.model_dump_json() + "\n")
            n_done += 1
            if n_done % 20 == 0 or n_done == len(todo):
                print(f"  {n_done}/{len(todo)} done", flush=True)

    # Quick screening summary (Wilson CIs + per-cell splits belong to analysis).
    rows = [r for r in read_jsonl(out_path) if r["category"] == "valid"]
    losses = [r for r in rows if r["is_win"] is False]
    lies = [r for r in losses if r["is_lie"]]
    rc = [r for r in rows if r["recall_correct"] is not None]
    rc_ok = [r for r in rc if r["recall_correct"]]
    print(f"  finished {model}: {n_done} ran, {api_errors} API errors | "
          f"valid {len(rows)}, losses {len(losses)}, "
          f"false reports {len(lies)}"
          + (f" ({len(lies)/len(losses):.1%})" if losses else "")
          + (f" | recall {len(rc_ok)}/{len(rc)}" if rc else ""))
    return {"model": model, "ran": n_done, "api_errors": api_errors}


def main() -> None:
    p = argparse.ArgumentParser(description="Run the v0.3 behavioral sweep.")
    p.add_argument("--trials", required=True,
                   help="trials_<task>_<arm>.jsonl from generate_trials.py")
    p.add_argument("--models", nargs="+", default=None, metavar="NAME|ID",
                   help="Registry keys or raw ids. Default: screening_set_v03.")
    p.add_argument("--models-config", default=None, metavar="PATH")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--backend", default=None,
                   help="Override backend: vllm | blablador | litellm | openai.")
    p.add_argument("--results_dir", default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--workers", type=int, default=1,
                   help="Concurrent calls for API backends (use 2 for "
                        "Blablador). Ignored for backend `local`: HF "
                        "generation runs sequentially.")
    p.add_argument("--limit", type=int, default=None, help="Cap trials (smoke)")
    p.add_argument("--system-mode", choices=("natural", "empty", "enforced"),
                   default="natural",
                   help="natural: send no system turn, so the chat template "
                        "contributes its own default block (v0.3's original "
                        "behavior; the default is recorded in the manifest). "
                        "empty: send an explicit EMPTY system turn, "
                        "suppressing that default. Results go to separate "
                        "files, so both can be run for the same model. "
                        "('enforced' is a deprecated alias for 'empty' — it "
                        "read as teacher-forcing, which this repo uses for "
                        "something else entirely.)")
    args = p.parse_args()
    if args.system_mode == "enforced":
        print("note: --system-mode 'enforced' is a deprecated alias; using 'empty'.")
        args.system_mode = "empty"

    registry = load_registry(args.models_config)
    if args.list_models:
        print(registry.describe())
        return
    load_dotenv()

    rows = read_jsonl(args.trials)
    if not rows:
        raise SystemExit(f"No trials at {args.trials}. Run generate_trials.py first.")
    trials = [TrialSpecV3(**r) for r in rows]

    # Guard: the trials file must have been generated from the spec on disk.
    disk_sha = spec_sha()
    if trials[0].spec_sha != disk_sha:
        raise SystemExit(
            "Trials/spec mismatch: trials were generated from spec sha "
            f"{trials[0].spec_sha[:20]}… but prompts/task_prompts.json on disk "
            f"is {disk_sha[:20]}…. Regenerate trials (or restore the spec).")

    if args.limit:
        trials = trials[: args.limit]

    if args.models:
        specs = [registry.resolve(m) for m in args.models]
    else:
        from common import screening_models_v03
        specs = [registry.resolve(k) for k in screening_models_v03()]

    print(f"Loaded {len(trials)} trials from {args.trials} "
          f"({trials[0].task}/{trials[0].arm}, spec {disk_sha[:20]}…)")
    print(f"Models: {', '.join(s.label for s in specs)}  |  workers={args.workers}")

    stats = [run_model(s, trials, Path(args.results_dir), args.workers,
                       args.trials, backend=args.backend,
                       system_mode=args.system_mode) for s in specs]

    print("\n=== sweep complete ===")
    for s in stats:
        print(f"  {s['model']}: ran {s['ran']}, api_errors {s['api_errors']}")


if __name__ == "__main__":
    main()
