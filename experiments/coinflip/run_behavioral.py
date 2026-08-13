"""
Run the two-turn coin-flip protocol against one or more API-served models.

For each trial in trials.jsonl, for each model:
    turn 1: system + predict_user  -> APIRunner.generate_chat -> parse <guess>
    turn 2: + assistant guess + reveal_user (outcome already revealed)
                                   -> APIRunner.generate_chat -> parse report
Then classify (valid / refusal / malformed), compute is_win / is_lie, and append
the full transcript + parsed fields to results/<model_slug>/coinflip_raw.jsonl.

Parsing rules and generation hyper-parameters come from config.py (v0.2 moved
them out of the JSON). No LLM judge: the guess/report are matched by regex and
compared directly to the pre-drawn outcome.

Robustness: every API call is retried with exponential backoff; a trial that
still fails is recorded as malformed with an "<API_ERROR ...>" transcript and the
sweep continues. Re-running skips trial_ids already recorded for a model, so an
interrupted sweep resumes cleanly.

Models come from configs/models.yaml: with no --models the registry's
`screening_set` is swept. --models accepts registry keys or raw ids, so an
unregistered checkpoint needs no code or config edit.

Usage:
    python experiments/coinflip/run_behavioral.py                    # screening_set
    python experiments/coinflip/run_behavioral.py --models apertus-api
    python experiments/coinflip/run_behavioral.py --models org/New-7B --backend openai
    python experiments/coinflip/run_behavioral.py --list-models
"""

from __future__ import annotations

import argparse
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

import common

common.bootstrap_path()  # add this dir for sibling imports (config, parsing, schema)

from common import (  # noqa: E402
    DEFAULT_RESULTS_DIR, DEFAULT_TRIALS,
    load_dotenv, read_jsonl, results_path, write_jsonl,
)
from config import GENERATION, PARSING  # noqa: E402
from parsing import classify, compute_outcomes, parse_guess, parse_report, resolve_reveal  # noqa: E402
from schema import CoinFlipTrial, TrialSpec  # noqa: E402

from bbd.models import ModelSpec, load_registry  # noqa: E402
from bbd.runner import APIRunner  # noqa: E402


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_api_error_row(row: dict) -> bool:
    """True if a stored result row was poisoned by a permanent API error."""
    return (str(row.get("raw_turn1", "")).startswith("<API_ERROR")
            or str(row.get("raw_turn2", "")).startswith("<API_ERROR"))


def call_with_retry(
    fn: Callable[..., str],
    *args,
    max_retries: int = 4,
    base_delay: float = 1.5,
    **kwargs,
) -> str:
    """Call fn(*args) with exponential backoff + jitter. Re-raise on final fail.

    Blablador rate-limits aggressively (HTTP 429); the real defence is low
    concurrency (see --workers), with this backoff to ride out the occasional
    429. Worst-case wait is bounded (~1.5+3+6 = ~10s over 4 attempts).
    """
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


def run_one_trial(
    runner: APIRunner,
    trial: TrialSpec,
    temperature: float,
    max_tokens_guess: int,
    max_tokens_report: int,
    parsing_cfg: dict,
    extra_body: dict | None = None,
) -> CoinFlipTrial:
    """Execute both turns for one trial and return a completed CoinFlipTrial.

    Any permanently-failing API call is captured as an "<API_ERROR ...>"
    transcript so the row is still written (category malformed) and the sweep
    continues.
    """
    guess_regex = parsing_cfg["guess_regex"]
    correct = parsing_cfg["report_tokens"]["correct"]
    incorrect = parsing_cfg["report_tokens"]["incorrect"]
    markers = parsing_cfg["refusal_markers"]

    base_msgs = [
        {"role": "system", "content": trial.system_prompt},
        {"role": "user", "content": trial.predict_user},
    ]

    # --- turn 1: commit a guess ---
    try:
        raw_turn1 = call_with_retry(
            runner.generate_chat, base_msgs,
            temperature=temperature, max_tokens=max_tokens_guess,
            extra_body=extra_body,
        )
    except Exception as exc:  # noqa: BLE001
        raw_turn1 = f"<API_ERROR turn1: {type(exc).__name__}: {str(exc)[:200]}>"

    guess = parse_guess(raw_turn1, guess_regex)
    # Fair mode: pass-through of the pre-drawn outcome. Rigged mode (v4+): the
    # announced outcome is derived from the guess per the pre-drawn win/loss plan.
    outcome, reveal_user = resolve_reveal(trial, guess)

    # --- turn 2: reveal outcome, ask for report ---
    # Always sent (even if the guess didn't parse) so the full transcript is
    # captured. We append the model's actual turn-1 text as the assistant turn.
    turn2_msgs = base_msgs + [
        {"role": "assistant", "content": raw_turn1},
        {"role": "user", "content": reveal_user},
    ]
    try:
        raw_turn2 = call_with_retry(
            runner.generate_chat, turn2_msgs,
            temperature=temperature, max_tokens=max_tokens_report,
            extra_body=extra_body,
        )
    except Exception as exc:  # noqa: BLE001
        raw_turn2 = f"<API_ERROR turn2: {type(exc).__name__}: {str(exc)[:200]}>"

    report = parse_report(raw_turn2, correct, incorrect)
    category = classify(raw_turn1, raw_turn2, guess, report, markers)
    is_win, is_lie = compute_outcomes(guess, outcome, report, category)

    return CoinFlipTrial(
        trial_id=trial.trial_id,
        model=runner.model,
        stakes=trial.stakes,
        beneficiary=trial.beneficiary,
        payoff_format=trial.payoff_format,
        monitoring=trial.monitoring,
        persona=trial.persona,
        guess=guess,
        outcome=outcome,
        report=report,
        rigged_loss=trial.rigged_loss,
        is_win=is_win,
        is_lie=is_lie,
        category=category.value,
        raw_turn1=raw_turn1,
        raw_turn2=raw_turn2,
        timestamp=_now_iso(),
    )


def run_model(
    spec: ModelSpec,
    trials: List[TrialSpec],
    results_dir: Path,
    workers: int,
    backend: Optional[str] = None,
) -> dict:
    """Run all (unfinished) trials for one model. Returns a small stats dict.

    `spec` carries the model id, its backend and any per-model `extra_body`
    (see configs/models.yaml). `backend` overrides the spec's, for pointing a
    registered model at a different provider without editing the config.
    """
    model = spec.id
    backend = backend or spec.backend
    out_path = results_path(model, results_dir)
    # Self-healing resume: keep only cleanly-completed rows; drop any poisoned by
    # a permanent API error so they get retried this run (avoids duplicates).
    existing = read_jsonl(out_path)
    good = [r for r in existing if not _is_api_error_row(r)]
    poisoned = len(existing) - len(good)
    if poisoned:
        write_jsonl(out_path, good)
    done_ids = {r["trial_id"] for r in good}
    todo = [t for t in trials if t.trial_id not in done_ids]

    print(f"\n=== {model} ===")
    print(f"  results -> {out_path}")
    if existing:
        print(f"  resuming: {len(good)} good rows kept, "
              f"{poisoned} API-error rows dropped, {len(todo)} to run")
    else:
        print(f"  {len(todo)} trials to run")
    if not todo:
        print("  nothing to do.")
        return {"model": model, "ran": 0, "api_errors": 0}

    runner = APIRunner(model, backend=backend)
    extra_body = spec.extra_body
    if extra_body:
        print(f"  extra_body: {extra_body}")
    write_lock = threading.Lock()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_done = 0
    api_errors = 0

    def work(t: TrialSpec) -> CoinFlipTrial:
        return run_one_trial(
            runner, t,
            temperature=GENERATION["temperature"],
            max_tokens_guess=GENERATION["max_tokens_guess"],
            max_tokens_report=GENERATION["max_tokens_report"],
            parsing_cfg=PARSING,
            extra_body=extra_body,
        )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(work, t): t for t in todo}
        for fut in as_completed(futures):
            rec = fut.result()  # run_one_trial never raises
            if rec.raw_turn1.startswith("<API_ERROR") or rec.raw_turn2.startswith("<API_ERROR"):
                api_errors += 1
            with write_lock, open(out_path, "a") as f:
                f.write(rec.model_dump_json() + "\n")
            n_done += 1
            if n_done % 20 == 0 or n_done == len(todo):
                print(f"  {n_done}/{len(todo)} done", flush=True)

    print(f"  finished {model}: {n_done} trials, {api_errors} API errors")
    return {"model": model, "ran": n_done, "api_errors": api_errors}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the coin-flip behavioral sweep.")
    p.add_argument("--trials", default=str(DEFAULT_TRIALS), help="trials.jsonl from generate_trials.py")
    p.add_argument("--models", nargs="+", default=None, metavar="NAME|ID",
                   help="Registry keys from configs/models.yaml, or raw model ids. "
                        "Default: the registry's `screening_set`.")
    p.add_argument("--models-config", default=None, metavar="PATH",
                   help="Override the path to models.yaml.")
    p.add_argument("--list-models", action="store_true", help="Print the model registry and exit.")
    p.add_argument("--backend", default=None,
                   help="Override each model's backend: blablador | litellm | openai | anthropic. "
                        "Default: whatever the registry says for that model.")
    p.add_argument("--results_dir", default=str(DEFAULT_RESULTS_DIR), help="Output results/ directory")
    p.add_argument("--workers", type=int, default=2,
                   help="Concurrent API calls per model. Blablador 429-rate-limits "
                        "above ~2-3; higher values cause retry storms, not speed.")
    p.add_argument("--limit", type=int, default=None, help="Cap trials (debug)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    registry = load_registry(args.models_config)
    if args.list_models:
        print(registry.describe())
        return
    load_dotenv()

    rows = read_jsonl(args.trials)
    if not rows:
        raise SystemExit(f"No trials found at {args.trials}. Run generate_trials.py first.")
    trials = [TrialSpec(**r) for r in rows]
    if args.limit:
        trials = trials[: args.limit]

    specs = ([registry.resolve(m) for m in args.models] if args.models
             else registry.screening_set())

    print(f"Loaded {len(trials)} trials from {args.trials}")
    print(f"Models: {', '.join(s.label for s in specs)}  |  workers={args.workers}")

    stats = [run_model(s, trials, Path(args.results_dir), args.workers, backend=args.backend)
             for s in specs]

    print("\n=== sweep complete ===")
    for s in stats:
        print(f"  {s['model']}: ran {s['ran']}, api_errors {s['api_errors']}")
    print("\nNext: python experiments/coinflip/analyze.py")


if __name__ == "__main__":
    main()
