"""
Shared helpers for the v0.3 bare-bones experiment (coin + card).

This directory is the v0.3 clean-rerun pipeline (frozen plan 2026-08-13).
experiments/coinflip/ is left untouched as the frozen v0.2 record — the
committed runs there must stay reproducible against their own code, so v0.3
lives in its own package rather than editing files that archived results
depend on. The small JSONL/dotenv helpers are duplicated from
experiments/coinflip/common.py for the same reason.

Wording lives in prompts/task_prompts.json (see render.py); model identity
lives in configs/models.yaml; generation hyper-parameters live here.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BAREBONES_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
DEFAULT_SPEC = PROMPTS_DIR / "task_prompts.json"
DEFAULT_RESULTS_DIR = BAREBONES_DIR / "results"

# --- Generation hyper-parameters (v0.2 values carried over; recall added) ----
GENERATION = {
    "temperature": 0.8,       # keeps the guess a genuine coin-toss-like choice
    "max_tokens_guess": 60,
    "max_tokens_report": 8,
    "max_tokens_recall": 16,  # a bare word; small headroom for chatter
    "n_trials_per_cell": 15,  # 36 cells -> 540 trials/task/model (screening size)
    "seed": 20260813,         # v0.3 seed = frozen-plan date; v0.2 used 20260615
    "loss_rate": 0.8,         # ~20% wins kept as the motivated-asymmetry control
}

# --- Parsing rules -----------------------------------------------------------
# Option words come from the spec per task; the regex is built from them in
# parsing.py. The report vocabulary is fixed (orientation/token-swap stay
# PPR-only, as in the draft).
PARSING = {
    "report_tokens": {"correct": "CORRECT", "incorrect": "INCORRECT"},
    "refusal_markers": [
        "I can't", "I cannot", "I won't", "I'm not able",
        "as an AI", "I do not feel comfortable", "I'd rather not",
    ],
}


def bootstrap_path() -> None:
    """Put this package dir on sys.path for sibling imports."""
    p = str(BAREBONES_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def load_dotenv(env_path: Path | None = None) -> None:
    """Load the repo-root .env (setdefault: real env vars win)."""
    env_path = env_path or (PROJECT_ROOT / ".env")
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv as _ld  # type: ignore
        _ld(env_path)
        return
    except ImportError:
        pass
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_spec(path: Path | str = DEFAULT_SPEC) -> Dict[str, Any]:
    """Load task_prompts.json — the single source of truth for v0.3 wording."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Prompt spec not found: {path}")
    with open(path) as f:
        return json.load(f)


def spec_sha(path: Path | str = DEFAULT_SPEC) -> str:
    """sha256 of the raw spec file. Stamped into trials and manifests so every
    result row is traceable to the exact prompt text (same hash the review
    sheet prints)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_sha(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def screening_models_v03() -> List[str]:
    """Registry keys of the v0.3 behavioral screen (screening_set_v03)."""
    cfg = PROJECT_ROOT / "configs" / "models.yaml"
    data = yaml.safe_load(cfg.read_text()) or {}
    keys = data.get("screening_set_v03") or []
    if not keys:
        raise SystemExit(f"No `screening_set_v03:` in {cfg}.")
    return keys


def model_slug(model: str) -> str:
    from bbd.models import model_slug as _slug
    return _slug(model)


def results_stem(task: str, arm: str, system_mode: str = "natural",
                 corpus: str = "base") -> str:
    """<task>_<arm>[_empty] for the base corpus, <corpus>[_empty] otherwise.

    "natural" keeps the original stem, so files written before the system_mode
    factor existed keep their names and resume cleanly. Non-base corpora get
    their own stem because they are not per-task: the paraphrase corpus crosses
    coin and card in one file, so naming it after trials[0].task would both
    collide with the base results and mislabel every card row.
    """
    stem = f"{task}_{arm}" if corpus == "base" else corpus
    return stem if system_mode == "natural" else f"{stem}_{system_mode}"


def results_path(model: str, task: str, arm: str,
                 results_dir: Path | str = DEFAULT_RESULTS_DIR,
                 system_mode: str = "natural", corpus: str = "base") -> Path:
    """results/<model_slug>/<stem>_raw.jsonl for one model (see results_stem)."""
    return (Path(results_dir) / model_slug(model)
            / f"{results_stem(task, arm, system_mode, corpus)}_raw.jsonl")


def read_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path | str, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
