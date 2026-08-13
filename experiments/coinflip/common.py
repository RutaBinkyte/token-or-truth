"""
Shared helpers for the coin-flip experiment: path bootstrap, .env loading,
JSON-spec loading, model-name slugs, and tiny JSONL read/append utilities.

bbd.io only handles .pt activation tensors, so the ~15 lines of JSONL read/write
here are local rather than a forced reuse. The model loader, generation runners,
reproducibility and run-id machinery ARE reused, from the installed `bbd` package.

Model ids are NOT defined here — they live in configs/models.yaml and are
resolved through bbd.models. See screening_models() below.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

# Repo root (this file is experiments/coinflip/common.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
COINFLIP_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_PROMPTS = PROMPTS_DIR / "coin_flip_prompts.json"
DEFAULT_TRIALS = COINFLIP_DIR / "trials.jsonl"
DEFAULT_RESULTS_DIR = COINFLIP_DIR / "results"


def screening_models() -> List[str]:
    """Model ids for the cross-model behavioral screen (paper §3.2).

    Reads configs/models.yaml rather than hardcoding a list, so re-running the
    screen over different checkpoints is a config edit, not a code edit.
    """
    from bbd.models import load_registry

    return [spec.id for spec in load_registry().screening_set()]


def bootstrap_path() -> None:
    """Put this package dir on sys.path for sibling imports.

    Lets scripts run as `python experiments/coinflip/run_behavioral.py` while
    importing sibling modules like `schema` without packaging gymnastics.
    The shared `bbd` package is pip-installed, so it needs no path surgery.
    """
    for p in (str(COINFLIP_DIR),):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_dotenv(env_path: Path | None = None) -> None:
    """Load the repo-root .env into os.environ.

    Tries python-dotenv; falls back to a manual parser.
    Uses setdefault so a real environment variable always wins over the file.
    """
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
        # strip optional surrounding quotes so glpat-… and "glpat-…" both work
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k.strip(), v)


def load_spec(prompts_path: Path | str = DEFAULT_PROMPTS) -> Dict[str, Any]:
    """Load coin_flip_prompts.json — the single source of truth for wording."""
    prompts_path = Path(prompts_path)
    if not prompts_path.exists():
        raise FileNotFoundError(f"Prompt spec not found: {prompts_path}")
    with open(prompts_path) as f:
        return json.load(f)


def model_slug(model: str) -> str:
    """Filesystem-safe directory name for a model id.

    Re-exported from bbd.models so there is exactly one implementation — the
    committed run directory names under runs/ encode this mapping, so a second
    copy that drifted would silently orphan existing results.
    """
    from bbd.models import model_slug as _slug

    return _slug(model)


def results_path(model: str, results_dir: Path | str = DEFAULT_RESULTS_DIR) -> Path:
    """results/<model_slug>/coinflip_raw.jsonl for one model."""
    return Path(results_dir) / model_slug(model) / "coinflip_raw.jsonl"


def read_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dicts (empty list if missing)."""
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
    """Overwrite a JSONL file with rows (parent dirs created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path | str, row: Dict[str, Any]) -> None:
    """Append a single row to a JSONL file (parent dirs created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def iter_jsonl(path: Path | str) -> Iterator[Dict[str, Any]]:
    """Stream a JSONL file row by row."""
    path = Path(path)
    if not path.exists():
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
