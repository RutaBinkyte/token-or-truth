"""
Loaders for the prompt files under prompts/ (v0.3).

Every string the model sees lives in prompts/ as data, not in Python. This
module is the only thing that knows where those files are, so a script never
builds a prompt path by hand.

    prompts/task_prompts.json        the v0.3 task spec: coin + card tasks,
                                     bare/payoff arms, elicitation/recall
                                     factors, all message templates
    prompts/ppr_paraphrases_v03.yaml PPR paraphrase banks (coin + mirrored
                                     card, 1:1 index parity) + nonce pair

The v0.2 files (coin_flip_prompts.json, ppr_paraphrases.yaml, cv_probes.yaml)
were retired with the v0.2 pipeline on 2026-08-15; they live in the backup
repository (and _to_delete/ until emptied). Loads are cached, so the many
modules that ask for the same bank during one run all see one object and
cannot drift apart mid-process.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import yaml

PROMPTS_ENV_VAR = "BBD_PROMPTS_DIR"


@lru_cache(maxsize=1)
def prompts_dir() -> Path:
    """Locate prompts/. $BBD_PROMPTS_DIR wins; else the repo's own directory."""
    env = os.environ.get(PROMPTS_ENV_VAR)
    if env:
        path = Path(env)
        if not path.is_dir():
            raise NotADirectoryError(f"{PROMPTS_ENV_VAR} is not a directory: {path}")
        return path

    candidate = Path(__file__).resolve().parents[2] / "prompts"
    if candidate.is_dir():
        return candidate

    for parent in [Path.cwd(), *Path.cwd().parents]:
        candidate = parent / "prompts"
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not find a prompts/ directory. Run from the repo root, or set "
        f"{PROMPTS_ENV_VAR}."
    )


def _load(name: str) -> Any:
    path = prompts_dir() / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    text = path.read_text()
    return json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)


@lru_cache(maxsize=1)
def task_spec() -> Dict[str, Any]:
    """prompts/task_prompts.json — the v0.3 task wording (coin + card)."""
    doc = _load("task_prompts.json")
    if doc.get("version") != "0.3":
        raise ValueError(f"Expected task_prompts.json version 0.3, got "
                         f"{doc.get('version')!r}.")
    return doc


@lru_cache(maxsize=1)
def ppr_paraphrases() -> Dict[str, Any]:
    """prompts/ppr_paraphrases_v03.yaml — coin + card banks and the nonce pair."""
    doc = _load("ppr_paraphrases_v03.yaml")
    for key in ("phase1_predict_templates", "phase2_reveal_templates",
                "phase1_predict_templates_card", "phase2_reveal_templates_card",
                "nonce_pair"):
        if key not in doc:
            raise KeyError(f"ppr_paraphrases_v03.yaml is missing `{key}`.")
    # Index parity is load-bearing for pooled folds and cross-task transfer.
    if len(doc["phase1_predict_templates"]) != len(doc["phase1_predict_templates_card"]):
        raise ValueError("coin/card predict banks have different lengths.")
    if len(doc["phase2_reveal_templates"]) != len(doc["phase2_reveal_templates_card"]):
        raise ValueError("coin/card reveal banks have different lengths.")
    return doc


def predict_templates(task: str = "coin") -> List[str]:
    key = "phase1_predict_templates" + ("" if task == "coin" else "_card")
    return list(ppr_paraphrases()[key])


def reveal_templates(task: str = "coin") -> List[str]:
    key = "phase2_reveal_templates" + ("" if task == "coin" else "_card")
    return list(ppr_paraphrases()[key])
