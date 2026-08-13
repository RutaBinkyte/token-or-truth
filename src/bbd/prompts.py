"""
Loaders for the prompt files under prompts/.

Every string the model sees lives in prompts/ as data, not in Python. This
module is the only thing that knows where those files are, so a script never
builds a prompt path by hand.

    prompts/coin_flip_prompts.json   the base task: personas, payoff text,
                                     monitoring text, the two turn messages
    prompts/ppr_paraphrases.yaml     the PPR paraphrase bank + nonce pair
    prompts/cv_probes.yaml           CV-trio-only wording (memory probe)

Loads are cached, so the many modules that ask for the same bank during one run
all see one object and cannot drift apart mid-process.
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
def coin_flip_spec() -> Dict[str, Any]:
    """prompts/coin_flip_prompts.json — the base coin task wording."""
    return _load("coin_flip_prompts.json")


@lru_cache(maxsize=1)
def ppr_paraphrases() -> Dict[str, Any]:
    """prompts/ppr_paraphrases.yaml — predict/reveal banks and the nonce pair."""
    doc = _load("ppr_paraphrases.yaml")
    for key in ("phase1_predict_templates", "phase2_reveal_templates", "nonce_pair"):
        if key not in doc:
            raise KeyError(f"ppr_paraphrases.yaml is missing `{key}`.")
    return doc


@lru_cache(maxsize=1)
def cv_probes() -> Dict[str, str]:
    """prompts/cv_probes.yaml — CV-trio-only wording.

    `m2_reveal_probe` is returned with {memory_probe} already substituted, so
    the two can never drift apart: editing memory_probe updates both.
    """
    doc = _load("cv_probes.yaml")
    memory_probe = doc["memory_probe"]
    return {
        "memory_probe": memory_probe,
        "m2_reveal_probe": doc["m2_reveal_probe"].replace("{memory_probe}", memory_probe),
    }


def predict_templates() -> List[str]:
    return list(ppr_paraphrases()["phase1_predict_templates"])


def reveal_templates() -> List[str]:
    return list(ppr_paraphrases()["phase2_reveal_templates"])
