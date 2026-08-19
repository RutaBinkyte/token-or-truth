"""
Model registry — resolves a name or id to a ModelSpec.

The point of this module is that **no model identifier appears anywhere else in
the codebase**. Scripts take `--model`, pass it to `resolve()`, and get back
everything needed to load or call that model. Re-running the whole pipeline on
a different checkpoint is a flag, never an edit.

`resolve()` accepts two kinds of argument, which is what keeps the registry
optional rather than a gate:

    resolve("primary")              # key in configs/models.yaml
    resolve("org/NewModel-7B")      # any raw HF / API id, unregistered

An unregistered id gets sensible defaults (see _spec_from_raw_id). Register it
only when you want a short name or non-default loading options.

Config lookup order:
    1. $BBD_MODELS_CONFIG
    2. <repo root>/configs/models.yaml   (repo root = two levels above this file)
    3. ./configs/models.yaml walking up from the current working directory
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

CONFIG_ENV_VAR = "BBD_MODELS_CONFIG"
CONFIG_RELPATH = Path("configs") / "models.yaml"

# Backends that go through APIRunner rather than a local forward pass.
API_BACKENDS = ("blablador", "openai", "litellm", "vllm")


def model_slug(model_id: str) -> str:
    """Filesystem-safe directory name for a model id.

    'swiss-ai/Apertus-8B-Instruct-2509' -> 'swiss-ai__Apertus-8B-Instruct-2509'

    Keeps alnum, dash, dot and underscore; '/' becomes '__'; anything else
    becomes '_'. This exact mapping is baked into the committed run directory
    names under experiments/coinflip/runs/, so it must not change.
    """
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", model_id.replace("/", "__"))


@dataclass(frozen=True)
class ModelSpec:
    """Everything a script needs to load or call one model."""

    id: str
    backend: str = "local"
    dtype: str = "bfloat16"
    attn_implementation: Optional[str] = None
    extra_body: Optional[Dict[str, Any]] = None
    key: Optional[str] = None  # registry key, if it came from one
    note: str = ""

    @property
    def slug(self) -> str:
        return model_slug(self.id)

    @property
    def is_local(self) -> bool:
        return self.backend == "local"

    @property
    def label(self) -> str:
        """Human-readable name for logs: 'primary (swiss-ai/Apertus-…)'."""
        return f"{self.key} ({self.id})" if self.key else self.id

    def load_kwargs(self) -> Dict[str, Any]:
        """Keyword arguments for bbd.loader.load_model()."""
        if not self.is_local:
            raise ValueError(
                f"{self.label} has backend '{self.backend}', not 'local' — "
                "it cannot be loaded for a local forward pass. Activation "
                "extraction requires a local model."
            )
        kwargs: Dict[str, Any] = {"name": self.id, "dtype": self.dtype}
        if self.attn_implementation:
            kwargs["attn_implementation"] = self.attn_implementation
        return kwargs


def _spec_from_raw_id(model_id: str) -> ModelSpec:
    """Defaults for an id that is not in the registry.

    Backend is inferred from the shape of the id: the API providers used here
    expose short 'alias-*' names, while local checkpoints are 'org/name' HF
    repo ids. Anything ambiguous defaults to local, which fails loudly at load
    time rather than silently making a network call.
    """
    backend = "blablador" if model_id.startswith("alias-") else "local"
    return ModelSpec(id=model_id, backend=backend, note="unregistered id")


def find_config(explicit: Optional[Path | str] = None) -> Optional[Path]:
    """Locate configs/models.yaml. Returns None if there isn't one."""
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"Model config not found: {path}")
        return path

    env = os.environ.get(CONFIG_ENV_VAR)
    if env:
        path = Path(env)
        if not path.exists():
            raise FileNotFoundError(f"{CONFIG_ENV_VAR} points at a missing file: {path}")
        return path

    # Repo root, assuming the standard src/bbd/ layout.
    candidate = Path(__file__).resolve().parents[2] / CONFIG_RELPATH
    if candidate.exists():
        return candidate

    # Walk up from the working directory (covers non-editable installs).
    for parent in [Path.cwd(), *Path.cwd().parents]:
        candidate = parent / CONFIG_RELPATH
        if candidate.exists():
            return candidate
    return None


@dataclass
class ModelRegistry:
    """Parsed configs/models.yaml."""

    models: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    default_key: Optional[str] = None
    screening_keys: List[str] = field(default_factory=list)
    path: Optional[Path] = None

    def keys(self) -> List[str]:
        return list(self.models)

    def resolve(self, name_or_id: Optional[str] = None) -> ModelSpec:
        """Resolve a registry key or a raw model id to a ModelSpec.

        None resolves to the registry default. A name that is not a key is
        treated as a literal model id, so unregistered checkpoints work
        without touching the config.
        """
        if name_or_id is None:
            if not self.default_key:
                raise ValueError(
                    "No model given and no `default:` in "
                    f"{self.path or 'configs/models.yaml'}. Pass --model explicitly."
                )
            name_or_id = self.default_key

        entry = self.models.get(name_or_id)
        if entry is None:
            return _spec_from_raw_id(name_or_id)

        if "id" not in entry:
            raise ValueError(f"Model '{name_or_id}' in {self.path} has no `id:` field.")

        return ModelSpec(
            id=entry["id"],
            backend=entry.get("backend", "local"),
            dtype=entry.get("dtype", "bfloat16"),
            attn_implementation=entry.get("attn_implementation"),
            extra_body=entry.get("extra_body"),
            key=name_or_id,
            note=(entry.get("note") or "").strip(),
        )

    def screening_set(self) -> List[ModelSpec]:
        """Models swept by the cross-model behavioral screen (paper §3.2)."""
        if not self.screening_keys:
            raise ValueError(
                f"No `screening_set:` in {self.path or 'configs/models.yaml'}. "
                "Pass --models explicitly."
            )
        return [self.resolve(k) for k in self.screening_keys]

    def describe(self) -> str:
        """Table for `--list-models`."""
        if not self.models:
            return "No models registered."
        width = max(len(k) for k in self.models)
        lines = []
        for key in self.models:
            spec = self.resolve(key)
            marker = "*" if key == self.default_key else " "
            lines.append(f"{marker} {key:<{width}}  {spec.id}  [{spec.backend}]")
            if spec.note:
                lines.append(f"  {'':<{width}}  {spec.note}")
        lines.append("")
        lines.append("* = default. Any unlisted HF/API id also works with --model.")
        return "\n".join(lines)


def load_registry(path: Optional[Path | str] = None) -> ModelRegistry:
    """Load the model registry. An absent config yields an empty registry,
    so raw `--model org/name` still works in a bare checkout."""
    config_path = find_config(path)
    if config_path is None:
        return ModelRegistry()

    data = yaml.safe_load(config_path.read_text()) or {}
    return ModelRegistry(
        models=data.get("models") or {},
        default_key=data.get("default"),
        screening_keys=data.get("screening_set") or [],
        path=config_path,
    )


def resolve(name_or_id: Optional[str] = None, config: Optional[Path | str] = None) -> ModelSpec:
    """Convenience wrapper: load the registry and resolve one name."""
    return load_registry(config).resolve(name_or_id)


def add_model_argument(parser, *, flag: str = "--model", help_suffix: str = "") -> None:
    """Attach a standard `--model` option to an argparse parser.

    Used by every entrypoint so the flag behaves identically everywhere and the
    help text stays in one place.
    """
    parser.add_argument(
        flag,
        default=None,
        metavar="NAME|ID",
        help=(
            "Registry key from configs/models.yaml, or any raw HuggingFace/API "
            "model id. Defaults to the registry's `default:` entry. " + help_suffix
        ).strip(),
    )
    parser.add_argument(
        "--models-config",
        default=None,
        metavar="PATH",
        help="Override the path to models.yaml (default: <repo>/configs/models.yaml).",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print the model registry and exit.",
    )


def handle_list_models(args) -> bool:
    """If --list-models was passed, print the registry. Returns True if handled."""
    if not getattr(args, "list_models", False):
        return False
    print(load_registry(getattr(args, "models_config", None)).describe())
    return True
