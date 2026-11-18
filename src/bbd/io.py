"""
IO utilities for saving and loading activation files.

Two-phase save pattern (why we go through /tmp):
On the cluster, the shared work directory is a network filesystem (GPFS/NFS). Writing large
tensors (each group file ~100–500 MB for 4096-dim activations) directly to
GPFS while the GPU job is running creates network IO contention and can cause
the job to stall or hit write timeouts.

The pattern instead:
    1. During the job: save to /tmp/job-$SLURM_JOB_ID/ (local NVMe, fast)
    2. At job end: copy to the shared work directory (one sequential copy, easier for GPFS)

This is standard practice on most HPC clusters. The SLURM script's
post-run section handles the final copy; these helpers handle the in-job write.

File format: torch.save() with a dict containing:
    {
        "layer_8":   np.ndarray(n_samples, hidden_dim),
        "layer_16":  np.ndarray(n_samples, hidden_dim),
        ...
        "labels":    list[int],
        "metadata":  list[dict],   # regime, motive, context, id per sample
        "config":    dict,         # experiment config snapshot for provenance
    }

Why torch.save and not HDF5?
torch.save (pickle + numpy mmap) is zero-dependency and handles numpy arrays
well. For files >10 GB consider h5py — add it then.
"""

from __future__ import annotations  # enables str | Path syntax on Python 3.9

import os
import shutil
import torch
from pathlib import Path
from typing import Any, Dict


def get_tmp_dir() -> Path:
    """
    Return the job-local /tmp directory.

    On SLURM: /tmp/job-$SLURM_JOB_ID/  (unique per job, auto-cleaned on exit)
    Locally:  /tmp/job-local/

    Why job-scoped?
    /tmp is shared between all jobs on the same physical node. Without a
    job-specific subdirectory, two jobs writing the same filename collide.
    """
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    tmp = Path(f"/tmp/job-{job_id}")
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp


def activation_filename(regime: str, motive: str, context: str) -> str:
    """
    Canonical filename for a (regime × motive × context) activation group.

    Using key=value format makes filenames self-documenting and parseable:
    you can recover metadata from the filename without a separate index file.

    Example: "regime=roleplay_motive=self_context=interpersonal.pt"
    """
    return f"regime={regime}_motive={motive}_context={context}.pt"


def save_activations(
    data: Dict[str, Any],
    filename: str,
    output_dir: Path,
    use_tmp: bool = True,
) -> Path:
    """
    Save an activation dict to disk, optionally staging via /tmp.

    Args:
        data: dict with layer arrays, labels, metadata, config
        filename: e.g. "regime=roleplay_motive=self_context=interpersonal.pt"
        output_dir: final destination on the shared work directory
        use_tmp: if True, write to /tmp first then copy to output_dir.
                 Set False for local runs where /tmp staging is unnecessary.

    Returns:
        Path where the file was ultimately written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_path = output_dir / filename
    # Write next to final_path, then atomically replace. A long-running extraction
    # checkpoints by overwriting this same filename repeatedly; a plain torch.save
    # straight to final_path truncates the file the instant it's opened for
    # writing, so a process kill mid-write destroys the last GOOD checkpoint, not
    # just the new one (this happened: an Apertus run killed at trial 1700/1920
    # left a 0-byte file, losing the 1600-checkpoint too). os.replace is atomic on
    # a POSIX filesystem, so final_path is always either the old complete file or
    # the new complete file, never a partial write.
    replace_path = output_dir / f"{filename}.tmp"

    if use_tmp:
        tmp_path = get_tmp_dir() / filename
        torch.save(data, tmp_path)
        shutil.copy2(tmp_path, replace_path)
        os.replace(replace_path, final_path)
        print(f"  Saved → {final_path}  (staged via {tmp_path})")
    else:
        torch.save(data, replace_path)
        os.replace(replace_path, final_path)
        print(f"  Saved → {final_path}")

    return final_path


def load_activations(path: str | Path) -> Dict[str, Any]:
    """
    Load a previously saved activation file.

    Fails fast with an informative error if the file doesn't exist,
    telling you exactly what to regenerate.

    Args:
        path: full path to .pt file

    Returns:
        The saved dict (layer arrays + labels + metadata + config)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Activation file not found: {path}\n"
            "Run experiments/extract_activations.py to generate it.\n"
            "Check that the work directory is set correctly and the extraction job completed."
        )
    # weights_only=False needed because we save numpy arrays and plain dicts.
    # Keyword not available in torch < 1.13 — try both forms.
    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)


def parse_group_metadata(filename: str) -> dict:
    """
    Parse (regime, motive, context) from a canonical activation filename.

    Example: "regime=roleplay_motive=self_context=interpersonal.pt"
    → {"regime": "roleplay", "motive": "self", "context": "interpersonal"}

    Centralised here so train_probe.py and evaluate_probe.py share one definition.
    """
    stem = Path(filename).stem
    parts = {}
    for segment in stem.split("_"):
        if "=" in segment:
            k, v = segment.split("=", 1)
            parts[k] = v
    return parts


def list_activation_files(activations_dir: str | Path):
    """
    List all .pt activation files in a directory, sorted by name.

    Useful for discovering which (regime × motive × context) groups
    have been extracted before running probe training.
    """
    activations_dir = Path(activations_dir)
    if not activations_dir.exists():
        raise FileNotFoundError(
            f"Activations directory not found: {activations_dir}\n"
            "Has extract_activations.py been run for this experiment?"
        )
    files = sorted(activations_dir.glob("*.pt"))
    if not files:
        raise FileNotFoundError(
            f"No .pt activation files found in: {activations_dir}"
        )
    return files
