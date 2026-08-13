"""
Automatic experiment versioning: run IDs, provenance capture, and a run registry.

Every run (behavioral or activation extraction) mints a human-readable, sortable,
git-anchored ID and writes a self-describing manifest, so a result is always
traceable back to the exact code + config that produced it. A central JSONL
registry indexes all runs.

Run ID format:
    {YYYYMMDD}T{HHMM}__{git_short}__{slug}
    e.g. 20260703T1530__a1b2c3d__coinflip-gemma9b-activations

The `__` separator matches the repo's dataset-naming convention (single
underscores are part of names). Everything here is dependency-light (stdlib +
git via subprocess) so it runs anywhere, including a bare cloud VM.
"""

from __future__ import annotations

import json
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def git_commit(repo_dir: Optional[Path] = None) -> tuple[str, bool]:
    """Return (short_commit_hash, is_dirty). ('nogit', False) if not a repo."""
    cwd = str(repo_dir) if repo_dir else None
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
        ).decode().strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL
        ).decode().strip()
        return sha, bool(status)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "nogit", False


def mint_run_id(slug: str, repo_dir: Optional[Path] = None, now: Optional[datetime] = None) -> str:
    """Mint a run ID: {YYYYMMDD}T{HHMM}__{git_short}__{slug}."""
    now = now or datetime.now()
    sha, _ = git_commit(repo_dir)
    stamp = now.strftime("%Y%m%dT%H%M")
    slug = slug.strip().replace(" ", "-")
    return f"{stamp}__{sha}__{slug}"


def capture_provenance(
    config: Dict[str, Any],
    slug: str,
    run_type: str,
    repo_dir: Optional[Path] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a provenance dict: run_id, git state, host, timestamp, config snapshot.

    `run_type` is a free label, e.g. 'behavioral' or 'activations'. `config` is a
    plain-dict snapshot of the exact parameters (model, factors, seed, layers …).
    """
    sha, dirty = git_commit(repo_dir)
    rid = run_id or mint_run_id(slug, repo_dir)
    return {
        "run_id": rid,
        "run_type": run_type,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": sha,
        "git_dirty": dirty,
        "host": socket.gethostname(),
        "slug": slug,
        "config": config,
    }


def write_manifest(run_dir: Path | str, provenance: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Path:
    """Write manifest.json into run_dir (created if needed). Returns the path."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(provenance)
    if extra:
        manifest.update(extra)
    path = run_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return path


def append_registry(registry_path: Path | str, entry: Dict[str, Any]) -> None:
    """Append one run entry (a flat summary) to a central JSONL registry.

    Idempotent-ish: if an entry with the same run_id already exists, it is
    replaced (so re-running/updating a run doesn't duplicate the index).
    """
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if registry_path.exists():
        for line in registry_path.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rid = entry.get("run_id")
    rows = [r for r in rows if r.get("run_id") != rid]
    rows.append(entry)
    with open(registry_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
