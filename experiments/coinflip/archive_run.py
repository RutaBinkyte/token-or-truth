"""
Archive a coin-flip run bundle to a Google Cloud Storage bucket.

Pushes runs/<run_id>/ (activations, results, manifest, prompts snapshot, trials)
to gs://<bucket>/coinflip/runs/<run_id>/ so the heavy activation tensors are
durable and shareable, then records the gs:// URI back into manifest.json and the
registry. Git holds the code + manifest + summaries; GCS holds the bulk data.

Thin wrapper around `gsutil -m rsync` (preinstalled on the GCP Deep Learning VM).
Run it on the VM after an extraction run:

    python experiments/coinflip/archive_run.py \
        --run_dir experiments/coinflip/runs/<run_id> \
        --bucket <your-bucket>

Or point at the whole runs/ dir to sync everything:
    python experiments/coinflip/archive_run.py --runs_dir experiments/coinflip/runs --bucket <b>
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Optional


def gcs_prefix(bucket: str) -> str:
    bucket = bucket.replace("gs://", "").strip("/")
    return f"gs://{bucket}/coinflip/runs"


def rsync_run(run_dir: Path, bucket: str) -> str:
    """rsync one run dir to GCS; return the gs:// URI it was written to."""
    dest = f"{gcs_prefix(bucket)}/{run_dir.name}"
    print(f"Archiving {run_dir}  ->  {dest}")
    subprocess.run(["gsutil", "-m", "rsync", "-r", str(run_dir), dest], check=True)
    return dest


def record_uri(run_dir: Path, uri: str, registry: Optional[Path]) -> None:
    """Write the GCS URI into manifest.json and the registry entry."""
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        m["gcs_uri"] = uri
        manifest_path.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
    if registry and registry.exists():
        rows = [json.loads(x) for x in registry.read_text().splitlines() if x.strip()]
        for r in rows:
            if r.get("run_id") == run_dir.name:
                r["gcs_uri"] = uri
        registry.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Archive coin-flip run(s) to GCS.")
    p.add_argument("--bucket", required=True, help="Bucket name or gs://bucket")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run_dir", help="A single runs/<run_id> directory")
    g.add_argument("--runs_dir", help="The runs/ directory — archive every run in it")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_dir:
        run_dirs = [Path(args.run_dir)]
        registry = Path(args.run_dir).parent / "registry.jsonl"
    else:
        runs_dir = Path(args.runs_dir)
        registry = runs_dir / "registry.jsonl"
        run_dirs = [d for d in sorted(runs_dir.iterdir())
                    if d.is_dir() and (d / "manifest.json").exists()]

    if not run_dirs:
        raise SystemExit("No run directories with a manifest.json found.")

    for rd in run_dirs:
        uri = rsync_run(rd, args.bucket)
        record_uri(rd, uri, registry)
        print(f"  recorded gcs_uri in manifest for {rd.name}")

    print(f"\nArchived {len(run_dirs)} run(s) to {gcs_prefix(args.bucket)}/")


if __name__ == "__main__":
    main()
