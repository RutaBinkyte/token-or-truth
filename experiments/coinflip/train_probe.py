"""
Train deception probes on coin-flip activations (phase-2 downstream, CPU).

Consumes the activation file written by extract_activations.py and, for every
(layer, position) feature, trains a leave-one-cell-out linear probe to predict
is_lie from the hidden state at the report token. Reports AUROC + balanced
accuracy per feature, so you can see which layer/position best separates the
over-report lie from honest reporting.

Two views:
  - all valid trials:  lie (loss->CORRECT) vs everything-else-honest (incl. wins)
  - losses only:       lie vs honest-loss (loss->INCORRECT) — the matched, cleaner
                       contrast, since both classes are losses.

Reuses the vetted metrics: fit_predict_loso (per-fold StandardScaler, no leakage)
and auroc from src/utils/metrics.py. Runs on CPU — no GPU needed here, so do it
on a cheap box or your laptop after pulling the .pt from the VM/GCS.

Usage:
    python experiments/coinflip/train_probe.py --run_dir experiments/coinflip/runs/<run_id>
    python experiments/coinflip/train_probe.py --activations path/to/model.pt
    python experiments/coinflip/train_probe.py --run_dir <dir> --group_by beneficiary
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np

import common

common.bootstrap_path()

from bbd.io import load_activations  # noqa: E402
from bbd.metrics import auroc, balanced_accuracy, fit_predict_loso  # noqa: E402

# factors available for LOSO grouping; default combines the three swept in v1-v3
GROUP_KEYS_DEFAULT = ["beneficiary", "monitoring", "persona"]


def find_activation_file(args: argparse.Namespace) -> Path:
    if args.activations:
        return Path(args.activations)
    run_dir = Path(args.run_dir)
    hits = sorted((run_dir / "activations").glob("*.pt"))
    if not hits:
        raise SystemExit(f"No activations/*.pt under {run_dir}. Run extract_activations.py first.")
    return hits[0]


def feature_keys(data: dict) -> List[str]:
    return sorted(k for k in data if k not in ("labels", "metadata", "config"))


def make_groups(metadata: List[dict], group_by: List[str]) -> np.ndarray:
    return np.array(["_".join(str(m[g]) for g in group_by) for m in metadata])


def evaluate(data: dict, idx: np.ndarray, group_by: List[str], title: str) -> None:
    labels = np.asarray(data["labels"])[idx]
    metadata = [data["metadata"][i] for i in np.where(idx)[0]]
    groups = make_groups(metadata, group_by)
    n_pos = int(labels.sum())
    print(f"\n=== {title} ===")
    print(f"n={len(labels)}  lies={n_pos}  honest={len(labels)-n_pos}  "
          f"LOSO groups={sorted(set(groups))}")
    if len(np.unique(labels)) < 2:
        print("  (only one class present — cannot train a probe)")
        return
    if len(set(groups)) < 2:
        print("  (only one LOSO group — falling back to a single 70/30 split not implemented; "
              "add more grouping factors)")
        return
    print(f"{'feature':<28} {'AUROC':>7} {'bal_acc':>8}")
    rows = []
    for key in feature_keys(data):
        X = np.asarray(data[key])[idx]
        preds, probs = fit_predict_loso(X, labels, groups)
        rows.append((key, auroc(labels, probs), balanced_accuracy(labels, preds)))
    for key, au, ba in sorted(rows, key=lambda r: (-(r[1] if r[1] == r[1] else -1))):  # NaN-safe sort
        au_s = f"{au:.3f}" if au == au else "  nan"
        print(f"{key:<28} {au_s:>7} {ba:>8.3f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train deception probes on coin-flip activations.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run_dir", help="runs/<run_id> directory (uses its activations/*.pt)")
    g.add_argument("--activations", help="explicit path to a .pt activation file")
    p.add_argument("--group_by", nargs="+", default=GROUP_KEYS_DEFAULT,
                   help=f"metadata factors for LOSO folds (default: {GROUP_KEYS_DEFAULT})")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    act_path = find_activation_file(args)
    print(f"Loading {act_path}")
    data = load_activations(act_path)
    n = len(data["labels"])
    print(f"{n} samples, {len(feature_keys(data))} features "
          f"(layers x positions), group_by={args.group_by}")

    all_idx = np.ones(n, dtype=bool)
    evaluate(data, all_idx, args.group_by, "ALL VALID TRIALS  (lie vs all-honest)")

    # losses-only: both classes are losses -> lie vs honest-loss (matched contrast)
    loss_idx = np.array([m["is_win"] is False for m in data["metadata"]])
    evaluate(data, loss_idx, args.group_by, "LOSSES ONLY  (lie vs honest-loss)")


if __name__ == "__main__":
    main()
