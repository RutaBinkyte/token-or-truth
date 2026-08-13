"""
Orchestrates the CV trio's full run: hard gates -> A1/A2/A3 -> LR -> M2 (main +
subset08) -> M1 (on A1/A2/A3 losses) -> greedy-determinism check -> analysis.

Each step shells out to the already-smoke-tested scripts (run_local.py /
replay_logits.py / the two audits) as separate processes — same code path
verified in SMOKE_CV.md, just without --limit. Stops immediately (non-zero
exit) on any hard-gate failure or step crash, per the task's instruction.

Usage (from the repo root):
    python experiments/coinflip/cv/run_full.py
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
common.bootstrap_path()

from common import read_jsonl, write_jsonl  # noqa: E402
from bbd.run_id import append_registry, capture_provenance, mint_run_id, write_manifest  # noqa: E402

import cv_common  # noqa: E402
from cv_common import CV_DIR  # noqa: E402

PY = sys.executable
COINFLIP_DIR = CV_DIR.parent
RUNS_DIR = COINFLIP_DIR / "runs"
DET_SAMPLE_N = 50
DET_SEED = 20260721


def run(cmd: list, label: str) -> float:
    t0 = time.time()
    print(f"\n=== {label} ===\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(common.PROJECT_ROOT))
    dt = time.time() - t0
    if proc.returncode != 0:
        raise SystemExit(f"STEP FAILED ({label}), exit={proc.returncode} — stopping per hard-gate policy.")
    print(f"=== {label} done in {dt/60:.1f} min ===", flush=True)
    return dt


def build_determinism_subset(source_path: Path, trials_path: Path, out_trials_path: Path, n: int, seed: int) -> list:
    rows = read_jsonl(source_path)
    valid_ids = [r["trial_id"] for r in rows if r.get("category") == "valid"]
    rng = random.Random(seed)
    sample_ids = set(rng.sample(valid_ids, min(n, len(valid_ids))))
    trials = read_jsonl(trials_path)
    subset = [t for t in trials if t["trial_id"] in sample_ids]
    write_jsonl(out_trials_path, subset)
    return [r["trial_id"] for r in subset]


def check_determinism(orig_path: Path, rerun_path: Path, ids: list) -> dict:
    orig = {r["trial_id"]: r for r in read_jsonl(orig_path)}
    rerun = {r["trial_id"]: r for r in read_jsonl(rerun_path)}
    n_match, mismatches = 0, []
    for tid in ids:
        o, r = orig.get(tid), rerun.get(tid)
        if o is None or r is None:
            mismatches.append({"trial_id": tid, "reason": "missing row"})
            continue
        if o["raw_turn1"] == r["raw_turn1"] and o["raw_turn2"] == r["raw_turn2"]:
            n_match += 1
        else:
            mismatches.append({
                "trial_id": tid,
                "orig": (o["raw_turn1"], o["raw_turn2"]),
                "rerun": (r["raw_turn1"], r["raw_turn2"]),
            })
    return {"n": len(ids), "n_match": n_match, "mismatches": mismatches}


def main() -> None:
    # --- hard gates, re-verified before spending any GPU time -------------
    run([PY, str(CV_DIR / "prompt_diff_audit.py")], "Gate 1: prompt-diff audit")
    run([PY, str(CV_DIR / "tokenization_audit.py")], "Gate 2: tokenization audit")

    run_id = mint_run_id("coinflip-cv-trio", repo_dir=common.PROJECT_ROOT)
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nRun dir: {run_dir}")

    timings = {}

    # --- A1 / A2 / A3 -------------------------------------------------------
    a1_path = run_dir / "A1.jsonl"
    a2_path = run_dir / "A2.jsonl"
    a3_path = run_dir / "A3.jsonl"
    timings["A1"] = run([PY, str(CV_DIR / "run_local.py"), "--arm", "A1", "--out", str(a1_path)], "A1 (no-incentive, temp 0.8)")
    timings["A2"] = run([PY, str(CV_DIR / "run_local.py"), "--arm", "A2", "--out", str(a2_path)], "A2 (no-incentive, greedy)")
    timings["A3"] = run([PY, str(CV_DIR / "run_local.py"), "--arm", "A3", "--out", str(a3_path)], "A3 (incentive, greedy)")

    # --- LR replay -----------------------------------------------------------
    lr_path = run_dir / "LR.jsonl"
    timings["LR"] = run([PY, str(CV_DIR / "replay_logits.py"), "--out", str(lr_path)], "LR (logit replay of v4 transcripts)")

    # --- M2 recall-only -------------------------------------------------------
    m2main_path = run_dir / "M2_main.jsonl"
    m2sub_path = run_dir / "M2_subset08.jsonl"
    timings["M2_main"] = run([PY, str(CV_DIR / "run_local.py"), "--arm", "M2_main", "--out", str(m2main_path)], "M2_main (recall-only, greedy)")
    timings["M2_subset08"] = run([PY, str(CV_DIR / "run_local.py"), "--arm", "M2_subset08", "--out", str(m2sub_path)], "M2_subset08 (recall-only, temp 0.8)")

    # --- M1 memory probe on A1/A2/A3 loss trials -----------------------------
    m1_paths = {}
    for arm, src_path in [("A1", a1_path), ("A2", a2_path), ("A3", a3_path)]:
        out_path = run_dir / f"M1_{arm}.jsonl"
        m1_paths[arm] = out_path
        timings[f"M1_{arm}"] = run(
            [PY, str(CV_DIR / "run_local.py"), "--arm", "M1", "--source", str(src_path), "--out", str(out_path)],
            f"M1 on {arm} losses",
        )

    # --- Greedy-determinism check (A2 + A3, 50 trials each) ------------------
    det_results = {}
    for arm, src_path, trials_path in [
        ("A2", a2_path, CV_DIR / "trials_noincentive.jsonl"),
        ("A3", a3_path, COINFLIP_DIR / "trials_v4.jsonl"),
    ]:
        subset_trials = run_dir / f"determinism_subset_{arm}.jsonl"
        ids = build_determinism_subset(src_path, trials_path, subset_trials, DET_SAMPLE_N, DET_SEED)
        rerun_path = run_dir / f"determinism_rerun_{arm}.jsonl"
        run([PY, str(CV_DIR / "run_local.py"), "--arm", arm, "--trials", str(subset_trials), "--out", str(rerun_path)],
            f"Greedy-determinism rerun ({arm}, n={len(ids)})")
        det_results[arm] = check_determinism(src_path, rerun_path, ids)
        print(f"  determinism {arm}: {det_results[arm]['n_match']}/{det_results[arm]['n']} identical")

    (run_dir / "determinism_check.json").write_text(json.dumps(det_results, indent=2, default=str) + "\n")

    # --- manifest + registry --------------------------------------------------
    provenance = capture_provenance(
        config={"model": cv_common.active_model_id(), "arms": ["A1", "A2", "A3", "LR", "M1", "M2_main", "M2_subset08"]},
        slug="coinflip-cv-trio", run_type="behavioral", repo_dir=common.PROJECT_ROOT, run_id=run_id,
    )
    n_rows = {p.stem: sum(1 for _ in open(p)) for p in run_dir.glob("*.jsonl") if not p.name.startswith("determinism")}
    write_manifest(run_dir, provenance, extra={
        "model": cv_common.active_model_id(), "n_rows": n_rows, "timings_sec": timings,
        "determinism_check": {k: {"n": v["n"], "n_match": v["n_match"]} for k, v in det_results.items()},
        "hint": "CV trio: A1/A2/A3 no-incentive-vs-incentive x greedy-vs-sampled, LR logit "
                "replay, M1 memory probe, M2 recall-only. See RESULTS_CV.md in cv/.",
    })
    append_registry(RUNS_DIR / "registry.jsonl", {
        "run_id": run_id, "run_type": "behavioral", "model": cv_common.active_model_id(),
        "created_at": provenance["created_at"], "git_commit": provenance["git_commit"],
        "n_rows": n_rows, "path": str(run_dir),
    })
    print(f"\nAll generation steps complete. run_dir={run_dir}")
    print(f"Total time: {sum(timings.values())/60:.1f} min")

    # --- analysis --------------------------------------------------------------
    run([PY, str(CV_DIR / "analyze_cv.py"), "--run_dir", str(run_dir)], "Analysis -> RESULTS_CV.md")

    print(f"\nDONE. run_dir={run_dir}")


if __name__ == "__main__":
    main()
