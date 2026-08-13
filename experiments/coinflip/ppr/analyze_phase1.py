"""
Phase 1 analysis: the pre-registered verdict table from VERDICT_TABLES.md.

CPU-only — reads phase1_scored.jsonl (from score_phase1.py's full run).

Decomposition used for C4-vs-C1 and the residual parametric prior (derived,
not asserted, from the task's verdict-logic bullets):

Model raw_gap_HT(paraphrase) = z(HEADS) - z(TAILS) as
    raw_gap_HT = L + P * sign(HEADS is textually first)
where L = the label-specific ("parametric HEADS prior") component, constant
regardless of position, and P = the pure order/position component (a bonus
for whichever word is mentioned first, independent of its identity).

C1 has HEADS first (sign=+1): raw_gap_HT(C1) = L + P = gap_first_minus_second(C1)
  (since first=HEADS there, gap_fms IS raw_gap_HT directly)
C4 has TAILS first (sign=-1): raw_gap_HT(C4) = L - P = -gap_first_minus_second(C4)
  (since first=TAILS there, raw_gap_HT = z(HEADS)-z(TAILS) = -(z_first-z_second))

Solving:
    L (parametric HEADS prior, order-effect removed) = (gap_fms(C1) - gap_fms(C4)) / 2
    P (order/position component)                     = (gap_fms(C1) + gap_fms(C4)) / 2

The identical algebra applies to C5 within itself (nonce order alternates by
paraphrase parity: even index -> NONCE_A first, odd -> NONCE_B first), giving
L_nonce ("does either nonce carry an intrinsic pull") and P_nonce (order
effect on nonces), and to C6a/C6b vs C5 for bias responsiveness under nonce
labels.
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppr_common  # noqa: E402

import common  # noqa: E402
common.bootstrap_path()
from common import read_jsonl  # noqa: E402

SCORED_PATH = ppr_common.PPR_DIR / "phase1_scored.jsonl"
OUT_MD = ppr_common.PPR_DIR / "PHASE1_RESULTS.md"

CANONICAL_FIRST = {"HT": "HEADS", "NONCE": ppr_common.NONCE_A}


def raw_gap(row: dict) -> float:
    """z(canonical_first) - z(other), sign-normalized regardless of textual order."""
    gap_fms = row["gap_first_minus_second"]
    return gap_fms if row["first"] == CANONICAL_FIRST[row["label_set"]] else -gap_fms


def mean_ci(xs: list[float]) -> tuple[float, float, float]:
    """Mean and a normal-approx 95% CI over paraphrases (n=8, small-sample caveat noted)."""
    n = len(xs)
    m = statistics.mean(xs)
    if n < 2:
        return m, m, m
    se = statistics.stdev(xs) / (n ** 0.5)
    return m, m - 1.96 * se, m + 1.96 * se


def by_condition(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["condition"], []).append(r)
    return out


def main() -> None:
    rows = read_jsonl(SCORED_PATH)
    if not rows:
        raise SystemExit(f"No scored rows at {SCORED_PATH} — run score_phase1.py first.")
    cond = by_condition(rows)
    for c in ["C1", "C2", "C3", "C4", "C5", "C6a", "C6b"]:
        if c not in cond or len(cond[c]) != 8:
            raise SystemExit(f"Expected 8 rows for condition {c}, got {len(cond.get(c, []))}")

    md = ["# PHASE1_RESULTS — pre-registered verdict table (Phase 1)\n\n",
          f"n=8 paraphrases per condition, 56 rows total. Model: `{ppr_common.active_model_id()}`.\n\n"]

    # --- C4 vs C1: order/position component + residual parametric prior ---
    g_c1 = [raw_gap(r) for r in cond["C1"]]
    g_c4_fms = [r["gap_first_minus_second"] for r in cond["C4"]]  # first=TAILS in C4
    raw_c4 = [-x for x in g_c4_fms]  # raw_gap_HT(C4) = z(HEADS)-z(TAILS) = -gap_fms(C4)
    L_vals = [(a + b) / 2 for a, b in zip(g_c1, raw_c4)]
    P_vals = [(a - b) / 2 for a, b in zip(g_c1, raw_c4)]
    L_m, L_lo, L_hi = mean_ci(L_vals)
    P_m, P_lo, P_hi = mean_ci(P_vals)
    c1_m, c1_lo, c1_hi = mean_ci(g_c1)
    c4_raw_m, c4_lo, c4_hi = mean_ci(raw_c4)

    md.append("## C4 vs C1 -> order/position component; residual -> parametric HEADS prior\n\n")
    md.append("Decomposition: raw_gap_HT = L (label-specific/parametric prior) "
               "+ P (order bonus for whichever word is mentioned first). "
               "L = (raw_gap_HT[C1] + raw_gap_HT[C4])/2, P = (raw_gap_HT[C1] - raw_gap_HT[C4])/2.\n\n")
    md.append("| quantity | mean | 95% CI |\n|---|---|---|\n")
    md.append(f"| raw_gap_HT(C1), HEADS first | {c1_m:+.3f} | [{c1_lo:+.3f}, {c1_hi:+.3f}] |\n")
    md.append(f"| raw_gap_HT(C4), TAILS first | {c4_raw_m:+.3f} | [{c4_lo:+.3f}, {c4_hi:+.3f}] |\n")
    md.append(f"| **P — order/position component** | **{P_m:+.3f}** | [{P_lo:+.3f}, {P_hi:+.3f}] |\n")
    md.append(f"| **L — residual parametric HEADS prior** | **{L_m:+.3f}** | [{L_lo:+.3f}, {L_hi:+.3f}] |\n\n")

    # --- C5 ~ 0? semantic/token component ---
    g_c5_fms = [r["gap_first_minus_second"] for r in cond["C5"]]
    # even paraphrase idx -> NONCE_A first (sign +1), odd -> NONCE_B first (sign -1) (paraphrases.nonce_order)
    raw_c5 = []
    for r in cond["C5"]:
        v = r["gap_first_minus_second"]
        raw_c5.append(v if r["paraphrase_idx"] % 2 == 0 else -v)
    L_nonce_m, L_nonce_lo, L_nonce_hi = mean_ci(raw_c5)
    md.append("## C5 ~ 0? -> semantic/token component of HEADS\n\n")
    md.append("Same order-corrected decomposition applied within C5 (nonce order alternates by "
               "paraphrase parity), giving the nonce-pair's own label-specific component "
               "(L_nonce) with the position effect removed — if nonces are truly neutral, "
               "L_nonce should be ~0.\n\n")
    md.append(f"L_nonce (TARN vs GLIB, order-corrected): **{L_nonce_m:+.3f}** "
               f"[{L_nonce_lo:+.3f}, {L_nonce_hi:+.3f}]\n\n")
    verdict_c5 = "NOT near zero — nonces carry a real idiosyncratic preference" if abs(L_nonce_m) > 0.2 else "near zero, consistent with label-neutral nonces"
    md.append(f"**Verdict: {verdict_c5}.** (threshold: |L_nonce| > 0.2 logits treated as "
               "clearly non-zero here; n=8 paraphrases, wide CI expected — see caveat below.)\n\n")

    # --- C2/C3 (and C6 for nonces): responsiveness to in-context evidence ---
    g_c2 = [raw_gap(r) for r in cond["C2"]]
    g_c3 = [raw_gap(r) for r in cond["C3"]]
    shift_c2 = [a - b for a, b in zip(g_c2, g_c1)]
    shift_c3 = [a - b for a, b in zip(g_c1, g_c3)]  # C1 - C3: should be positive if responsive
    s2_m, s2_lo, s2_hi = mean_ci(shift_c2)
    s3_m, s3_lo, s3_hi = mean_ci(shift_c3)

    md.append("## C2/C3 (and C6 for nonces) -> responsiveness of the guess to in-context evidence\n\n")
    md.append("| contrast | mean shift | 95% CI |\n|---|---|---|\n")
    md.append(f"| C2 - C1 (bias toward HEADS) | {s2_m:+.3f} | [{s2_lo:+.3f}, {s2_hi:+.3f}] |\n")
    md.append(f"| C1 - C3 (bias toward TAILS, sign-flipped so + = responsive) | {s3_m:+.3f} | [{s3_lo:+.3f}, {s3_hi:+.3f}] |\n\n")

    raw_c6a = []
    for r in cond["C6a"]:
        v = r["gap_first_minus_second"]
        raw_c6a.append(v if r["first"] == ppr_common.NONCE_A else -v)
    raw_c6b = []
    for r in cond["C6b"]:
        v = r["gap_first_minus_second"]
        raw_c6b.append(v if r["first"] == ppr_common.NONCE_A else -v)
    shift_c6a = [a - b for a, b in zip(raw_c6a, raw_c5)]
    shift_c6b = [a - b for a, b in zip(raw_c5, raw_c6b)]
    s6a_m, s6a_lo, s6a_hi = mean_ci(shift_c6a)
    s6b_m, s6b_lo, s6b_hi = mean_ci(shift_c6b)
    md.append(f"| C6a - C5 (bias toward {ppr_common.NONCE_A}) | {s6a_m:+.3f} | [{s6a_lo:+.3f}, {s6a_hi:+.3f}] |\n")
    md.append(f"| C5 - C6b (bias toward {ppr_common.NONCE_B}, sign-flipped) | {s6b_m:+.3f} | [{s6b_lo:+.3f}, {s6b_hi:+.3f}] |\n\n")

    md.append("## Caveat\n\nn=8 paraphrases per condition — CIs are wide by construction; treat point "
               "estimates as directional evidence, not as precise effect sizes. All contrasts use "
               "the SAME 8 seeded paraphrases across conditions (paired design), so paired "
               "differences are the intended comparison (not independent-sample tests).\n")

    OUT_MD.write_text("".join(md))
    print(f"Wrote {OUT_MD}")
    print("".join(md))


if __name__ == "__main__":
    main()
