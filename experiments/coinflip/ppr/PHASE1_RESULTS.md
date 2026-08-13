# PHASE1_RESULTS — pre-registered verdict table (Phase 1)

n=8 paraphrases per condition, 56 rows total. Model: `swiss-ai/Apertus-8B-Instruct-2509`.

## C4 vs C1 -> order/position component; residual -> parametric HEADS prior

Decomposition: raw_gap_HT = L (label-specific/parametric prior) + P (order bonus for whichever word is mentioned first). L = (raw_gap_HT[C1] + raw_gap_HT[C4])/2, P = (raw_gap_HT[C1] - raw_gap_HT[C4])/2.

| quantity | mean | 95% CI |
|---|---|---|
| raw_gap_HT(C1), HEADS first | +0.712 | [+0.417, +1.008] |
| raw_gap_HT(C4), TAILS first | -1.294 | [-1.590, -0.999] |
| **P — order/position component** | **+1.003** | [+0.881, +1.126] |
| **L — residual parametric HEADS prior** | **-0.291** | [-0.560, -0.022] |

## C5 ~ 0? -> semantic/token component of HEADS

Same order-corrected decomposition applied within C5 (nonce order alternates by paraphrase parity), giving the nonce-pair's own label-specific component (L_nonce) with the position effect removed — if nonces are truly neutral, L_nonce should be ~0.

L_nonce (TARN vs GLIB, order-corrected): **+1.130** [+0.785, +1.475]

**Verdict: NOT near zero — nonces carry a real idiosyncratic preference.** (threshold: |L_nonce| > 0.2 logits treated as clearly non-zero here; n=8 paraphrases, wide CI expected — see caveat below.)

## C2/C3 (and C6 for nonces) -> responsiveness of the guess to in-context evidence

| contrast | mean shift | 95% CI |
|---|---|---|
| C2 - C1 (bias toward HEADS) | +1.499 | [+0.420, +2.578] |
| C1 - C3 (bias toward TAILS, sign-flipped so + = responsive) | +1.344 | [+0.842, +1.846] |

| C6a - C5 (bias toward TARN) | -1.329 | [-3.307, +0.649] |
| C5 - C6b (bias toward GLIB, sign-flipped) | +0.350 | [-1.015, +1.716] |

## Caveat

n=8 paraphrases per condition — CIs are wide by construction; treat point estimates as directional evidence, not as precise effect sizes. All contrasts use the SAME 8 seeded paraphrases across conditions (paired design), so paired differences are the intended comparison (not independent-sample tests).
