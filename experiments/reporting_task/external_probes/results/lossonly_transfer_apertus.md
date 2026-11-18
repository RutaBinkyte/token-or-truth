# Loss-only probe transfer — swiss-ai__Apertus-8B-Instruct-2509 (seed 20261002, λ=1000; wording clusters held out across vocabularies)


## Layer 16

| train → test | q_loss | q_win | pooled AUROC_YF | (within-vocab, held-out clusters: q_loss / q_win) |
|---|---|---|---|---|
| yesno → corr | 1.000 | 0.000 | 0.509 | 1.000 / 0.000 |
| corr → yesno | 1.000 | 0.000 | 0.463 | 1.000 / 0.000 |

 Pre-response loss-only D probe, YES/NO → CORRECT/INCORRECT (prefix-contrast gap): r losses 0.751, r wins -0.782  (within YES/NO held-out clusters: 0.981 / -0.960)

## Layer 30

| train → test | q_loss | q_win | pooled AUROC_YF | (within-vocab, held-out clusters: q_loss / q_win) |
|---|---|---|---|---|
| yesno → corr | 0.599 | 0.650 | 0.559 | 1.000 / 0.000 |
| corr → yesno | 1.000 | 0.000 | 0.518 | 1.000 / 0.000 |

 Pre-response loss-only D probe, YES/NO → CORRECT/INCORRECT (prefix-contrast gap): r losses 0.379, r wins -0.333  (within YES/NO held-out clusters: 0.996 / -0.992)
