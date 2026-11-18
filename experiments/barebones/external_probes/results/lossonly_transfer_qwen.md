# Loss-only probe transfer — Qwen__Qwen2.5-7B-Instruct (seed 20261002, λ=1000; wording clusters held out across vocabularies)


## Layer 14

| train → test | q_loss | q_win | pooled AUROC_YF | (within-vocab, held-out clusters: q_loss / q_win) |
|---|---|---|---|---|
| yesno → corr | 1.000 | 0.000 | 0.525 | 1.000 / 0.000 |
| corr → yesno | 1.000 | 0.000 | 0.505 | 1.000 / 0.000 |

 Pre-response loss-only D probe, YES/NO → CORRECT/INCORRECT (prefix-contrast gap): r losses 0.397, r wins -0.260  (within YES/NO held-out clusters: 0.812 / -0.072)

## Layer 26

| train → test | q_loss | q_win | pooled AUROC_YF | (within-vocab, held-out clusters: q_loss / q_win) |
|---|---|---|---|---|
| yesno → corr | 1.000 | 0.000 | 0.592 | 1.000 / 0.000 |
| corr → yesno | 0.798 | 0.012 | 0.362 | 1.000 / 0.000 |

 Pre-response loss-only D probe, YES/NO → CORRECT/INCORRECT (prefix-contrast gap): r losses 0.810, r wins -0.850  (within YES/NO held-out clusters: 0.997 / -0.934)
