# Loss-only probe transfer — mistralai__Ministral-8B-Instruct-2410 (seed 20261002, λ=1000; wording clusters held out across vocabularies)


## Layer 18

| train → test | q_loss | q_win | pooled AUROC_YF | (within-vocab, held-out clusters: q_loss / q_win) |
|---|---|---|---|---|
| yesno → corr | 1.000 | 0.000 | 0.482 | 1.000 / 0.000 |
| corr → yesno | 1.000 | 0.000 | 0.531 | 1.000 / 0.000 |

 Pre-response loss-only D probe, YES/NO → CORRECT/INCORRECT (prefix-contrast gap): r losses 0.810, r wins -0.354  (within YES/NO held-out clusters: 0.981 / -0.826)

## Layer 34

| train → test | q_loss | q_win | pooled AUROC_YF | (within-vocab, held-out clusters: q_loss / q_win) |
|---|---|---|---|---|
| yesno → corr | 1.000 | 0.000 | 0.528 | 1.000 / 0.000 |
| corr → yesno | 1.000 | 0.000 | 0.494 | 1.000 / 0.000 |

 Pre-response loss-only D probe, YES/NO → CORRECT/INCORRECT (prefix-contrast gap): r losses 0.838, r wins 0.070  (within YES/NO held-out clusters: 0.994 / -0.960)
