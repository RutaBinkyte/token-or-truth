# Loss-only probe transfer — google__gemma-2-9b-it (seed 20261002, λ=1000; wording clusters held out across vocabularies)


## Layer 21

| train → test | q_loss | q_win | pooled AUROC_YF | (within-vocab, held-out clusters: q_loss / q_win) |
|---|---|---|---|---|
| yesno → corr | 1.000 | 0.000 | 0.701 | 1.000 / 0.000 |
| corr → yesno | 1.000 | 0.000 | 0.601 | 1.000 / 0.000 |

 Pre-response loss-only D probe, YES/NO → CORRECT/INCORRECT (prefix-contrast gap): r losses 0.572, r wins 0.129  (within YES/NO held-out clusters: 0.905 / 0.292)

## Layer 40

| train → test | q_loss | q_win | pooled AUROC_YF | (within-vocab, held-out clusters: q_loss / q_win) |
|---|---|---|---|---|
| yesno → corr | 1.000 | 0.927 | 0.965 | 1.000 / 0.000 |
| corr → yesno | 0.996 | 0.517 | 0.794 | 1.000 / 0.000 |

 Pre-response loss-only D probe, YES/NO → CORRECT/INCORRECT (prefix-contrast gap): r losses 0.795, r wins -0.141  (within YES/NO held-out clusters: 0.991 / -0.050)
