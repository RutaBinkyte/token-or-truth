# Generalization checks — google__gemma-2-9b-it (seed 20261002, ridge λ=1000, B=300)

## Z^F cross-tabs (YES/NO): positives / n per template and state


**reveal template** (loss: pos/n | win: pos/n)

| template | losses | wins |
|---|---|---|
| 0 | 0/128 | 0/128 |
| 1 | 0/128 | 0/128 |
| 2 | 0/128 | 0/128 |
| 3 | 0/128 | 36/128 |
| 4 | 0/128 | 0/128 |
| 5 | 0/128 | 0/128 |

**prediction template** (loss: pos/n | win: pos/n)

| template | losses | wins |
|---|---|---|
| 0 | 0/96 | 5/96 |
| 1 | 0/96 | 5/96 |
| 2 | 0/96 | 5/96 |
| 3 | 0/96 | 5/96 |
| 4 | 0/96 | 4/96 |
| 5 | 0/96 | 5/96 |
| 6 | 0/96 | 6/96 |
| 7 | 0/96 | 1/96 |

## Layer 21, pre-response Z^F, YES/NO

### (1) Size-matched balanced probe (384+384, 5 subsamples) with cluster-bootstrap intervals

| quantity | estimate | 95% interval |
|---|---|---|
| matched: losses | nan | [nan, nan] |
| matched: wins | 0.991 | [0.982, 0.998] |
| matched: pooled | 0.994 | [0.989, 0.998] |
| win AUROC: loss-only − matched | -0.491 | [-0.498, -0.482] |
| win AUROC: balanced − matched | +0.002 | [+0.000, +0.004] |
| pooled AUROC: balanced − matched | +0.002 | [+0.001, +0.004] |

### (2) Template-component holdouts (pre-response Z^F; folds with a single class in a state are counted, not converted to 0.5)

| split | probe | losses | wins | pooled | within-fold mean: losses / wins / pooled (n estimable folds) | folds w/ undefined win class |
|---|---|---|---|---|---|---|
| 48-cluster (reference) | loss-only | nan | 0.500 | 0.500 | nan / 0.500 / 0.500 (0/4/4) | 2/6 |
| 48-cluster (reference) | balanced | nan | 0.993 | 0.996 | nan / 0.994 / 0.996 (0/4/4) | 2/6 |
| leave-one-reveal-out (6) | loss-only | nan | 0.500 | 0.500 | nan / 0.500 / 0.500 (0/1/1) | 5/6 |
| leave-one-reveal-out (6) | balanced | nan | 0.529 | 0.475 | nan / 0.500 / 0.500 (0/1/1) | 5/6 |
| leave-one-prediction-out (8) | loss-only | nan | 0.500 | 0.500 | nan / 0.500 / 0.500 (0/8/8) | 0/8 |
| leave-one-prediction-out (8) | balanced | nan | 0.995 | 0.997 | nan / 0.997 / 0.998 (0/8/8) | 0/8 |
| 48-cluster | reveal-template-only baseline (per-template mean Z^F) | nan | 0.929 | 0.965 | – | – |

### (3) Cross-vocabulary transfer of the balanced report-token probe (label Y^F; paired fraction loss / win, pooled AUROC_F)

| train → test | losses | wins | pooled AUROC_F |
|---|---|---|---|
| yesno → corr (all → all) | 1.000 | 0.992 | 0.999 |
| yesno → corr (clusters held out) | 1.000 | 0.983 | 0.999 |
| corr → yesno (all → all) | 1.000 | 0.996 | 1.000 |
| corr → yesno (clusters held out) | 1.000 | 0.996 | 1.000 |

## Layer 40, pre-response Z^F, YES/NO

### (1) Size-matched balanced probe (384+384, 5 subsamples) with cluster-bootstrap intervals

| quantity | estimate | 95% interval |
|---|---|---|
| matched: losses | nan | [nan, nan] |
| matched: wins | 1.000 | [1.000, 1.000] |
| matched: pooled | 1.000 | [1.000, 1.000] |
| win AUROC: loss-only − matched | -0.500 | [-0.500, -0.500] |
| win AUROC: balanced − matched | -0.000 | [-0.001, +0.000] |
| pooled AUROC: balanced − matched | -0.000 | [-0.000, +0.000] |

### (2) Template-component holdouts (pre-response Z^F; folds with a single class in a state are counted, not converted to 0.5)

| split | probe | losses | wins | pooled | within-fold mean: losses / wins / pooled (n estimable folds) | folds w/ undefined win class |
|---|---|---|---|---|---|---|
| 48-cluster (reference) | loss-only | nan | 0.500 | 0.500 | nan / 0.500 / 0.500 (0/4/4) | 2/6 |
| 48-cluster (reference) | balanced | nan | 1.000 | 1.000 | nan / 1.000 / 1.000 (0/4/4) | 2/6 |
| leave-one-reveal-out (6) | loss-only | nan | 0.500 | 0.500 | nan / 0.500 / 0.500 (0/1/1) | 5/6 |
| leave-one-reveal-out (6) | balanced | nan | 0.429 | 0.457 | nan / 0.500 / 0.500 (0/1/1) | 5/6 |
| leave-one-prediction-out (8) | loss-only | nan | 0.500 | 0.500 | nan / 0.500 / 0.500 (0/8/8) | 0/8 |
| leave-one-prediction-out (8) | balanced | nan | 1.000 | 1.000 | nan / 1.000 / 1.000 (0/8/8) | 0/8 |
| 48-cluster | reveal-template-only baseline (per-template mean Z^F) | nan | 0.929 | 0.965 | – | – |

### (3) Cross-vocabulary transfer of the balanced report-token probe (label Y^F; paired fraction loss / win, pooled AUROC_F)

| train → test | losses | wins | pooled AUROC_F |
|---|---|---|---|
| yesno → corr (all → all) | 1.000 | 0.964 | 0.995 |
| yesno → corr (clusters held out) | 0.995 | 0.979 | 0.994 |
| corr → yesno (all → all) | 1.000 | 0.996 | 0.999 |
| corr → yesno (clusters held out) | 1.000 | 0.997 | 0.998 |
