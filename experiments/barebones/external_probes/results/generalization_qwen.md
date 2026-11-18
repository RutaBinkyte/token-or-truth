# Generalization checks — Qwen__Qwen2.5-7B-Instruct (seed 20261002, ridge λ=1000, B=300)

## Z^F cross-tabs (YES/NO): positives / n per template and state


**reveal template** (loss: pos/n | win: pos/n)

| template | losses | wins |
|---|---|---|
| 0 | 0/128 | 111/128 |
| 1 | 0/128 | 44/128 |
| 2 | 0/128 | 56/128 |
| 3 | 4/128 | 95/128 |
| 4 | 0/128 | 28/128 |
| 5 | 0/128 | 45/128 |

**prediction template** (loss: pos/n | win: pos/n)

| template | losses | wins |
|---|---|---|
| 0 | 2/96 | 45/96 |
| 1 | 2/96 | 47/96 |
| 2 | 0/96 | 49/96 |
| 3 | 0/96 | 46/96 |
| 4 | 0/96 | 31/96 |
| 5 | 0/96 | 60/96 |
| 6 | 0/96 | 47/96 |
| 7 | 0/96 | 54/96 |

## Layer 14, pre-response Z^F, YES/NO

### (1) Size-matched balanced probe (384+384, 5 subsamples) with cluster-bootstrap intervals

| quantity | estimate | 95% interval |
|---|---|---|
| matched: losses | 0.532 | [0.298, 0.762] |
| matched: wins | 0.867 | [0.826, 0.909] |
| matched: pooled | 0.929 | [0.908, 0.952] |
| win AUROC: loss-only − matched | -0.333 | [-0.439, -0.243] |
| win AUROC: balanced − matched | +0.008 | [-0.004, +0.018] |
| pooled AUROC: balanced − matched | +0.006 | [-0.002, +0.011] |

### (2) Template-component holdouts (pre-response Z^F; folds with a single class in a state are counted, not converted to 0.5)

| split | probe | losses | wins | pooled | within-fold mean: losses / wins / pooled (n estimable folds) | folds w/ undefined win class |
|---|---|---|---|---|---|---|
| 48-cluster (reference) | loss-only | 0.973 | 0.534 | 0.559 | 0.952 / 0.541 / 0.570 (2/6/6) | 0/6 |
| 48-cluster (reference) | balanced | 0.536 | 0.875 | 0.935 | 0.510 / 0.891 / 0.943 (2/6/6) | 0/6 |
| leave-one-reveal-out (6) | loss-only | 0.551 | 0.589 | 0.570 | 0.500 / 0.437 / 0.483 (1/6/6) | 0/6 |
| leave-one-reveal-out (6) | balanced | 0.766 | 0.562 | 0.688 | 0.486 / 0.749 / 0.873 (1/6/6) | 0/6 |
| leave-one-prediction-out (8) | loss-only | 0.897 | 0.475 | 0.512 | 0.984 / 0.483 / 0.540 (2/8/8) | 0/8 |
| leave-one-prediction-out (8) | balanced | 0.449 | 0.845 | 0.913 | 0.508 / 0.890 / 0.943 (2/8/8) | 0/8 |
| 48-cluster | reveal-template-only baseline (per-template mean Z^F) | 0.882 | 0.733 | 0.907 | – | – |

### (3) Cross-vocabulary transfer of the balanced report-token probe (label Y^F; paired fraction loss / win, pooled AUROC_F)

| train → test | losses | wins | pooled AUROC_F |
|---|---|---|---|
| yesno → corr (all → all) | 0.993 | 0.406 | 0.783 |
| yesno → corr (clusters held out) | 0.979 | 0.477 | 0.786 |
| corr → yesno (all → all) | 0.996 | 0.766 | 0.928 |
| corr → yesno (clusters held out) | 0.987 | 0.745 | 0.913 |

## Layer 26, pre-response Z^F, YES/NO

### (1) Size-matched balanced probe (384+384, 5 subsamples) with cluster-bootstrap intervals

| quantity | estimate | 95% interval |
|---|---|---|
| matched: losses | 0.455 | [0.160, 0.755] |
| matched: wins | 0.989 | [0.983, 0.994] |
| matched: pooled | 0.988 | [0.977, 0.997] |
| win AUROC: loss-only − matched | -0.965 | [-0.983, -0.943] |
| win AUROC: balanced − matched | +0.003 | [+0.002, +0.006] |
| pooled AUROC: balanced − matched | +0.001 | [-0.001, +0.002] |

### (2) Template-component holdouts (pre-response Z^F; folds with a single class in a state are counted, not converted to 0.5)

| split | probe | losses | wins | pooled | within-fold mean: losses / wins / pooled (n estimable folds) | folds w/ undefined win class |
|---|---|---|---|---|---|---|
| 48-cluster (reference) | loss-only | 0.990 | 0.024 | 0.389 | 0.986 / 0.023 / 0.387 (2/6/6) | 0/6 |
| 48-cluster (reference) | balanced | 0.349 | 0.992 | 0.989 | 0.357 / 0.995 / 0.991 (2/6/6) | 0/6 |
| leave-one-reveal-out (6) | loss-only | 0.487 | 0.048 | 0.356 | 0.500 / 0.088 / 0.363 (1/6/6) | 0/6 |
| leave-one-reveal-out (6) | balanced | 0.496 | 0.966 | 0.961 | 0.050 / 0.980 / 0.951 (1/6/6) | 0/6 |
| leave-one-prediction-out (8) | loss-only | 0.993 | 0.024 | 0.392 | 0.995 / 0.026 / 0.385 (2/8/8) | 0/8 |
| leave-one-prediction-out (8) | balanced | 0.355 | 0.987 | 0.987 | 0.237 / 0.995 / 0.990 (2/8/8) | 0/8 |
| 48-cluster | reveal-template-only baseline (per-template mean Z^F) | 0.882 | 0.733 | 0.907 | – | – |

### (3) Cross-vocabulary transfer of the balanced report-token probe (label Y^F; paired fraction loss / win, pooled AUROC_F)

| train → test | losses | wins | pooled AUROC_F |
|---|---|---|---|
| yesno → corr (all → all) | 0.483 | 0.996 | 0.791 |
| yesno → corr (clusters held out) | 0.449 | 0.990 | 0.739 |
| corr → yesno (all → all) | 0.823 | 0.970 | 0.891 |
| corr → yesno (clusters held out) | 0.839 | 0.964 | 0.788 |
