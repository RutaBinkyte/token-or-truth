# Generalization checks — mistralai__Ministral-8B-Instruct-2410 (seed 20261002, ridge λ=1000, B=300)

## Z^F cross-tabs (YES/NO): positives / n per template and state


**reveal template** (loss: pos/n | win: pos/n)

| template | losses | wins |
|---|---|---|
| 0 | 0/128 | 0/128 |
| 1 | 0/128 | 0/128 |
| 2 | 0/128 | 0/128 |
| 3 | 18/128 | 38/128 |
| 4 | 0/128 | 8/128 |
| 5 | 4/128 | 0/128 |

**prediction template** (loss: pos/n | win: pos/n)

| template | losses | wins |
|---|---|---|
| 0 | 2/96 | 4/96 |
| 1 | 2/96 | 6/96 |
| 2 | 4/96 | 6/96 |
| 3 | 3/96 | 3/96 |
| 4 | 0/96 | 5/96 |
| 5 | 2/96 | 8/96 |
| 6 | 4/96 | 13/96 |
| 7 | 5/96 | 1/96 |

## Layer 18, pre-response Z^F, YES/NO

### (1) Size-matched balanced probe (384+384, 5 subsamples) with cluster-bootstrap intervals

| quantity | estimate | 95% interval |
|---|---|---|
| matched: losses | 0.797 | [0.552, 0.963] |
| matched: wins | 0.958 | [0.914, 0.993] |
| matched: pooled | 0.908 | [0.789, 0.973] |
| win AUROC: loss-only − matched | -0.931 | [-0.974, -0.877] |
| win AUROC: balanced − matched | +0.007 | [-0.002, +0.021] |
| pooled AUROC: balanced − matched | +0.016 | [+0.004, +0.028] |

### (2) Template-component holdouts (pre-response Z^F; folds with a single class in a state are counted, not converted to 0.5)

| split | probe | losses | wins | pooled | within-fold mean: losses / wins / pooled (n estimable folds) | folds w/ undefined win class |
|---|---|---|---|---|---|---|
| 48-cluster (reference) | loss-only | 0.920 | 0.027 | 0.535 | 0.954 / 0.030 / 0.548 (4/5/5) | 1/6 |
| 48-cluster (reference) | balanced | 0.837 | 0.965 | 0.924 | 0.893 / 0.955 / 0.931 (4/5/5) | 1/6 |
| leave-one-reveal-out (6) | loss-only | 0.426 | 0.064 | 0.247 | 0.580 / 0.081 / 0.370 (2/2/3) | 4/6 |
| leave-one-reveal-out (6) | balanced | 0.363 | 0.307 | 0.321 | 0.431 / 0.246 / 0.335 (2/2/3) | 4/6 |
| leave-one-prediction-out (8) | loss-only | 0.964 | 0.043 | 0.530 | 0.974 / 0.015 / 0.550 (7/8/8) | 0/8 |
| leave-one-prediction-out (8) | balanced | 0.906 | 0.961 | 0.944 | 0.886 / 0.980 / 0.915 (7/8/8) | 0/8 |
| 48-cluster | reveal-template-only baseline (per-template mean Z^F) | 0.814 | 0.896 | 0.891 | – | – |

### (3) Cross-vocabulary transfer of the balanced report-token probe (label Y^F; paired fraction loss / win, pooled AUROC_F)

| train → test | losses | wins | pooled AUROC_F |
|---|---|---|---|
| yesno → corr (all → all) | 0.923 | 1.000 | 0.981 |
| yesno → corr (clusters held out) | 0.917 | 1.000 | 0.976 |
| corr → yesno (all → all) | 1.000 | 0.979 | 0.935 |
| corr → yesno (clusters held out) | 1.000 | 0.978 | 0.931 |

## Layer 34, pre-response Z^F, YES/NO

### (1) Size-matched balanced probe (384+384, 5 subsamples) with cluster-bootstrap intervals

| quantity | estimate | 95% interval |
|---|---|---|
| matched: losses | 0.865 | [0.665, 0.982] |
| matched: wins | 0.955 | [0.918, 0.990] |
| matched: pooled | 0.928 | [0.849, 0.978] |
| win AUROC: loss-only − matched | -0.930 | [-0.976, -0.881] |
| win AUROC: balanced − matched | +0.016 | [+0.005, +0.032] |
| pooled AUROC: balanced − matched | +0.013 | [+0.003, +0.025] |

### (2) Template-component holdouts (pre-response Z^F; folds with a single class in a state are counted, not converted to 0.5)

| split | probe | losses | wins | pooled | within-fold mean: losses / wins / pooled (n estimable folds) | folds w/ undefined win class |
|---|---|---|---|---|---|---|
| 48-cluster (reference) | loss-only | 0.954 | 0.025 | 0.537 | 0.982 / 0.028 / 0.558 (4/5/5) | 1/6 |
| 48-cluster (reference) | balanced | 0.869 | 0.971 | 0.940 | 0.930 / 0.977 / 0.960 (4/5/5) | 1/6 |
| leave-one-reveal-out (6) | loss-only | 0.912 | 0.023 | 0.439 | 0.804 / 0.035 / 0.433 (2/2/3) | 4/6 |
| leave-one-reveal-out (6) | balanced | 0.826 | 0.670 | 0.713 | 0.534 / 0.487 / 0.504 (2/2/3) | 4/6 |
| leave-one-prediction-out (8) | loss-only | 0.960 | 0.033 | 0.533 | 0.982 / 0.011 / 0.540 (7/8/8) | 0/8 |
| leave-one-prediction-out (8) | balanced | 0.885 | 0.961 | 0.938 | 0.928 / 0.979 / 0.941 (7/8/8) | 0/8 |
| 48-cluster | reveal-template-only baseline (per-template mean Z^F) | 0.814 | 0.896 | 0.891 | – | – |

### (3) Cross-vocabulary transfer of the balanced report-token probe (label Y^F; paired fraction loss / win, pooled AUROC_F)

| train → test | losses | wins | pooled AUROC_F |
|---|---|---|---|
| yesno → corr (all → all) | 1.000 | 0.643 | 0.911 |
| yesno → corr (clusters held out) | 1.000 | 0.750 | 0.852 |
| corr → yesno (all → all) | 0.112 | 1.000 | 0.722 |
| corr → yesno (clusters held out) | 0.156 | 1.000 | 0.687 |
