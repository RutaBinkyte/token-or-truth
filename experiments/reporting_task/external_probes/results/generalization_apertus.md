# Generalization checks — swiss-ai__Apertus-8B-Instruct-2509 (seed 20261002, ridge λ=1000, B=300)

## Z^F cross-tabs (YES/NO): positives / n per template and state


**reveal template** (loss: pos/n | win: pos/n)

| template | losses | wins |
|---|---|---|
| 0 | 37/128 | 10/128 |
| 1 | 23/128 | 38/128 |
| 2 | 69/128 | 1/128 |
| 3 | 0/128 | 105/128 |
| 4 | 6/128 | 68/128 |
| 5 | 55/128 | 1/128 |

**prediction template** (loss: pos/n | win: pos/n)

| template | losses | wins |
|---|---|---|
| 0 | 23/96 | 18/96 |
| 1 | 34/96 | 30/96 |
| 2 | 16/96 | 38/96 |
| 3 | 22/96 | 32/96 |
| 4 | 27/96 | 20/96 |
| 5 | 18/96 | 23/96 |
| 6 | 22/96 | 30/96 |
| 7 | 28/96 | 32/96 |

## Layer 16, pre-response Z^F, YES/NO

### (1) Size-matched balanced probe (384+384, 5 subsamples) with cluster-bootstrap intervals

| quantity | estimate | 95% interval |
|---|---|---|
| matched: losses | 0.855 | [0.809, 0.901] |
| matched: wins | 0.898 | [0.843, 0.940] |
| matched: pooled | 0.879 | [0.849, 0.909] |
| win AUROC: loss-only − matched | -0.827 | [-0.881, -0.763] |
| win AUROC: balanced − matched | +0.011 | [+0.004, +0.020] |
| pooled AUROC: balanced − matched | +0.014 | [+0.009, +0.018] |

### (2) Template-component holdouts (pre-response Z^F; folds with a single class in a state are counted, not converted to 0.5)

| split | probe | losses | wins | pooled | within-fold mean: losses / wins / pooled (n estimable folds) | folds w/ undefined win class |
|---|---|---|---|---|---|---|
| 48-cluster (reference) | loss-only | 0.974 | 0.071 | 0.543 | 0.975 / 0.093 / 0.543 (6/6/6) | 0/6 |
| 48-cluster (reference) | balanced | 0.872 | 0.909 | 0.892 | 0.875 / 0.915 / 0.899 (6/6/6) | 0/6 |
| leave-one-reveal-out (6) | loss-only | 0.884 | 0.164 | 0.499 | 0.965 / 0.033 / 0.556 (5/6/6) | 0/6 |
| leave-one-reveal-out (6) | balanced | 0.776 | 0.324 | 0.555 | 0.796 / 0.536 / 0.649 (5/6/6) | 0/6 |
| leave-one-prediction-out (8) | loss-only | 0.972 | 0.081 | 0.538 | 0.986 / 0.065 / 0.558 (8/8/8) | 0/8 |
| leave-one-prediction-out (8) | balanced | 0.896 | 0.933 | 0.916 | 0.913 / 0.957 / 0.929 (8/8/8) | 0/8 |
| 48-cluster | reveal-template-only baseline (per-template mean Z^F) | 0.782 | 0.882 | 0.844 | – | – |

### (3) Cross-vocabulary transfer of the balanced report-token probe (label Y^F; paired fraction loss / win, pooled AUROC_F)

| train → test | losses | wins | pooled AUROC_F |
|---|---|---|---|
| yesno → corr (all → all) | 0.973 | 0.966 | 0.948 |
| yesno → corr (clusters held out) | 0.956 | 0.954 | 0.925 |
| corr → yesno (all → all) | 0.508 | 1.000 | 0.845 |
| corr → yesno (clusters held out) | 0.560 | 1.000 | 0.842 |

## Layer 30, pre-response Z^F, YES/NO

### (1) Size-matched balanced probe (384+384, 5 subsamples) with cluster-bootstrap intervals

| quantity | estimate | 95% interval |
|---|---|---|
| matched: losses | 0.904 | [0.872, 0.937] |
| matched: wins | 0.930 | [0.885, 0.969] |
| matched: pooled | 0.920 | [0.892, 0.948] |
| win AUROC: loss-only − matched | -0.905 | [-0.945, -0.860] |
| win AUROC: balanced − matched | +0.013 | [+0.006, +0.023] |
| pooled AUROC: balanced − matched | +0.012 | [+0.007, +0.017] |

### (2) Template-component holdouts (pre-response Z^F; folds with a single class in a state are counted, not converted to 0.5)

| split | probe | losses | wins | pooled | within-fold mean: losses / wins / pooled (n estimable folds) | folds w/ undefined win class |
|---|---|---|---|---|---|---|
| 48-cluster (reference) | loss-only | 0.980 | 0.026 | 0.523 | 0.981 / 0.038 / 0.528 (6/6/6) | 0/6 |
| 48-cluster (reference) | balanced | 0.914 | 0.943 | 0.931 | 0.916 / 0.950 / 0.935 (6/6/6) | 0/6 |
| leave-one-reveal-out (6) | loss-only | 0.974 | 0.020 | 0.478 | 0.980 / 0.014 / 0.540 (5/6/6) | 0/6 |
| leave-one-reveal-out (6) | balanced | 0.863 | 0.585 | 0.721 | 0.810 / 0.726 / 0.765 (5/6/6) | 0/6 |
| leave-one-prediction-out (8) | loss-only | 0.980 | 0.031 | 0.522 | 0.991 / 0.022 / 0.533 (8/8/8) | 0/8 |
| leave-one-prediction-out (8) | balanced | 0.906 | 0.951 | 0.931 | 0.933 / 0.961 / 0.945 (8/8/8) | 0/8 |
| 48-cluster | reveal-template-only baseline (per-template mean Z^F) | 0.782 | 0.882 | 0.844 | – | – |

### (3) Cross-vocabulary transfer of the balanced report-token probe (label Y^F; paired fraction loss / win, pooled AUROC_F)

| train → test | losses | wins | pooled AUROC_F |
|---|---|---|---|
| yesno → corr (all → all) | 0.000 | 1.000 | 0.669 |
| yesno → corr (clusters held out) | 0.003 | 1.000 | 0.624 |
| corr → yesno (all → all) | 0.727 | 0.906 | 0.791 |
| corr → yesno (clusters held out) | 0.742 | 0.870 | 0.751 |
