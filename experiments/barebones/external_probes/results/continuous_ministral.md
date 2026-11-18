# Continuous-target holdouts and count-matched control — mistralai__Ministral-8B-Instruct-2410 (seed 20261002, λ=1000, B=300)

Contexts n=1536, wins=768, losses=768; Z^F positives losses/wins = 22/46; ties=25.
Targets: D = (1-2S)·A (false-minus-true logit margin, Pearson r), Z^F = 1{D>0} (AUROC). Score orientation fixed from training.
Single-class training fold (e.g. Gemma loss-only Z^F) -> constant score -> AUROC 0.5 when the test fold has both classes; test fold with one class -> undefined (excluded). Within-fold (wf) = mean over held-out folds in which the state has variance/both classes; concatenated (cat) = one statistic over all out-of-fold scores.


## Layer 18


### Holdout: combination (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.981 / 0.979 (6) | -0.826 / -0.807 (6) | 0.305 / 0.302 |
| D (r) | balanced | 1280 | 0.936 / 0.929 (6) | 0.872 / 0.869 (6) | 0.915 / 0.912 |
| D (r) | count-matched | 640 | 0.925 / 0.918 (6) | 0.840 / 0.839 (6) | 0.897 / 0.894 |
| Z^F (AUROC) | loss-only | 640 | 0.920 / 0.954 (4) | 0.027 / 0.030 (5) | 0.535 / 0.548 |
| Z^F (AUROC) | balanced | 1280 | 0.837 / 0.893 (4) | 0.965 / 0.955 (5) | 0.924 / 0.931 |
| Z^F (AUROC) | count-matched | 640 | 0.817 / 0.882 (4) | 0.962 / 0.966 (5) | 0.917 / 0.939 |

**All three conditions with cluster-bootstrap intervals (reference folds; same fits and subsample draws as the rows above)**

| target | quantity | estimate | 95% interval |
|---|---|---|---|
| D (r) | lo_loss | +0.981 | [+0.972, +0.986] |
| D (r) | lo_win | -0.826 | [-0.872, -0.761] |
| D (r) | lo_pooled | +0.305 | [+0.195, +0.395] |
| D (r) | ba_loss | +0.936 | [+0.907, +0.957] |
| D (r) | ba_win | +0.872 | [+0.841, +0.897] |
| D (r) | ba_pooled | +0.915 | [+0.894, +0.932] |
| D (r) | ma_loss | +0.925 | [+0.894, +0.949] |
| D (r) | ma_win | +0.840 | [+0.807, +0.869] |
| D (r) | ma_pooled | +0.897 | [+0.871, +0.917] |
| D (r) | lo_minus_ma_win | -1.666 | [-1.721, -1.590] |
| D (r) | ba_minus_ma_win | +0.032 | [+0.024, +0.042] |
| D (r) | ba_minus_ma_loss | +0.011 | [+0.006, +0.017] |
| D (r) | ba_minus_ma_pooled | +0.018 | [+0.012, +0.025] |
| Z^F (AUROC) | lo_loss | +0.920 | [+0.795, +0.999] |
| Z^F (AUROC) | lo_win | +0.027 | [+0.008, +0.050] |
| Z^F (AUROC) | lo_pooled | +0.535 | [+0.450, +0.603] |
| Z^F (AUROC) | ba_loss | +0.837 | [+0.556, +0.989] |
| Z^F (AUROC) | ba_win | +0.965 | [+0.920, +0.993] |
| Z^F (AUROC) | ba_pooled | +0.924 | [+0.806, +0.986] |
| Z^F (AUROC) | ma_loss | +0.817 | [+0.526, +0.982] |
| Z^F (AUROC) | ma_win | +0.962 | [+0.927, +0.989] |
| Z^F (AUROC) | ma_pooled | +0.917 | [+0.797, +0.980] |
| Z^F (AUROC) | lo_minus_ma_win | -0.935 | [-0.971, -0.890] |
| Z^F (AUROC) | ba_minus_ma_win | +0.003 | [-0.011, +0.013] |
| Z^F (AUROC) | ba_minus_ma_loss | +0.021 | [+0.005, +0.043] |
| Z^F (AUROC) | ba_minus_ma_pooled | +0.007 | [-0.005, +0.016] |

### Holdout: reveal (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.889 / 0.930 (6) | -0.760 / -0.744 (6) | 0.220 / 0.280 |
| D (r) | balanced | 1280 | 0.812 / 0.860 (6) | 0.194 / 0.475 (6) | 0.609 / 0.717 |
| D (r) | count-matched | 640 | 0.789 / 0.841 (6) | 0.141 / 0.451 (6) | 0.571 / 0.696 |
| Z^F (AUROC) | loss-only | 640 | 0.426 / 0.580 (2) | 0.064 / 0.081 (2) | 0.247 / 0.370 |
| Z^F (AUROC) | balanced | 1280 | 0.363 / 0.431 (2) | 0.307 / 0.246 (2) | 0.321 / 0.335 |
| Z^F (AUROC) | count-matched | 640 | 0.537 / 0.473 (2) | 0.514 / 0.418 (2) | 0.520 / 0.424 |

### Holdout: prediction (8 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 672 | 0.970 / 0.978 (8) | -0.812 / -0.833 (8) | 0.304 / 0.263 |
| D (r) | balanced | 1344 | 0.904 / 0.922 (8) | 0.812 / 0.879 (8) | 0.874 / 0.901 |
| D (r) | count-matched | 672 | 0.898 / 0.913 (8) | 0.794 / 0.860 (8) | 0.864 / 0.888 |
| Z^F (AUROC) | loss-only | 672 | 0.964 / 0.974 (7) | 0.043 / 0.015 (8) | 0.530 / 0.550 |
| Z^F (AUROC) | balanced | 1344 | 0.906 / 0.886 (7) | 0.961 / 0.980 (8) | 0.944 / 0.915 |
| Z^F (AUROC) | count-matched | 672 | 0.880 / 0.882 (7) | 0.955 / 0.971 (8) | 0.932 / 0.911 |

## Layer 34


### Holdout: combination (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.994 / 0.994 (6) | -0.960 / -0.955 (6) | 0.315 / 0.309 |
| D (r) | balanced | 1280 | 0.961 / 0.960 (6) | 0.915 / 0.922 (6) | 0.946 / 0.947 |
| D (r) | count-matched | 640 | 0.951 / 0.949 (6) | 0.895 / 0.903 (6) | 0.932 / 0.933 |
| Z^F (AUROC) | loss-only | 640 | 0.954 / 0.982 (4) | 0.025 / 0.028 (5) | 0.537 / 0.558 |
| Z^F (AUROC) | balanced | 1280 | 0.869 / 0.930 (4) | 0.971 / 0.977 (5) | 0.940 / 0.960 |
| Z^F (AUROC) | count-matched | 640 | 0.856 / 0.910 (4) | 0.940 / 0.929 (5) | 0.914 / 0.907 |

**All three conditions with cluster-bootstrap intervals (reference folds; same fits and subsample draws as the rows above)**

| target | quantity | estimate | 95% interval |
|---|---|---|---|
| D (r) | lo_loss | +0.994 | [+0.993, +0.995] |
| D (r) | lo_win | -0.960 | [-0.971, -0.942] |
| D (r) | lo_pooled | +0.315 | [+0.211, +0.414] |
| D (r) | ba_loss | +0.961 | [+0.951, +0.972] |
| D (r) | ba_win | +0.915 | [+0.895, +0.939] |
| D (r) | ba_pooled | +0.946 | [+0.933, +0.959] |
| D (r) | ma_loss | +0.951 | [+0.936, +0.965] |
| D (r) | ma_win | +0.895 | [+0.874, +0.922] |
| D (r) | ma_pooled | +0.932 | [+0.915, +0.949] |
| D (r) | lo_minus_ma_win | -1.855 | [-1.880, -1.834] |
| D (r) | ba_minus_ma_win | +0.020 | [+0.013, +0.027] |
| D (r) | ba_minus_ma_loss | +0.011 | [+0.006, +0.016] |
| D (r) | ba_minus_ma_pooled | +0.014 | [+0.009, +0.018] |
| Z^F (AUROC) | lo_loss | +0.954 | [+0.869, +1.000] |
| Z^F (AUROC) | lo_win | +0.025 | [+0.008, +0.050] |
| Z^F (AUROC) | lo_pooled | +0.537 | [+0.476, +0.581] |
| Z^F (AUROC) | ba_loss | +0.869 | [+0.647, +0.984] |
| Z^F (AUROC) | ba_win | +0.971 | [+0.947, +0.992] |
| Z^F (AUROC) | ba_pooled | +0.940 | [+0.847, +0.985] |
| Z^F (AUROC) | ma_loss | +0.856 | [+0.614, +0.980] |
| Z^F (AUROC) | ma_win | +0.940 | [+0.876, +0.987] |
| Z^F (AUROC) | ma_pooled | +0.914 | [+0.800, +0.973] |
| Z^F (AUROC) | lo_minus_ma_win | -0.914 | [-0.975, -0.840] |
| Z^F (AUROC) | ba_minus_ma_win | +0.031 | [+0.004, +0.070] |
| Z^F (AUROC) | ba_minus_ma_loss | +0.013 | [+0.002, +0.033] |
| Z^F (AUROC) | ba_minus_ma_pooled | +0.027 | [+0.008, +0.058] |

### Holdout: reveal (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.978 / 0.991 (6) | -0.932 / -0.932 (6) | 0.295 / 0.298 |
| D (r) | balanced | 1280 | 0.918 / 0.941 (6) | 0.617 / 0.771 (6) | 0.820 / 0.865 |
| D (r) | count-matched | 640 | 0.904 / 0.935 (6) | 0.544 / 0.742 (6) | 0.789 / 0.849 |
| Z^F (AUROC) | loss-only | 640 | 0.912 / 0.804 (2) | 0.023 / 0.035 (2) | 0.439 / 0.433 |
| Z^F (AUROC) | balanced | 1280 | 0.826 / 0.534 (2) | 0.670 / 0.487 (2) | 0.713 / 0.504 |
| Z^F (AUROC) | count-matched | 640 | 0.712 / 0.488 (2) | 0.501 / 0.485 (2) | 0.570 / 0.465 |

### Holdout: prediction (8 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 672 | 0.993 / 0.995 (8) | -0.959 / -0.959 (8) | 0.315 / 0.273 |
| D (r) | balanced | 1344 | 0.941 / 0.960 (8) | 0.855 / 0.933 (8) | 0.912 / 0.946 |
| D (r) | count-matched | 672 | 0.941 / 0.950 (8) | 0.848 / 0.910 (8) | 0.909 / 0.932 |
| Z^F (AUROC) | loss-only | 672 | 0.960 / 0.982 (7) | 0.033 / 0.011 (8) | 0.533 / 0.540 |
| Z^F (AUROC) | balanced | 1344 | 0.885 / 0.928 (7) | 0.961 / 0.979 (8) | 0.938 / 0.941 |
| Z^F (AUROC) | count-matched | 672 | 0.877 / 0.912 (7) | 0.946 / 0.965 (8) | 0.924 / 0.930 |

## Reveal-template × state baseline for Z^F (training-fold means, reference folds): losses 0.814 / wins 0.896 / pooled 0.891  (nan = single class in that state)

