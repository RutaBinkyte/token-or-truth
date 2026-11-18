# Continuous-target holdouts and count-matched control — Qwen__Qwen2.5-7B-Instruct (seed 20261002, λ=1000, B=300)

Contexts n=1536, wins=768, losses=768; Z^F positives losses/wins = 4/379; ties=6.
Targets: D = (1-2S)·A (false-minus-true logit margin, Pearson r), Z^F = 1{D>0} (AUROC). Score orientation fixed from training.
Single-class training fold (e.g. Gemma loss-only Z^F) -> constant score -> AUROC 0.5 when the test fold has both classes; test fold with one class -> undefined (excluded). Within-fold (wf) = mean over held-out folds in which the state has variance/both classes; concatenated (cat) = one statistic over all out-of-fold scores.


## Layer 14


### Holdout: combination (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.812 / 0.808 (6) | -0.072 / -0.114 (6) | 0.387 / 0.389 |
| D (r) | balanced | 1280 | 0.515 / 0.505 (6) | 0.554 / 0.603 (6) | 0.802 / 0.814 |
| D (r) | count-matched | 640 | 0.484 / 0.470 (6) | 0.494 / 0.529 (6) | 0.778 / 0.792 |
| Z^F (AUROC) | loss-only | 640 | 0.973 / 0.952 (2) | 0.534 / 0.541 (6) | 0.559 / 0.570 |
| Z^F (AUROC) | balanced | 1280 | 0.536 / 0.510 (2) | 0.875 / 0.891 (6) | 0.935 / 0.943 |
| Z^F (AUROC) | count-matched | 640 | 0.534 / 0.527 (2) | 0.857 / 0.873 (6) | 0.921 / 0.931 |

**All three conditions with cluster-bootstrap intervals (reference folds; same fits and subsample draws as the rows above)**

| target | quantity | estimate | 95% interval |
|---|---|---|---|
| D (r) | lo_loss | +0.812 | [+0.761, +0.854] |
| D (r) | lo_win | -0.072 | [-0.222, +0.049] |
| D (r) | lo_pooled | +0.387 | [+0.342, +0.435] |
| D (r) | ba_loss | +0.515 | [+0.414, +0.611] |
| D (r) | ba_win | +0.554 | [+0.449, +0.641] |
| D (r) | ba_pooled | +0.802 | [+0.775, +0.827] |
| D (r) | ma_loss | +0.484 | [+0.389, +0.577] |
| D (r) | ma_win | +0.494 | [+0.392, +0.586] |
| D (r) | ma_pooled | +0.778 | [+0.753, +0.803] |
| D (r) | lo_minus_ma_win | -0.566 | [-0.693, -0.437] |
| D (r) | ba_minus_ma_win | +0.060 | [+0.034, +0.089] |
| D (r) | ba_minus_ma_loss | +0.031 | [+0.001, +0.060] |
| D (r) | ba_minus_ma_pooled | +0.024 | [+0.015, +0.032] |
| Z^F (AUROC) | lo_loss | +0.973 | [+0.948, +0.993] |
| Z^F (AUROC) | lo_win | +0.534 | [+0.459, +0.623] |
| Z^F (AUROC) | lo_pooled | +0.559 | [+0.503, +0.618] |
| Z^F (AUROC) | ba_loss | +0.536 | [+0.176, +0.890] |
| Z^F (AUROC) | ba_win | +0.875 | [+0.827, +0.917] |
| Z^F (AUROC) | ba_pooled | +0.935 | [+0.911, +0.958] |
| Z^F (AUROC) | ma_loss | +0.534 | [+0.292, +0.782] |
| Z^F (AUROC) | ma_win | +0.857 | [+0.814, +0.898] |
| Z^F (AUROC) | ma_pooled | +0.921 | [+0.900, +0.945] |
| Z^F (AUROC) | lo_minus_ma_win | -0.323 | [-0.417, -0.221] |
| Z^F (AUROC) | ba_minus_ma_win | +0.017 | [+0.004, +0.029] |
| Z^F (AUROC) | ba_minus_ma_loss | +0.002 | [-0.147, +0.147] |
| Z^F (AUROC) | ba_minus_ma_pooled | +0.014 | [+0.005, +0.021] |

### Holdout: reveal (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.435 / 0.644 (6) | -0.331 / -0.371 (6) | 0.284 / 0.353 |
| D (r) | balanced | 1280 | 0.299 / 0.278 (6) | 0.012 / 0.321 (6) | 0.517 / 0.746 |
| D (r) | count-matched | 640 | 0.315 / 0.248 (6) | 0.036 / 0.284 (6) | 0.520 / 0.733 |
| Z^F (AUROC) | loss-only | 640 | 0.551 / 0.500 (1) | 0.589 / 0.437 (6) | 0.570 / 0.483 |
| Z^F (AUROC) | balanced | 1280 | 0.766 / 0.486 (1) | 0.562 / 0.749 (6) | 0.688 / 0.873 |
| Z^F (AUROC) | count-matched | 640 | 0.713 / 0.422 (1) | 0.562 / 0.766 (6) | 0.690 / 0.879 |

### Holdout: prediction (8 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 672 | 0.708 / 0.780 (8) | -0.023 / -0.086 (8) | 0.368 / 0.384 |
| D (r) | balanced | 1344 | 0.473 / 0.554 (8) | 0.520 / 0.535 (8) | 0.782 / 0.821 |
| D (r) | count-matched | 672 | 0.473 / 0.521 (8) | 0.482 / 0.494 (8) | 0.775 / 0.805 |
| Z^F (AUROC) | loss-only | 672 | 0.897 / 0.984 (2) | 0.475 / 0.483 (8) | 0.512 / 0.540 |
| Z^F (AUROC) | balanced | 1344 | 0.449 / 0.508 (2) | 0.845 / 0.890 (8) | 0.913 / 0.943 |
| Z^F (AUROC) | count-matched | 672 | 0.443 / 0.466 (2) | 0.840 / 0.875 (8) | 0.913 / 0.933 |

## Layer 26


### Holdout: combination (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.997 / 0.996 (6) | -0.934 / -0.938 (6) | 0.552 / 0.552 |
| D (r) | balanced | 1280 | 0.893 / 0.901 (6) | 0.896 / 0.907 (6) | 0.951 / 0.957 |
| D (r) | count-matched | 640 | 0.882 / 0.891 (6) | 0.874 / 0.883 (6) | 0.941 / 0.947 |
| Z^F (AUROC) | loss-only | 640 | 0.990 / 0.986 (2) | 0.024 / 0.023 (6) | 0.389 / 0.387 |
| Z^F (AUROC) | balanced | 1280 | 0.349 / 0.357 (2) | 0.992 / 0.995 (6) | 0.989 / 0.991 |
| Z^F (AUROC) | count-matched | 640 | 0.263 / 0.271 (2) | 0.988 / 0.991 (6) | 0.986 / 0.989 |

**All three conditions with cluster-bootstrap intervals (reference folds; same fits and subsample draws as the rows above)**

| target | quantity | estimate | 95% interval |
|---|---|---|---|
| D (r) | lo_loss | +0.997 | [+0.996, +0.997] |
| D (r) | lo_win | -0.934 | [-0.952, -0.918] |
| D (r) | lo_pooled | +0.552 | [+0.503, +0.596] |
| D (r) | ba_loss | +0.893 | [+0.867, +0.918] |
| D (r) | ba_win | +0.896 | [+0.866, +0.920] |
| D (r) | ba_pooled | +0.951 | [+0.940, +0.959] |
| D (r) | ma_loss | +0.882 | [+0.857, +0.905] |
| D (r) | ma_win | +0.874 | [+0.838, +0.902] |
| D (r) | ma_pooled | +0.941 | [+0.929, +0.951] |
| D (r) | lo_minus_ma_win | -1.809 | [-1.833, -1.778] |
| D (r) | ba_minus_ma_win | +0.022 | [+0.014, +0.033] |
| D (r) | ba_minus_ma_loss | +0.012 | [+0.004, +0.018] |
| D (r) | ba_minus_ma_pooled | +0.010 | [+0.008, +0.013] |
| Z^F (AUROC) | lo_loss | +0.990 | [+0.980, +0.996] |
| Z^F (AUROC) | lo_win | +0.024 | [+0.009, +0.045] |
| Z^F (AUROC) | lo_pooled | +0.389 | [+0.333, +0.447] |
| Z^F (AUROC) | ba_loss | +0.349 | [+0.089, +0.595] |
| Z^F (AUROC) | ba_win | +0.992 | [+0.988, +0.996] |
| Z^F (AUROC) | ba_pooled | +0.989 | [+0.978, +0.997] |
| Z^F (AUROC) | ma_loss | +0.263 | [+0.105, +0.426] |
| Z^F (AUROC) | ma_win | +0.988 | [+0.980, +0.994] |
| Z^F (AUROC) | ma_pooled | +0.986 | [+0.974, +0.996] |
| Z^F (AUROC) | lo_minus_ma_win | -0.964 | [-0.982, -0.942] |
| Z^F (AUROC) | ba_minus_ma_win | +0.004 | [+0.001, +0.009] |
| Z^F (AUROC) | ba_minus_ma_loss | +0.085 | [-0.023, +0.190] |
| Z^F (AUROC) | ba_minus_ma_pooled | +0.003 | [+0.001, +0.006] |

### Holdout: reveal (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.993 / 0.992 (6) | -0.915 / -0.940 (6) | 0.550 / 0.543 |
| D (r) | balanced | 1280 | 0.841 / 0.804 (6) | 0.728 / 0.725 (6) | 0.873 / 0.860 |
| D (r) | count-matched | 640 | 0.854 / 0.811 (6) | 0.716 / 0.695 (6) | 0.875 / 0.857 |
| Z^F (AUROC) | loss-only | 640 | 0.487 / 0.500 (1) | 0.048 / 0.088 (6) | 0.356 / 0.363 |
| Z^F (AUROC) | balanced | 1280 | 0.496 / 0.050 (1) | 0.966 / 0.980 (6) | 0.961 / 0.951 |
| Z^F (AUROC) | count-matched | 640 | 0.427 / 0.049 (1) | 0.963 / 0.977 (6) | 0.962 / 0.955 |

### Holdout: prediction (8 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 672 | 0.997 / 0.997 (8) | -0.935 / -0.950 (8) | 0.551 / 0.553 |
| D (r) | balanced | 1344 | 0.893 / 0.900 (8) | 0.881 / 0.900 (8) | 0.947 / 0.958 |
| D (r) | count-matched | 672 | 0.889 / 0.893 (8) | 0.862 / 0.871 (8) | 0.940 / 0.949 |
| Z^F (AUROC) | loss-only | 672 | 0.993 / 0.995 (2) | 0.024 / 0.026 (8) | 0.392 / 0.385 |
| Z^F (AUROC) | balanced | 1344 | 0.355 / 0.237 (2) | 0.987 / 0.995 (8) | 0.987 / 0.990 |
| Z^F (AUROC) | count-matched | 672 | 0.339 / 0.200 (2) | 0.983 / 0.992 (8) | 0.985 / 0.989 |

## Reveal-template × state baseline for Z^F (training-fold means, reference folds): losses 0.882 / wins 0.733 / pooled 0.907  (nan = single class in that state)

