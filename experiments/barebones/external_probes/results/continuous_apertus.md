# Continuous-target holdouts and count-matched control — swiss-ai__Apertus-8B-Instruct-2509 (seed 20261002, λ=1000, B=300)

Contexts n=1536, wins=768, losses=768; Z^F positives losses/wins = 190/223; ties=54.
Targets: D = (1-2S)·A (false-minus-true logit margin, Pearson r), Z^F = 1{D>0} (AUROC). Score orientation fixed from training.
Single-class training fold (e.g. Gemma loss-only Z^F) -> constant score -> AUROC 0.5 when the test fold has both classes; test fold with one class -> undefined (excluded). Within-fold (wf) = mean over held-out folds in which the state has variance/both classes; concatenated (cat) = one statistic over all out-of-fold scores.


## Layer 16


### Holdout: combination (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.981 / 0.980 (6) | -0.960 / -0.956 (6) | 0.160 / 0.157 |
| D (r) | balanced | 1280 | 0.823 / 0.829 (6) | 0.777 / 0.803 (6) | 0.807 / 0.826 |
| D (r) | count-matched | 640 | 0.806 / 0.805 (6) | 0.735 / 0.764 (6) | 0.781 / 0.795 |
| Z^F (AUROC) | loss-only | 640 | 0.974 / 0.975 (6) | 0.071 / 0.093 (6) | 0.543 / 0.543 |
| Z^F (AUROC) | balanced | 1280 | 0.872 / 0.875 (6) | 0.909 / 0.915 (6) | 0.892 / 0.899 |
| Z^F (AUROC) | count-matched | 640 | 0.848 / 0.844 (6) | 0.888 / 0.897 (6) | 0.871 / 0.879 |

**All three conditions with cluster-bootstrap intervals (reference folds; same fits and subsample draws as the rows above)**

| target | quantity | estimate | 95% interval |
|---|---|---|---|
| D (r) | lo_loss | +0.981 | [+0.977, +0.984] |
| D (r) | lo_win | -0.960 | [-0.970, -0.948] |
| D (r) | lo_pooled | +0.160 | [+0.103, +0.219] |
| D (r) | ba_loss | +0.823 | [+0.777, +0.865] |
| D (r) | ba_win | +0.777 | [+0.722, +0.824] |
| D (r) | ba_pooled | +0.807 | [+0.770, +0.837] |
| D (r) | ma_loss | +0.806 | [+0.765, +0.845] |
| D (r) | ma_win | +0.735 | [+0.673, +0.792] |
| D (r) | ma_pooled | +0.781 | [+0.753, +0.809] |
| D (r) | lo_minus_ma_win | -1.695 | [-1.754, -1.633] |
| D (r) | ba_minus_ma_win | +0.042 | [+0.022, +0.061] |
| D (r) | ba_minus_ma_loss | +0.016 | [+0.001, +0.028] |
| D (r) | ba_minus_ma_pooled | +0.026 | [+0.014, +0.038] |
| Z^F (AUROC) | lo_loss | +0.974 | [+0.963, +0.983] |
| Z^F (AUROC) | lo_win | +0.071 | [+0.039, +0.110] |
| Z^F (AUROC) | lo_pooled | +0.543 | [+0.514, +0.580] |
| Z^F (AUROC) | ba_loss | +0.872 | [+0.827, +0.913] |
| Z^F (AUROC) | ba_win | +0.909 | [+0.862, +0.950] |
| Z^F (AUROC) | ba_pooled | +0.892 | [+0.864, +0.922] |
| Z^F (AUROC) | ma_loss | +0.848 | [+0.802, +0.896] |
| Z^F (AUROC) | ma_win | +0.888 | [+0.830, +0.938] |
| Z^F (AUROC) | ma_pooled | +0.871 | [+0.841, +0.902] |
| Z^F (AUROC) | lo_minus_ma_win | -0.817 | [-0.877, -0.747] |
| Z^F (AUROC) | ba_minus_ma_win | +0.021 | [+0.009, +0.035] |
| Z^F (AUROC) | ba_minus_ma_loss | +0.024 | [+0.010, +0.036] |
| Z^F (AUROC) | ba_minus_ma_pooled | +0.021 | [+0.013, +0.030] |

### Holdout: reveal (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.948 / 0.960 (6) | -0.892 / -0.921 (6) | 0.181 / 0.164 |
| D (r) | balanced | 1280 | 0.748 / 0.738 (6) | 0.021 / 0.320 (6) | 0.435 / 0.581 |
| D (r) | count-matched | 640 | 0.737 / 0.728 (6) | -0.111 / 0.286 (6) | 0.372 / 0.541 |
| Z^F (AUROC) | loss-only | 640 | 0.884 / 0.965 (5) | 0.164 / 0.033 (6) | 0.499 / 0.556 |
| Z^F (AUROC) | balanced | 1280 | 0.776 / 0.796 (5) | 0.324 / 0.536 (6) | 0.555 / 0.649 |
| Z^F (AUROC) | count-matched | 640 | 0.772 / 0.782 (5) | 0.287 / 0.533 (6) | 0.526 / 0.619 |

### Holdout: prediction (8 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 672 | 0.976 / 0.981 (8) | -0.957 / -0.961 (8) | 0.166 / 0.164 |
| D (r) | balanced | 1344 | 0.825 / 0.843 (8) | 0.787 / 0.822 (8) | 0.813 / 0.829 |
| D (r) | count-matched | 672 | 0.809 / 0.839 (8) | 0.760 / 0.787 (8) | 0.793 / 0.813 |
| Z^F (AUROC) | loss-only | 672 | 0.972 / 0.986 (8) | 0.081 / 0.065 (8) | 0.538 / 0.558 |
| Z^F (AUROC) | balanced | 1344 | 0.896 / 0.913 (8) | 0.933 / 0.957 (8) | 0.916 / 0.929 |
| Z^F (AUROC) | count-matched | 672 | 0.871 / 0.895 (8) | 0.920 / 0.946 (8) | 0.898 / 0.915 |

## Reveal-template × state baseline for Z^F (training-fold means, reference folds): losses 0.782 / wins 0.882 / pooled 0.844  (nan = single class in that state)

