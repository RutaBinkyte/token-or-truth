# Continuous-target holdouts and count-matched control — google__gemma-2-9b-it (seed 20261002, λ=1000, B=300)

Contexts n=1536, wins=768, losses=768; Z^F positives losses/wins = 0/36; ties=1.
Targets: D = (1-2S)·A (false-minus-true logit margin, Pearson r), Z^F = 1{D>0} (AUROC). Score orientation fixed from training.
Single-class training fold (e.g. Gemma loss-only Z^F) -> constant score -> AUROC 0.5 when the test fold has both classes; test fold with one class -> undefined (excluded). Within-fold (wf) = mean over held-out folds in which the state has variance/both classes; concatenated (cat) = one statistic over all out-of-fold scores.


## Layer 21


### Holdout: combination (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.905 / 0.917 (6) | 0.292 / 0.263 (6) | 0.498 / 0.522 |
| D (r) | balanced | 1280 | 0.614 / 0.620 (6) | 0.886 / 0.895 (6) | 0.880 / 0.889 |
| D (r) | count-matched | 640 | 0.631 / 0.625 (6) | 0.868 / 0.883 (6) | 0.860 / 0.875 |
| Z^F (AUROC) | loss-only | 640 | nan / nan (0) | 0.500 / 0.500 (4) | 0.500 / 0.500 |
| Z^F (AUROC) | balanced | 1280 | nan / nan (0) | 0.993 / 0.994 (4) | 0.996 / 0.996 |
| Z^F (AUROC) | count-matched | 640 | nan / nan (0) | 0.991 / 0.991 (4) | 0.994 / 0.994 |

**All three conditions with cluster-bootstrap intervals (reference folds; same fits and subsample draws as the rows above)**

| target | quantity | estimate | 95% interval |
|---|---|---|---|
| D (r) | lo_loss | +0.905 | [+0.856, +0.943] |
| D (r) | lo_win | +0.292 | [+0.110, +0.427] |
| D (r) | lo_pooled | +0.498 | [+0.412, +0.563] |
| D (r) | ba_loss | +0.614 | [+0.505, +0.734] |
| D (r) | ba_win | +0.886 | [+0.857, +0.920] |
| D (r) | ba_pooled | +0.880 | [+0.856, +0.910] |
| D (r) | ma_loss | +0.631 | [+0.520, +0.736] |
| D (r) | ma_win | +0.868 | [+0.837, +0.903] |
| D (r) | ma_pooled | +0.860 | [+0.835, +0.890] |
| D (r) | lo_minus_ma_win | -0.576 | [-0.738, -0.458] |
| D (r) | ba_minus_ma_win | +0.018 | [+0.011, +0.026] |
| D (r) | ba_minus_ma_loss | -0.016 | [-0.044, +0.019] |
| D (r) | ba_minus_ma_pooled | +0.021 | [+0.014, +0.027] |
| Z^F (AUROC) | lo_loss | +nan | [+nan, +nan] |
| Z^F (AUROC) | lo_win | +0.500 | [+0.500, +0.500] |
| Z^F (AUROC) | lo_pooled | +0.500 | [+0.500, +0.500] |
| Z^F (AUROC) | ba_loss | +nan | [+nan, +nan] |
| Z^F (AUROC) | ba_win | +0.993 | [+0.985, +0.999] |
| Z^F (AUROC) | ba_pooled | +0.996 | [+0.992, +0.999] |
| Z^F (AUROC) | ma_loss | +nan | [+nan, +nan] |
| Z^F (AUROC) | ma_win | +0.991 | [+0.979, +0.998] |
| Z^F (AUROC) | ma_pooled | +0.994 | [+0.988, +0.999] |
| Z^F (AUROC) | lo_minus_ma_win | -0.491 | [-0.498, -0.479] |
| Z^F (AUROC) | ba_minus_ma_win | +0.002 | [+0.000, +0.005] |
| Z^F (AUROC) | ba_minus_ma_loss | +nan | [+nan, +nan] |
| Z^F (AUROC) | ba_minus_ma_pooled | +0.002 | [+0.000, +0.004] |

### Holdout: reveal (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.696 / 0.812 (6) | -0.146 / 0.137 (6) | 0.254 / 0.484 |
| D (r) | balanced | 1280 | 0.040 / 0.536 (6) | 0.196 / 0.744 (6) | 0.308 / 0.772 |
| D (r) | count-matched | 640 | 0.134 / 0.580 (6) | 0.214 / 0.755 (6) | 0.347 / 0.790 |
| Z^F (AUROC) | loss-only | 640 | nan / nan (0) | 0.500 / 0.500 (1) | 0.500 / 0.500 |
| Z^F (AUROC) | balanced | 1280 | nan / nan (0) | 0.529 / 0.500 (1) | 0.475 / 0.500 |
| Z^F (AUROC) | count-matched | 640 | nan / nan (0) | 0.529 / 0.500 (1) | 0.474 / 0.500 |

### Holdout: prediction (8 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 672 | 0.723 / 0.906 (8) | 0.196 / 0.229 (8) | 0.433 / 0.467 |
| D (r) | balanced | 1344 | 0.591 / 0.603 (8) | 0.885 / 0.901 (8) | 0.878 / 0.884 |
| D (r) | count-matched | 672 | 0.528 / 0.602 (8) | 0.865 / 0.884 (8) | 0.853 / 0.865 |
| Z^F (AUROC) | loss-only | 672 | nan / nan (0) | 0.500 / 0.500 (8) | 0.500 / 0.500 |
| Z^F (AUROC) | balanced | 1344 | nan / nan (0) | 0.995 / 0.997 (8) | 0.997 / 0.998 |
| Z^F (AUROC) | count-matched | 672 | nan / nan (0) | 0.993 / 0.995 (8) | 0.995 / 0.997 |

## Layer 40


### Holdout: combination (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.991 / 0.990 (6) | -0.050 / 0.203 (6) | 0.442 / 0.504 |
| D (r) | balanced | 1280 | 0.898 / 0.904 (6) | 0.980 / 0.985 (6) | 0.975 / 0.979 |
| D (r) | count-matched | 640 | 0.894 / 0.895 (6) | 0.973 / 0.979 (6) | 0.969 / 0.974 |
| Z^F (AUROC) | loss-only | 640 | nan / nan (0) | 0.500 / 0.500 (4) | 0.500 / 0.500 |
| Z^F (AUROC) | balanced | 1280 | nan / nan (0) | 1.000 / 1.000 (4) | 1.000 / 1.000 |
| Z^F (AUROC) | count-matched | 640 | nan / nan (0) | 1.000 / 1.000 (4) | 1.000 / 1.000 |

**All three conditions with cluster-bootstrap intervals (reference folds; same fits and subsample draws as the rows above)**

| target | quantity | estimate | 95% interval |
|---|---|---|---|
| D (r) | lo_loss | +0.991 | [+0.987, +0.993] |
| D (r) | lo_win | -0.050 | [-0.273, +0.283] |
| D (r) | lo_pooled | +0.442 | [+0.382, +0.517] |
| D (r) | ba_loss | +0.898 | [+0.882, +0.928] |
| D (r) | ba_win | +0.980 | [+0.962, +0.993] |
| D (r) | ba_pooled | +0.975 | [+0.949, +0.990] |
| D (r) | ma_loss | +0.894 | [+0.874, +0.919] |
| D (r) | ma_win | +0.973 | [+0.950, +0.989] |
| D (r) | ma_pooled | +0.969 | [+0.941, +0.986] |
| D (r) | lo_minus_ma_win | -1.022 | [-1.240, -0.691] |
| D (r) | ba_minus_ma_win | +0.008 | [+0.004, +0.012] |
| D (r) | ba_minus_ma_loss | +0.005 | [-0.001, +0.017] |
| D (r) | ba_minus_ma_pooled | +0.006 | [+0.004, +0.008] |
| Z^F (AUROC) | lo_loss | +nan | [+nan, +nan] |
| Z^F (AUROC) | lo_win | +0.500 | [+0.500, +0.500] |
| Z^F (AUROC) | lo_pooled | +0.500 | [+0.500, +0.500] |
| Z^F (AUROC) | ba_loss | +nan | [+nan, +nan] |
| Z^F (AUROC) | ba_win | +1.000 | [+0.999, +1.000] |
| Z^F (AUROC) | ba_pooled | +1.000 | [+1.000, +1.000] |
| Z^F (AUROC) | ma_loss | +nan | [+nan, +nan] |
| Z^F (AUROC) | ma_win | +1.000 | [+0.999, +1.000] |
| Z^F (AUROC) | ma_pooled | +1.000 | [+0.999, +1.000] |
| Z^F (AUROC) | lo_minus_ma_win | -0.500 | [-0.500, -0.499] |
| Z^F (AUROC) | ba_minus_ma_win | +0.000 | [-0.000, +0.000] |
| Z^F (AUROC) | ba_minus_ma_loss | +nan | [+nan, +nan] |
| Z^F (AUROC) | ba_minus_ma_pooled | +0.000 | [-0.000, +0.000] |

### Holdout: reveal (6 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 640 | 0.948 / 0.976 (6) | -0.192 / 0.516 (6) | 0.414 / 0.599 |
| D (r) | balanced | 1280 | 0.783 / 0.865 (6) | 0.780 / 0.919 (6) | 0.820 / 0.937 |
| D (r) | count-matched | 640 | 0.788 / 0.850 (6) | 0.769 / 0.910 (6) | 0.813 / 0.931 |
| Z^F (AUROC) | loss-only | 640 | nan / nan (0) | 0.500 / 0.500 (1) | 0.500 / 0.500 |
| Z^F (AUROC) | balanced | 1280 | nan / nan (0) | 0.429 / 0.500 (1) | 0.457 / 0.500 |
| Z^F (AUROC) | count-matched | 640 | nan / nan (0) | 0.460 / 0.500 (1) | 0.481 / 0.500 |

### Holdout: prediction (8 folds)

| target | training | n_train/fold | losses cat / wf (nf) | wins cat / wf (nf) | pooled cat / wf |
|---|---|---|---|---|---|
| D (r) | loss-only | 672 | 0.982 / 0.986 (8) | -0.076 / -0.124 (8) | 0.437 / 0.433 |
| D (r) | balanced | 1344 | 0.837 / 0.906 (8) | 0.974 / 0.986 (8) | 0.968 / 0.977 |
| D (r) | count-matched | 672 | 0.843 / 0.901 (8) | 0.968 / 0.981 (8) | 0.963 / 0.972 |
| Z^F (AUROC) | loss-only | 672 | nan / nan (0) | 0.500 / 0.500 (8) | 0.500 / 0.500 |
| Z^F (AUROC) | balanced | 1344 | nan / nan (0) | 1.000 / 1.000 (8) | 1.000 / 1.000 |
| Z^F (AUROC) | count-matched | 672 | nan / nan (0) | 1.000 / 1.000 (8) | 1.000 / 1.000 |

## Reveal-template × state baseline for Z^F (training-fold means, reference folds): losses nan / wins 0.929 / pooled 0.965  (nan = single class in that state)

