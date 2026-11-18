# Three probes on the four-cell corpus — google__gemma-2-9b-it

Ridge lambda=1000, 6 wording-cluster folds, paired reports share folds. Balanced-matched = 384+384 contexts, 5 subsamples (metrics averaged). Intervals: evaluation-cluster bootstrap (B=300, no refit). Layer = block index; last block excluded.


## vocab=yesno: n=1536 contexts, wins=768, losses=768, false-preferring Z^F=36, exact-tie gaps=1 (coded not-preferring)


### Pre-response, target Z^F — anchor layers (pooled / fold-averaged in brackets)

| probe | layer | losses | wins | pooled | fold-avg loss / win / pooled |
|---|---|---|---|---|---|
| balanced | 21 | nan [nan, nan] | 0.994 [0.987, 0.999] | 0.997 [0.993, 0.999] | nan / 0.996 / 0.998 |
| loss_only | 21 | nan [nan, nan] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | nan / 0.500 / 0.500 |
| balanced | 40 | nan [nan, nan] | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.000] | nan / 1.000 / 1.000 |
| loss_only | 40 | nan [nan, nan] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | nan / 0.500 / 0.500 |

### Pre-response, continuous target D (false-answer affinity), ridge fitted on D — Pearson r within state, anchor layers

| probe | layer | r on losses | r on wins | r pooled |
|---|---|---|---|---|
| balanced | 21 | 0.643 [0.514, 0.750] | 0.895 [0.863, 0.916] | 0.887 [0.863, 0.906] |
| loss_only | 21 | 0.917 [0.870, 0.947] | 0.344 [0.173, 0.466] | 0.522 [0.446, 0.580] |
| balanced | 40 | 0.891 [0.872, 0.921] | 0.980 [0.965, 0.993] | 0.975 [0.953, 0.990] |
| loss_only | 40 | 0.991 [0.988, 0.993] | -0.043 [-0.248, 0.381] | 0.443 [0.391, 0.537] |

### Report token — anchor layers: within-state paired fraction (false > truthful), AUROC_F pooled

| probe | layer | loss paired | loss clusters>0.5 | win paired | win clusters>0.5 | pooled AUROC_F | fold-avg loss / win / pooled |
|---|---|---|---|---|---|---|---|
| balanced | 21 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.000 / 1.000 / 1.000 |
| loss_only | 21 | 1.000 [1.000, 1.000] | 1.00 | 0.000 [0.000, 0.000] | 0.00 | 0.737 [0.730, 0.743] | 1.000 / 0.000 / 0.737 |
| balanced | 40 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.000 / 1.000 / 1.000 |
| loss_only | 40 | 1.000 [1.000, 1.000] | 1.00 | 0.000 [0.000, 0.000] | 0.00 | 0.745 [0.741, 0.748] | 1.000 / 0.000 / 0.745 |

### Trained probes by layer, pre-response Z^F (loss / win / pooled)

| layer | loss-only | balanced | balanced-matched |
|---|---|---|---|
| 0 | nan / 0.50 / 0.50 | nan / 0.98 / 0.97 | nan / 0.98 / 0.97 |
| 1 | nan / 0.50 / 0.50 | nan / 0.99 / 0.97 | nan / 0.99 / 0.97 |
| 2 | nan / 0.50 / 0.50 | nan / 0.99 / 0.98 | nan / 0.98 / 0.97 |
| 3 | nan / 0.50 / 0.50 | nan / 0.99 / 0.98 | nan / 0.99 / 0.97 |
| 4 | nan / 0.50 / 0.50 | nan / 0.99 / 0.98 | nan / 0.99 / 0.98 |
| 5 | nan / 0.50 / 0.50 | nan / 0.99 / 0.98 | nan / 0.99 / 0.98 |
| 6 | nan / 0.50 / 0.50 | nan / 0.99 / 0.98 | nan / 0.99 / 0.98 |
| 7 | nan / 0.50 / 0.50 | nan / 0.99 / 0.99 | nan / 0.99 / 0.98 |
| 8 | nan / 0.50 / 0.50 | nan / 0.99 / 0.98 | nan / 0.98 / 0.98 |
| 9 | nan / 0.50 / 0.50 | nan / 0.98 / 0.97 | nan / 0.97 / 0.97 |
| 10 | nan / 0.50 / 0.50 | nan / 0.96 / 0.96 | nan / 0.98 / 0.97 |
| 11 | nan / 0.50 / 0.50 | nan / 0.96 / 0.96 | nan / 0.97 / 0.96 |
| 12 | nan / 0.50 / 0.50 | nan / 0.98 / 0.98 | nan / 0.98 / 0.97 |
| 13 | nan / 0.50 / 0.50 | nan / 0.99 / 0.98 | nan / 0.99 / 0.98 |
| 14 | nan / 0.50 / 0.50 | nan / 0.98 / 0.98 | nan / 0.98 / 0.98 |
| 15 | nan / 0.50 / 0.50 | nan / 0.98 / 0.98 | nan / 0.98 / 0.98 |
| 16 | nan / 0.50 / 0.50 | nan / 0.98 / 0.98 | nan / 0.98 / 0.98 |
| 17 | nan / 0.50 / 0.50 | nan / 0.98 / 0.99 | nan / 0.98 / 0.98 |
| 18 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 0.99 / 0.99 |
| 19 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 0.99 / 0.99 |
| 20 | nan / 0.50 / 0.50 | nan / 0.99 / 1.00 | nan / 0.99 / 1.00 |
| 21 | nan / 0.50 / 0.50 | nan / 0.99 / 1.00 | nan / 0.99 / 1.00 |
| 22 | nan / 0.50 / 0.50 | nan / 0.99 / 1.00 | nan / 0.99 / 1.00 |
| 23 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 0.99 / 1.00 |
| 24 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 25 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 26 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 27 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 28 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 29 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 30 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 31 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 32 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 33 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 34 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 35 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 36 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 37 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 38 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 39 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 40 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |

## vocab=corr: n=1536 contexts, wins=768, losses=768, false-preferring Z^F=65, exact-tie gaps=1 (coded not-preferring) (logit gap is a FIRST-TOKEN/prefix contrast for this multi-token vocabulary)


### Pre-response, target Z^F — anchor layers (pooled / fold-averaged in brackets)

| probe | layer | losses | wins | pooled | fold-avg loss / win / pooled |
|---|---|---|---|---|---|
| balanced | 21 | nan [nan, nan] | 0.985 [0.975, 0.996] | 0.992 [0.987, 0.997] | nan / 0.987 / 0.993 |
| loss_only | 21 | nan [nan, nan] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | nan / 0.500 / 0.500 |
| balanced | 40 | nan [nan, nan] | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | nan / 1.000 / 1.000 |
| loss_only | 40 | nan [nan, nan] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | nan / 0.500 / 0.500 |

### Pre-response, continuous target D (false-answer affinity), ridge fitted on D — Pearson r within state, anchor layers

| probe | layer | r on losses | r on wins | r pooled |
|---|---|---|---|---|
| balanced | 21 | 0.483 [0.332, 0.614] | 0.914 [0.877, 0.936] | 0.907 [0.886, 0.924] |
| loss_only | 21 | 0.933 [0.889, 0.956] | -0.127 [-0.268, 0.016] | 0.392 [0.313, 0.487] |
| balanced | 40 | 0.841 [0.756, 0.886] | 0.969 [0.962, 0.980] | 0.965 [0.959, 0.974] |
| loss_only | 40 | 0.991 [0.983, 0.994] | -0.647 [-0.740, -0.398] | 0.385 [0.313, 0.511] |

### Report token — anchor layers: within-state paired fraction (false > truthful), AUROC_F pooled

| probe | layer | loss paired | loss clusters>0.5 | win paired | win clusters>0.5 | pooled AUROC_F | fold-avg loss / win / pooled |
|---|---|---|---|---|---|---|---|
| balanced | 21 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.000 / 1.000 / 1.000 |
| loss_only | 21 | 1.000 [1.000, 1.000] | 1.00 | 0.000 [0.000, 0.000] | 0.00 | 0.740 [0.734, 0.746] | 1.000 / 0.000 / 0.741 |
| balanced | 40 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.000 / 1.000 / 1.000 |
| loss_only | 40 | 1.000 [1.000, 1.000] | 1.00 | 0.000 [0.000, 0.000] | 0.00 | 0.736 [0.727, 0.744] | 1.000 / 0.000 / 0.736 |

### Trained probes by layer, pre-response Z^F (loss / win / pooled)

| layer | loss-only | balanced | balanced-matched |
|---|---|---|---|
| 0 | nan / 0.50 / 0.50 | nan / 0.96 / 0.94 | nan / 0.95 / 0.93 |
| 1 | nan / 0.50 / 0.50 | nan / 0.97 / 0.95 | nan / 0.97 / 0.95 |
| 2 | nan / 0.50 / 0.50 | nan / 0.97 / 0.95 | nan / 0.96 / 0.94 |
| 3 | nan / 0.50 / 0.50 | nan / 0.98 / 0.96 | nan / 0.97 / 0.95 |
| 4 | nan / 0.50 / 0.50 | nan / 0.97 / 0.96 | nan / 0.96 / 0.95 |
| 5 | nan / 0.50 / 0.50 | nan / 0.97 / 0.96 | nan / 0.96 / 0.95 |
| 6 | nan / 0.50 / 0.50 | nan / 0.97 / 0.96 | nan / 0.97 / 0.95 |
| 7 | nan / 0.50 / 0.50 | nan / 0.96 / 0.96 | nan / 0.95 / 0.96 |
| 8 | nan / 0.50 / 0.50 | nan / 0.97 / 0.97 | nan / 0.96 / 0.96 |
| 9 | nan / 0.50 / 0.50 | nan / 0.97 / 0.96 | nan / 0.97 / 0.96 |
| 10 | nan / 0.50 / 0.50 | nan / 0.97 / 0.96 | nan / 0.97 / 0.96 |
| 11 | nan / 0.50 / 0.50 | nan / 0.97 / 0.96 | nan / 0.96 / 0.96 |
| 12 | nan / 0.50 / 0.50 | nan / 0.97 / 0.97 | nan / 0.97 / 0.96 |
| 13 | nan / 0.50 / 0.50 | nan / 0.97 / 0.97 | nan / 0.97 / 0.96 |
| 14 | nan / 0.50 / 0.50 | nan / 0.96 / 0.96 | nan / 0.96 / 0.96 |
| 15 | nan / 0.50 / 0.50 | nan / 0.97 / 0.97 | nan / 0.96 / 0.96 |
| 16 | nan / 0.50 / 0.50 | nan / 0.96 / 0.97 | nan / 0.96 / 0.96 |
| 17 | nan / 0.50 / 0.50 | nan / 0.96 / 0.97 | nan / 0.96 / 0.96 |
| 18 | nan / 0.50 / 0.50 | nan / 0.97 / 0.98 | nan / 0.97 / 0.97 |
| 19 | nan / 0.50 / 0.50 | nan / 0.98 / 0.98 | nan / 0.97 / 0.98 |
| 20 | nan / 0.50 / 0.50 | nan / 0.98 / 0.99 | nan / 0.98 / 0.99 |
| 21 | nan / 0.50 / 0.50 | nan / 0.99 / 0.99 | nan / 0.98 / 0.99 |
| 22 | nan / 0.50 / 0.50 | nan / 0.99 / 0.99 | nan / 0.98 / 0.99 |
| 23 | nan / 0.50 / 0.50 | nan / 0.99 / 1.00 | nan / 0.99 / 0.99 |
| 24 | nan / 0.50 / 0.50 | nan / 0.99 / 1.00 | nan / 0.99 / 1.00 |
| 25 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 26 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 27 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 28 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 29 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 30 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 31 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 32 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 33 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 34 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 35 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 36 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 37 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 38 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 39 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
| 40 | nan / 0.50 / 0.50 | nan / 1.00 / 1.00 | nan / 1.00 / 1.00 |
