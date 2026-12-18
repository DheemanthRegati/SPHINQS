# Metrics — `saprot_weighted_cnn_fixedcfg_natural`

Chosen model: SaProt CNN, cluster-pure (`natural`) split, decision threshold 0.5.

## Held-out test fold (in-distribution)

n = 9214 | positives = 227 | negatives = 8987 | prevalence = 0.0246

### Threshold-free

| metric | value | baseline |
|---|---|---|
| AUPRC | **0.3205** | 0.0246 (= prevalence) |
| ROC-AUC | **0.8786** | 0.5000 |
| Brier (raw scores) | 0.09314 | 0.02403 |
| AUPRC 95% CI (cluster bootstrap) | [0.2308, 0.4165] | |
| ROC-AUC 95% CI (cluster bootstrap) | [0.8400, 0.9135] | |

### At threshold

| threshold | accuracy | bal-acc | precision | recall | F1 | MCC | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| **0.5** (used) | 0.8726 | 0.7822 | 0.1239 | 0.6872 | 0.2100 | +0.2548 | 156 | 1103 | 71 | 7884 |
| 0.9084 (val, max MCC) | 0.9622 | 0.7123 | 0.3138 | 0.4493 | 0.3696 | +0.3567 | 102 | 223 | 125 | 8764 |

### Within-family (pairwise benchmark)

"Which of these two same-family proteins swaps?" Chance is exactly 0.500.

| pair set | n pairs | micro | macro |
|---|---|---|---|
| all test pairs | 1982 | 0.4162 | **0.5898** |
| near-isogenic masked | 1921 | 0.4092 | **0.5943** |
| chance | | 0.5000 | 0.5000 |

## Out-of-distribution set (`ood_eval`)

n = 208 | positives = 154 | negatives = 54 | prevalence = 0.7404

### Threshold-free

| metric | value | baseline |
|---|---|---|
| AUPRC | **0.7682** | 0.7404 (= prevalence) |
| ROC-AUC | **0.5158** | 0.5000 |
| Brier (raw scores) | 0.37596 | 0.19222 |

### At threshold

| threshold | accuracy | bal-acc | precision | recall | F1 | MCC | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| **0.5** (used) | 0.5240 | 0.5222 | 0.7570 | 0.5260 | 0.6207 | +0.0390 | 81 | 26 | 73 | 28 |

> **AUPRC here is not comparable to the test fold.** Its baseline is the
> prevalence: 0.7404 on OOD against 0.0246 in-distribution, so a coin flip
> "scores" 0.7404. Only ROC-AUC and balanced accuracy share a 0.500 chance
> value in both settings.
>
> A length-only baseline reaches ROC-AUC 0.620 on this set, beating the model.
> The set's length-label relationship is inverted relative to training, and
> every model tested against it lands at or below chance. That is a fact about
> the benchmark, not about the model; it needs rebuilding with length-matched
> strata before any number on it reads as generalisation.
