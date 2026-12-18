# Results and statistical analysis

[Project overview](../../README.md) · [Training guide](../README.md)

## Study design

We trained each task separately on a subject-disjoint split with split seed 42. Training seeds 0 through 4 share the same participants and split. Each run retained the checkpoint with the highest validation Macro-F1, using the first epoch in a tie. Review V2 applies to that same checkpoint. The tables report means of five individual scores. No prediction ensemble is used.

The six tasks draw on two cohorts, and participants can overlap across tasks. The ADNI test comparisons assess held-out subjects within each task. Cross-cohort transfer requires a different experiment.

## 1. Original validation study

Macro-F1 in percent. Each row uses the original training protocol. The final column compares CQ_PAIR + V2 with CAPPM.

| Task | CAPPM | CQ_PAIR | CAPPM + V2 | CQ_PAIR + V2 | Difference (pp) |
|---|---:|---:|---:|---:|---:|
| ANM | 58.29 | 60.44 | 57.88 | **61.03** | +2.74 |
| ANM_early | 54.51 | 56.37 | 53.92 | **56.44** | +1.93 |
| ANM_MMSE | **40.47** | 35.07 | 39.94 | 34.89 | -5.58 |
| ADNI | **35.41** | 34.85 | 35.36 | 34.80 | -0.62 |
| ADNI_early | **34.01** | **34.01** | 33.18 | 33.18 | -0.84 |
| ADNI_MMSE | 37.48 | **40.26** | 37.48 | **40.26** | +2.78 |

On ANM, accuracy rose from 60.00% to 61.64%. Review V2 added 0.59 points of Macro-F1 to CQ_PAIR. The largest validation decrease was on ANM_MMSE, a five-class task. ADNI_MMSE used four classes. The remaining tasks used three.

### ANM communication ablations

| Configuration | Validation Macro-F1 (%) | Full CQ_PAIR minus variant (pp) |
|---|---:|---:|
| Without anchor-relative features | 57.68 | +2.76 |
| MRI to protein only | 58.92 | +1.52 |
| Protein to MRI only | 57.28 | +3.16 |
| Bidirectional CQ_PAIR | **60.44** | 0.00 |

These are separately trained variants before decision review. The no-anchor variant zeros the three relative feature blocks. Each one-way variant disables one received message and retains the network shapes.

## 2. ADNI training adaptation

The augmentation experiment used the same task splits and training budget. For ADNI, the train, validation and test sets contained 56, 11 and 11 participants, respectively (110, 22 and 22 visits). For ADNI_early, they contained 43, 9 and 9 participants, each with one visit.

| Validation Macro-F1 (%) | Augmented CAPPM | Augmented CAPPM + V2 | Augmented CQ_PAIR | Augmented CQ_PAIR + V2 |
|---|---:|---:|---:|---:|
| ADNI | 40.21 | 40.21 | 41.67 | 40.55 |
| ADNI_early | 51.23 | 51.23 | 50.70 | 50.70 |

## 3. Held-out ADNI test results

Macro-F1 is shown as mean +/- population standard deviation across training seeds. Accuracy is the mean over the same seeds. All scores are percentages.

| Configuration | ADNI Macro-F1 | ADNI accuracy | ADNI_early Macro-F1 | ADNI_early accuracy |
|---|---:|---:|---:|---:|
| CAPPM | 22.08 +/- 4.16 | 40.91 | 30.00 +/- 11.17 | 51.11 |
| CAPPM + V2 | 22.73 +/- 5.00 | 41.82 | 29.04 +/- 12.39 | 51.11 |
| CQ_PAIR | 27.30 +/- 11.91 | 43.64 | 34.87 +/- 19.84 | **53.33** |
| CQ_PAIR + V2 | 27.30 +/- 11.91 | 43.64 | 33.91 +/- 20.78 | **53.33** |
| Augmented CAPPM | 47.58 +/- 13.05 | 57.27 | 28.97 +/- 4.44 | 40.00 |
| Augmented CAPPM + V2 | **48.00 +/- 12.33** | **58.18** | 28.97 +/- 4.44 | 40.00 |
| Augmented CQ_PAIR | 46.24 +/- 9.06 | 54.55 | **40.01 +/- 15.89** | **53.33** |
| Augmented CQ_PAIR + V2 | 46.83 +/- 9.35 | 55.45 | **40.01 +/- 15.89** | **53.33** |

The full pipeline was fixed as augmented CQ_PAIR + V2 before testing. The primary comparison holds augmentation constant. The secondary comparison measures the entire pipeline against the original CAPPM baseline.

| Task | Comparator for full pipeline | Macro-F1 difference (pp) | Paired 95% interval (pp) | Positive seeds | Accuracy difference (pp) |
|---|---|---:|---:|---:|---:|
| ADNI | Augmented CAPPM | -0.75 | [-8.16, +8.38] | 4/5 | -1.82 |
| ADNI_early | Augmented CAPPM | +11.04 | [+0.57, +18.85] | 3/5 | +13.33 |
| ADNI | Original CAPPM | +24.75 | [+5.14, +32.58] | 5/5 | +14.55 |
| ADNI_early | Original CAPPM | +10.01 | [-7.55, +21.73] | 2/5 | +2.22 |

**ADNI.** Augmenting CAPPM alone increased Macro-F1 by 25.50 points. The full pipeline fell 0.75 points below that control. Review V2 corrected one prediction across the five augmented CQ_PAIR runs and added 0.59 points on average.

**ADNI_early.** Augmentation alone reduced CAPPM Macro-F1 by 1.03 points. With augmentation held constant, CQ_PAIR added 11.04 points. Review V2 left the predictions unchanged. Against the original baseline, two seeds improved and the interval crossed zero.

### How to interpret the intervals

Each bootstrap draw sampled participants with replacement and kept each participant's visits and all model predictions together. We computed Macro-F1 for each of the five fixed seed models, averaged the scores, then subtracted the paired comparator. The reported limits are the 2.5th and 97.5th percentiles of 5,000 draws (random seed 42). Each draw used the same three class labels, assigning zero F1 for an absent class with no predictions. The intervals describe participant sampling uncertainty conditional on the trained models. With 11 and 9 test participants, estimates are sensitive to individual cases. The five training seeds are repeated runs on the same split.

## Data files

| File | Contents and units |
|---|---|
| [validation.csv](validation.csv) | Original six-task validation summaries. Scores and standard deviations are fractions. |
| [anm_ablation.csv](anm_ablation.csv) | Five ANM validation Macro-F1 scores per ablation, as fractions. |
| [adni_seeds.csv](adni_seeds.csv) | 160 aggregate rows by task, split, configuration and seed. Rates are fractions. Changed, fixed and broken are counts relative to the corresponding unreviewed predictor. |
| [adni_test_deltas_pp.csv](adni_test_deltas_pp.csv) | Eight test contrasts per task. Metric differences and bootstrap bounds are in percentage points. Wins counts strictly positive seed differences. |
| [checkpoint_hashes.csv](checkpoint_hashes.csv) | SHA-256 fingerprints for the 40 trained checkpoints used in the ADNI test run. V2 shares those weights. |

In CSV model names, CQ denotes CQ_PAIR, the aug_ prefix indicates MRI augmentation, and the _V2 suffix indicates label review. Raw AUROC is the macro one-vs-rest ROC area. The raw_aupr column uses macro average precision. Both use unchanged fusion probabilities. All differences use unrounded scores.

Run `python check_results.py` from the parent directory to recompute point differences and seed wins. Bootstrap bounds come from the archived evaluation. Recomputing them requires the original subject grouping and paired predictions, which remain private.
