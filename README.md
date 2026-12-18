# MRI and plasma protein classification with CAPPM

This repository studies how brain MRI and plasma protein classifiers can exchange evidence before fusion and review close decisions after fusion. It extends [CAPPM](https://github.com/xu12341223/cappm) with **class-pair queries (CQ_PAIR)** and **Review V2**. The model retains HealNet for fusion. A separate study evaluates mild MRI augmentation on two ADNI tasks.

[Methods and training guide](CAPPM-CQ-PAIR/README.md) · [Results and statistical analysis](CAPPM-CQ-PAIR/results/README.md) · [ADNI evaluation code](CAPPM-CQ-PAIR/adni/evaluate.py)

## Held-out ADNI results

Each entry is the mean of five separately evaluated models. The full pipeline uses training-time MRI augmentation, CQ_PAIR and Review V2. The two comparisons answer different questions.

| Task | Original CAPPM | Augmented CAPPM | Full pipeline | Full vs. original | Full vs. augmented |
|:--|--:|--:|--:|--:|--:|
| ADNI | 22.08% | 47.58% | **46.83%** | +24.75 pp | -0.75 pp |
| ADNI_early | 30.00% | 28.97% | **40.01%** | +10.01 pp | +11.04 pp |

Scores are visit-level Macro-F1. Differences use unrounded means and are expressed in percentage points (pp). ADNI included 22 test visits from 11 people. ADNI_early included 9 test visits from 9 people.

On ADNI, augmentation alone accounted for the improvement over the original baseline. On ADNI_early, adding class-pair queries to the augmented baseline improved Macro-F1 by 11.04 points. Review V2 made no further changes on that task. The small test groups make estimates sensitive to individual participants. [See all eight configurations, paired intervals and validation results.](CAPPM-CQ-PAIR/results/README.md)

## Inspect the results

Run this command from the repository root with Python 3.10 or newer. It uses only the standard library and needs no patient data or GPU.

```bash
python CAPPM-CQ-PAIR/check_results.py
```

## Method

```mermaid
flowchart LR
    M[Brain MRI] --> I[MRI encoder]
    P[Plasma proteins] --> B[Protein encoder]
    I --> Q[Bidirectional class-pair queries]
    B --> Q
    Q --> H[HealNet fusion]
    H --> R[Review V2]
    I -. MRI probabilities .-> R
    B -. Protein probabilities .-> R
    T[Training class prior] -.-> R
    R --> Y[Predicted class]
```

The [six-task validation study](CAPPM-CQ-PAIR/results/validation.csv) covers ANMerge and ADNI. Each task uses its own training split. The [ADNI study](CAPPM-CQ-PAIR/results/adni_seeds.csv) adds matched augmentation controls and held-out testing. The repository contains the extension code, summary metrics and checkpoint fingerprints. Training requires an authorized local copy of the compatible CAPPM sources and cohort data.
