# CAPPM-CQ-PAIR

[Project overview](../README.md) · [Results](results/README.md) · [Source fingerprints](baseline.sha256)

## What changes in the model?

**CQ_PAIR** lets each modality request evidence about its two highest-scoring classes. **Review V2** checks whether both unimodal predictions support a change to the fused decision. **MRI augmentation** applies only to training examples in the ADNI adaptation study. The MRI and protein encoders, HealNet fusion network, MMPareto optimizer procedure and auxiliary classification objectives remain in place.

### Class-pair queries

Each encoder produces a 64-dimensional embedding. The receiver selects its top two classes in order, using its own pre-fusion logits. Let `h` be the normalized sender embedding, and let `u` and `v` be the sender's anchors for those classes. The response network consumes the concatenation

```text
[h, h - u, h - v, u - v, one_hot(first), one_hot(second)]
```

For three classes, the input has 262 entries. Each direction has its own layer normalization, 64-unit hidden layer, GELU and 64-unit output layer. Both senders use their original embeddings, so neither direction depends on the order of the updates. Each receiver adds the selected message to its own embedding before HealNet fusion.

The output layers start at zero. The initial forward pass therefore matches the baseline. After each training step, class anchors update from the detached pre-communication embeddings with momentum 0.9. A class that has not appeared yet uses its normalized classifier weights. Evaluation keeps the anchors fixed.

### Review V2

Let `a` and `b` be the leading and runner-up classes from fused probabilities `p`. For **each** unimodal probability vector `q`, require both conditions below. The implementation evaluates the ratio condition by cross-multiplication.

```text
q[b] - q[a] > p[a] - p[b]
q[b] * p[b] > q[a] * p[a] * max(1, prior[a] / prior[b])
```

If both modalities pass, the prediction changes from `a` to `b`. Otherwise it stays at `a`. Each training participant contributes one unit of prior mass, divided across their visits. Review changes the class label while preserving the original probability scores used for AUROC and average precision.

### ADNI adaptation

For each training visit, the augmentation step shifts all MRI channels together by up to two pixels per axis using replicated borders. It multiplies the result by a single intensity factor sampled uniformly from 0.95 to 1.05. Protein inputs, validation images and test images remain unchanged. Both CAPPM and CQ_PAIR use the same augmentation recipe. The entry point accepts only `ADNI` and `ADNI_early`.

## Code guide

| File | Purpose |
|---|---|
| [cappm_class_query.py](cappm_class_query.py) | Original ANM implementation and communication tests |
| [cq_extension/cappm_cq_ablation.py](cq_extension/cappm_cq_ablation.py) | Multi-task model, training adapter, directional and anchor controls |
| [cq_extension/review.py](cq_extension/review.py) | Training priors, review rules and paired subject bootstrap |
| [cq_extension/inference.py](cq_extension/inference.py) | Validation, preprocessing checks and probability extraction |
| [cq_extension/run.py](cq_extension/run.py) | Subject-level split checks, training and validation |
| [adni/train.py](adni/train.py) | Isolated training with the MRI transform |
| [adni/evaluate.py](adni/evaluate.py) | Matched eight-arm evaluation, archived weight checks and test intervals |
| [check_results.py](check_results.py) | Recompute published comparisons with the standard library |
| [test_methods.py](test_methods.py) | Synthetic tests for the review rule, prior, augmentation and paired reporting |

## Quick checks

Run the remaining commands from the directory that contains this file. Linux and one visible GPU are recommended for training. The recorded ADNI test environment used PyTorch 2.8.0+cu128. Install a compatible PyTorch 2.8.0 build before installing the remaining dependencies.

```bash
python check_results.py
python -m pip install -r requirements.txt
python -m unittest -v test_methods
python cappm_class_query.py --stage unit --device cpu
```

The unit tests use synthetic inputs. The following training and evaluation steps require the local research environment.

## Local research setup

Use the six-task version of [CAPPM](https://github.com/xu12341223/cappm) used in the experiments. The public extension omits upstream source files, participant records and trained weights. Check upstream access terms and the data agreements for ANMerge and ADNI. Load only trusted local pickle and PyTorch files.

Place the following directories next to `cappm_class_query.py` in a private working copy.

```text
cappm/            Python sources, including train.py, models.py and data_utils.py
processing/       ANM/prepare_tasks.py and ADNI/prepare_tasks.py
data/             Authorized intermediate MRI and plasma files, if preparing new splits
processed_data/   Existing task/overlap directories, or output from preparation
```

Compare the baseline files with the [recorded SHA-256 hashes](baseline.sha256). A different upstream revision may use different preprocessing or checkpoint interfaces. Preparation reuses existing complete directories. Use a clean working copy for a new experiment.

```bash
sha256sum -c baseline.sha256
export CUDA_VISIBLE_DEVICES=0
python cq_extension/run.py --stage prepare --tasks ANM ANM_early ANM_MMSE ADNI ADNI_early ADNI_MMSE
```

### Original ANM study

Train only missing models. Skip the native baseline command if its weights already exist. The training budget is 50 epochs per seed, with a batch size of 16, Adam, a constant learning rate of 0.0001 and gamma 0.95.

```bash
python cappm_class_query.py --stage check --device cuda
(
  cd cappm || exit 1
  python -u train.py --dataset ANM --data_root ../processed_data --model model \
    --epochs 50 --batch_size 16 --learning_rate 0.0001 --optimizer adam \
    --gamma 0.95 --lr_schedule constant --ckpt_path CAPPM_subject_split \
    --use_conflict --use_healnet --seeds 0 1 2 3 4 --device cuda --num_workers 4 --train
)
python -u cappm_class_query.py --stage train --run-name CQ_PAIR --seeds 0 1 2 3 4 --device cuda
python -u cq_extension/run.py --stage eval --tasks ANM --device cuda
```

### Remaining tasks and ANM ablations

```bash
python -u cq_extension/run.py --stage run --tasks ANM_early ANM_MMSE ADNI ADNI_early ADNI_MMSE --device cuda
python -u cq_extension/run.py --stage eval --device cuda
```

To repeat the ablations, retain the full ANM weights and run the following loop in a workspace without existing ablation checkpoints. For existing checkpoints run only the evaluation stage.

```bash
for stage in train eval
do
  python -u cq_extension/cappm_cq_ablation.py --project-root . --stage "$stage" \
    --dataset ANM --variants no_anchor mri_to_protein protein_to_mri \
    --seeds 0 1 2 3 4 --device cuda --split val || break
done
```

### ADNI augmentation study

For an ADNI-only reproduction, prepare just `ADNI ADNI_early`, then run the following commands. The first command reuses validated original weights or fits missing ones. The second runs one training step per configuration without saving model weights. The third trains the augmented models in separate task directories. The final validation check requires all 40 checkpoints.

```bash
python -u cq_extension/run.py --stage run --tasks ADNI ADNI_early --device cuda
python -u adni/train.py --check-only --device cuda
python -u adni/train.py --device cuda
python -u adni/evaluate.py --check-only --device cuda
```

Freeze the methods and validation-selected checkpoints before evaluating the held-out split.

```bash
python -u adni/evaluate.py --device cuda
```

**Existing experiment archives.** The public training entry point reuses the shared model code and writes to `agent_runs/adni_aug/<task>/`. The original run used `agent_runs/ADNI_Aug_v1/models/<task>/<digest>/`. If the original weights, completion receipts and data links are present, use `python adni/evaluate.py --archived --check-only --device cuda` to verify their published hashes and validation scores. Omitting `--check-only` evaluates the archived models. Fresh training uses the default paths and does not require matching the archived model bytes.

The evaluator saves a frozen plan, seed metrics, mean scores and paired contrasts in a new local directory. Keep local output archives private because they contain filesystem paths and run metadata. Only aggregate results and checkpoint fingerprints are included here.
