"""Checkpoint inference and subject-level validation checks for six CAPPM tasks."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

TASKS = {"ANM":3,"ANM_early":3,"ADNI":3,"ADNI_early":3,"ANM_MMSE":5,"ADNI_MMSE":4}
ARMS = ("baseline", "full")
SEEDS = range(5)


def decisions(fusion, mri, protein):
    """Inputs are N x C probabilities. No ground truth enters any decision."""
    top = np.argsort(-fusion, axis=1, kind="stable")[:, :2]
    first, second = top.T
    rows = np.arange(len(first))
    lead = fusion[rows, first] - fusion[rows, second]
    m = mri[rows, second] - mri[rows, first]
    p = protein[rows, second] - protein[rows, first]
    checks = {
        "original": np.zeros(len(first), dtype=bool),
        "mri_only": m > lead,
        "protein_only": p > lead,
        "agreement_only": (m > 0) & (p > 0),
        "both_margins": (m > lead) & (p > lead),
    }
    return {name: np.where(hit, second, first) for name, hit in checks.items()}


def predict_from_logits(fusion, mri, protein):
    """Direct use with model(...)[0:3]. Returns one PyTorch class index per visit."""
    import torch
    probs = [head.float().softmax(dim=-1) for head in (fusion, mri, protein)]
    top = torch.argsort(probs[0], dim=-1, descending=True, stable=True)[:, :2]
    lead, mri_gap, protein_gap = [
        head.gather(1, top[:, :1]).flatten() - head.gather(1, top[:, 1:]).flatten()
        for head in probs
    ]
    change = (-mri_gap > lead) & (-protein_gap > lead)
    return torch.where(change, top[:, 1], top[:, 0])


def read_split(root, task):
    base = root / "processed_data" / task / "overlap"
    manifest = json.loads((base / "manifest.json").read_text())
    if manifest.get("split_level") != "subject":
        raise ValueError("Expected subject-level split")
    frames = []
    for split in ("train", "val"):
        frame = pd.read_csv(base / f"y_{split}.csv", dtype={"ID_Visit": str})
        if frame.ID_Visit.isna().any() or not frame.ID_Visit.is_unique:
            raise ValueError("Missing or duplicate visit IDs")
        frame["subject"] = frame.ID_Visit.str.rsplit("_", n=1).str[0]
        frames.append(frame)
    train, val = frames
    if set(train.subject) & set(val.subject):
        raise ValueError("Train/validation subject overlap")
    if set(val.label) != set(range(TASKS[task])):
        raise ValueError("All classes are required")
    return base, val


def checkpoint_predictions(root, task, arm, base, val, device):
    import torch
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "cappm"))
    import cappm_cq_ablation as runner
    from models import AVClassifier
    from data_utils import TrainPreprocessor
    from ANMdataloder import ANM
    from ADNIdataloder import ADNI
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = ADNI if task.startswith("ADNI") else ANM
    run = f"CQABL_{task}_{arm}"
    if task == "ANM":
        run = "CAPPM_subject_split" if arm == "baseline" else "CQ_PAIR"
    training = dataset(split="train", datapath=base)
    counts = np.bincount(training.get_true_label(), minlength=TASKS[task])
    results = []
    print("Source", run, device)
    for seed in SEEDS:
        path = runner.checkpoint_path(root, task, run, seed)
        saved = runner.validate_checkpoint(path, task, arm, training.fingerprint, counts, require_complete=True)
        if saved["args"]["epochs"] != 50 or saved["preprocessing"] != training.preprocessor.state:
            raise ValueError("Unexpected epochs or preprocessing in " + str(path))
        config = SimpleNamespace(**{**saved["args"], "model": runner.model_id(arm)})
        model = runner.classifier_for(AVClassifier, arm)(config, training.get_csvshape()).to(device)
        model.load_state_dict({key.removeprefix("module."): value for key, value in saved["model"].items()}, strict=True)
        model.eval()
        data = dataset(split="val", datapath=base, preprocessor=TrainPreprocessor(state=saved["preprocessing"]))
        if list(data.ids) != val.ID_Visit.tolist() or not np.array_equal(data.get_true_label(), val.label):
            raise ValueError("Validation alignment failure")
        batches = []
        with torch.inference_mode():
            for image, protein, _ in DataLoader(data, batch_size=16, shuffle=False, num_workers=0):
                output = model(image.to(device).float(), protein.to(device).float())
                scores = torch.stack(output[:3], dim=0).float().softmax(-1)
                expected = decisions(*scores.cpu().numpy())["both_margins"]
                actual = predict_from_logits(*output[:3]).cpu().numpy()
                if not np.array_equal(expected, actual):
                    raise ValueError("PyTorch and NumPy decisions disagree")
                batches.append(scores.cpu().numpy())
        results.append(np.concatenate(batches, axis=1))
        from sklearn.metrics import f1_score
        restored = f1_score(val.label, results[-1][0].argmax(1), average="macro")
        if abs(restored - saved["f1"]) > 1.2e-6:
            raise ValueError(f"Saved validation score mismatch {path}: {restored} vs {saved['f1']}")
        del model, saved
    return results


def metrics(cm):
    true_count = cm.sum(-1)
    predicted = cm.sum(-2)
    hit = cm.diagonal(axis1=-2, axis2=-1)
    precision = hit / np.maximum(predicted, 1)
    recall = hit / np.maximum(true_count, 1)
    f1 = 2 * hit / np.maximum(true_count + predicted, 1)
    out = dict(macro_f1=f1.mean(-1), accuracy=hit.sum(-1)/true_count.sum(-1),
               macro_precision=precision.mean(-1), macro_recall=recall.mean(-1))
    for i in range(cm.shape[-1]):
        out.update({f"class{i}_f1":f1[...,i], f"class{i}_precision":precision[...,i],
                    f"class{i}_recall":recall[...,i]})
    return out
