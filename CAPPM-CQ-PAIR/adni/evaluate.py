"""Frozen ADNI augmentation controls: validation integrity then independent test.
Run from the extension root. No training or checkpoint writes. Only trusted local checkpoints.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

EXPECTED = {
    "ADNI": "f3ee3db874ecf4bf4a95c68808ec711800986700b3f536a7c5f6cc72f3123599",
    "ADNI_early": "3b85a78f11c7d14a326ae629cb4e246dd70ac598128bedb00bc6e7edd5d45413",
}
ARMS = {"baseline": "CAPPM", "full": "CQ"}
SEEDS = range(5)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def result_rows(task, prefix, arm, split, y, heads, prior, inf, review):
    if len(heads) != 5:
        raise ValueError("Expected 5 distinct seed predictions")
    rows, preds = [], {}
    for seed, scores in zip(SEEDS, heads):
        if scores.shape != (3, len(y), 3) or not np.isfinite(scores).all():
            raise ValueError("Invalid probability shape or values")
        rules = review.decision_rules(*scores, prior)
        present = len(np.unique(y)) == 3
        for key, suffix in [("original", ""), ("v2", "_V2")]:
            model = prefix + ARMS[arm] + suffix
            pred = rules[key]
            cm = confusion_matrix(y, pred, labels=[0, 1, 2])
            rows.append(
                dict(
                    task=task,
                    split=split,
                    model=model,
                    seed=seed,
                    **inf.metrics(cm),
                    raw_auroc=roc_auc_score(np.eye(3)[y], scores[0], average="macro")
                    if present
                    else np.nan,
                    raw_aupr=average_precision_score(
                        np.eye(3)[y], scores[0], average="macro"
                    )
                    if present
                    else np.nan,
                    changed=int((pred != rules["original"]).sum()),
                    fixed=int(((rules["original"] != y) & (pred == y)).sum()),
                    broken=int(((rules["original"] == y) & (pred != y)).sum()),
                    cm=json.dumps(cm.tolist()),
                )
            )
            preds.setdefault(model, []).append(pred)
    return rows, preds


def summarize(task, rows, predictions, y, subjects, out, inf):
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f"{task}_seeds.csv", index=False)
    cols = list(inf.metrics(np.eye(3))) + ["raw_auroc", "raw_aupr"]
    avg = frame.groupby(["split", "model"])[cols].mean() * 100
    avg["f1_std"] = frame.groupby(["split", "model"]).macro_f1.std(ddof=0) * 100
    avg.to_csv(out / f"{task}_means_percent.csv")
    test = frame[frame.split == "test"].set_index(["model", "seed"]).sort_index()
    n = len(np.unique(subjects))
    _, groups = np.unique(subjects, return_inverse=True)
    draws = np.random.default_rng(42).multinomial(n, np.ones(n) / n, size=5000)
    boot = {}
    for model, preds in predictions.items():
        vals = []
        for pred in preds:
            cm = np.zeros((n, 9), dtype=int)
            np.add.at(cm, (groups, 3 * y + pred), 1)
            vals.append(inf.metrics((draws @ cm).reshape(-1, 3, 3))["macro_f1"])
        boot[model] = np.mean(vals, axis=0)
    pairs = [
        ("aug_CQ_V2", "aug_CAPPM"),
        ("aug_CQ", "aug_CAPPM"),
        ("aug_CQ_V2", "aug_CQ"),
        ("aug_CAPPM_V2", "aug_CAPPM"),
        ("aug_CQ_V2", "CAPPM"),
        ("aug_CAPPM", "CAPPM"),
        ("aug_CQ", "CAPPM"),
        ("aug_CQ_V2", "CQ_V2"),
    ]
    deltas = []
    for a, b in pairs:
        if a not in boot or b not in boot:
            continue
        z = (test.loc[a, cols] - test.loc[b, cols]) * 100
        low, high = np.quantile(boot[a] - boot[b], [0.025, 0.975]) * 100
        deltas.append(
            dict(
                task=task,
                contrast=a + " minus " + b,
                **z.mean().to_dict(),
                wins=int((z.macro_f1 > 1e-8).sum()),
                f1_boot_low_pp=low,
                f1_boot_high_pp=high,
            )
        )
    d = pd.DataFrame(deltas)
    d.to_csv(out / f"{task}_test_deltas_pp.csv", index=False)
    print(task, "TEST MEANS (%)", avg.loc["test"].round(2).to_string(), sep="\n")
    print(task, "TEST DELTAS (pp)", d.round(2).to_string(index=False), sep="\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Validate checkpoints without evaluating test data",
    )
    p.add_argument(
        "--archived",
        action="store_true",
        help="Use the historical ADNI_Aug_v1 folders and check all 40 published hashes.",
    )
    a = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    code = root / "cq_extension"
    sys.path[:0] = [str(code), str(root / "cappm")]
    import cappm_cq_ablation as runner
    import inference as inf
    import review
    import run as audit_runner
    import torch
    from ADNIdataloder import ADNI
    from data_utils import TrainPreprocessor
    from models import AVClassifier
    from torch.utils.data import DataLoader

    home = root / "agent_runs" / ("ADNI_Aug_v1" if a.archived else "adni_aug")
    hashes = {}
    if a.archived:
        table = pd.read_csv(root / "results" / "checkpoint_hashes.csv")
        hashes = {(v.task, v.model, v.seed): v.sha256 for v in table.itertuples()}
        if len(hashes) != 40:
            raise ValueError("All 40 archived hashes are required")
    if not home.is_dir():
        raise FileNotFoundError(f"Missing training folder: {home}")
    lock = (home / ("run.lock" if a.archived else "train.lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    out = home / (
        ("check_" if a.check_only else "test_")
        + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    out.mkdir()
    records = {}
    all_test = []

    # Freeze all checkpoint sources and validate against the original validation
    # scores before reading any test features/labels.
    def load(task, training, path, arm):
        counts = np.bincount(training.get_true_label(), minlength=3)
        saved = runner.validate_checkpoint(
            path, task, arm, training.fingerprint, counts, True
        )
        if (
            saved["args"]["epochs"] != 50
            or saved["preprocessing"] != training.preprocessor.state
        ):
            raise ValueError("Training contract mismatch: " + str(path))
        config = SimpleNamespace(**{**saved["args"], "model": runner.model_id(arm)})
        model = runner.classifier_for(AVClassifier, arm)(
            config, training.get_csvshape()
        ).to(a.device)
        model.load_state_dict(
            {k.removeprefix("module."): v for k, v in saved["model"].items()},
            strict=True,
        )
        model.eval()
        return model, saved

    def scores_for(base, model, saved, split, frame):
        data = ADNI(
            split=split,
            datapath=base,
            preprocessor=TrainPreprocessor(state=saved["preprocessing"]),
        )
        if list(data.ids) != frame.ID_Visit.tolist() or not np.array_equal(
            data.get_true_label(), frame.label
        ):
            raise ValueError(split + " alignment error")
        chunks = []
        with torch.inference_mode():
            for mri, protein, _ in DataLoader(
                data, batch_size=16, shuffle=False, num_workers=0
            ):
                logits = model(mri.to(a.device).float(), protein.to(a.device).float())
                chunks.append(
                    torch.stack(logits[:3], dim=0).float().softmax(-1).cpu().numpy()
                )
        return np.concatenate(chunks, axis=1)

    planned = {}
    for task, h_expected in EXPECTED.items():
        info = audit_runner.audit(root, task)
        base, val = inf.read_split(root, task)

        work = home / "models" / task / h_expected[:16] if a.archived else home / task
        if (work / "processed_data").resolve() != (root / "processed_data").resolve():
            raise ValueError("Augmentation data link differs")
        training = ADNI(split="train", datapath=base)
        prior = review.training_prior(base)
        val_y = val.label.to_numpy(int)
        task_paths = {}
        validation_rows = []
        for prefix, folder in [("aug_", work), ("", root)]:
            task_paths[prefix] = {}
            for arm in ARMS:
                paths = []
                preds = []
                for seed in SEEDS:
                    path = runner.checkpoint_path(
                        folder, task, f"CQABL_{task}_{arm}", seed
                    )
                    sha = digest(path)
                    if a.archived and sha != hashes[task, prefix + ARMS[arm], seed]:
                        raise ValueError(f"Unexpected archived checkpoint: {path}")
                    model, saved = load(task, training, path, arm)
                    scores = scores_for(base, model, saved, "val", val)
                    cm = confusion_matrix(val_y, scores[0].argmax(1), labels=[0, 1, 2])
                    if not np.isclose(
                        inf.metrics(cm)["macro_f1"], saved["f1"], atol=1.2e-6, rtol=0
                    ):
                        raise ValueError("Validation score mismatch: " + str(path))
                    preds.append(scores)
                    paths.append(dict(path=str(path), sha256=sha, seed=seed))
                    del model, saved
                rows, _ = result_rows(
                    task, prefix, arm, "val", val_y, preds, prior, inf, review
                )
                task_paths[prefix][arm] = paths
                validation_rows.extend(rows)
        planned[task] = (task_paths, validation_rows)
        records[task] = dict(
            audit=info, paths=task_paths, prior=prior.tolist(), archived=a.archived
        )
    (out / "frozen_plan.json").write_text(
        json.dumps(
            dict(
                records=records,
                device=a.device,
                torch=torch.__version__,
                split="test",
                primary="aug_CQ_V2 vs aug_CAPPM",
                secondary="aug_CQ_V2 vs CAPPM",
                seeds=list(SEEDS),
                selection="frozen five validation-selected checkpoints; never select on test",
                bootstrap="5000 paired subject draws conditional on five trained seeds",
            ),
            indent=2,
        )
    )
    if a.check_only:
        print("CHECK COMPLETE. No test evaluation.", out)
        return
    print(
        "Validated all included arms. Testing frozen checkpoints, no training.",
        flush=True,
    )
    for task, (task_paths, rows) in planned.items():
        base = root / "processed_data" / task / "overlap"
        training = ADNI(split="train", datapath=base)
        prior = review.training_prior(base)
        frame = pd.read_csv(base / "y_test.csv", dtype={"ID_Visit": str})
        y = frame.label.to_numpy(int)
        if not frame.label.isin([0, 1, 2]).all():
            raise ValueError("Invalid labels")
        if len(y) == 0:
            raise ValueError("Invalid test labels")
        subjects = frame.ID_Visit.str.rsplit("_", n=1).str[0].to_numpy()
        print(
            task,
            "test visits",
            len(y),
            "subjects",
            len(set(subjects)),
            "class counts",
            np.bincount(y, minlength=3),
        )
        records[task]["test"] = dict(
            visits=len(y),
            subjects=len(set(subjects)),
            class_counts=np.bincount(y, minlength=3).tolist(),
        )
        preds = {}
        for prefix, arms in task_paths.items():
            for arm, paths in arms.items():
                heads = []
                for entry in paths:
                    path = Path(entry["path"])
                    if digest(path) != entry["sha256"]:
                        raise ValueError("Checkpoint changed")
                    model, saved = load(task, training, path, arm)
                    heads.append(scores_for(base, model, saved, "test", frame))
                    del model, saved
                r, pr = result_rows(
                    task, prefix, arm, "test", y, heads, prior, inf, review
                )
                rows.extend(r)
                preds.update(pr)
        summarize(task, rows, preds, y, subjects, out, inf)
        all_test.extend([row for row in rows if row["split"] == "test"])
    pd.DataFrame(all_test).to_csv(out / "all_test_seeds.csv", index=False)
    (out / "test_info.json").write_text(json.dumps(records, indent=2))
    with zipfile.ZipFile(str(out) + ".zip", "x", zipfile.ZIP_DEFLATED) as z:
        for f in out.iterdir():
            if f.is_file():
                z.write(f, f.name)
    print("TEST COMPLETE — NO TRAINING; ORIGINAL FILES PRESERVED")
    print("SUMMARY", str(out) + ".zip")


if __name__ == "__main__":
    main()
