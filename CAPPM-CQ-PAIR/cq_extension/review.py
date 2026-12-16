"""Frozen V2, component controls, per-class diagnostic counts and paired subject bootstrap."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import inference as v1

def training_prior(base):
    """One vote per subject, split evenly among that subject's training visits."""
    train = pd.read_csv(base / "y_train.csv", dtype={"ID_Visit": str})
    if set(train.label.unique()) != set(range(train.label.nunique())):
        raise ValueError("Training split must contain consecutive labels")
    subject = train.ID_Visit.str.rsplit("_", n=1).str[0]
    if (subject == train.ID_Visit).any() or subject.isna().any():
        raise ValueError("Expected a subject and a visit code in every ID")
    weight = 1.0 / subject.map(subject.value_counts())
    counts = np.bincount(train.label.to_numpy(int), weights=weight, minlength=train.label.nunique())
    if not np.isclose(counts.sum(), subject.nunique()):
        raise ValueError("Subject weighting failed")
    return counts / counts.sum()


def decision_rules(fusion, mri, protein, prior):
    """N x C probabilities from a single model. Only training frequencies enter."""
    prior = np.asarray(prior, dtype=float)
    if prior.shape != (fusion.shape[1],) or not np.isfinite(prior).all() or (prior <= 0).any():
        raise ValueError("Provide positive training class frequencies")
    raw = v1.decisions(fusion, mri, protein)
    first = raw["original"]
    second = np.argsort(-fusion, axis=1, kind="stable")[:, 1]
    rows = np.arange(len(first))
    proposed = raw["both_margins"] != first
    # Require min(m_b/m_a, p_b/p_a) > f_a/f_b * max(1, prior_a/prior_b).
    # Use cross-products so a near-zero probability never causes division by zero.
    penalty = np.maximum(1.0, prior[first] / prior[second])
    ratio_ok = proposed.copy()
    robust = proposed.copy()
    for head in (mri, protein):
        support = head[rows, second].astype(float) * fusion[rows, second]
        opposition = head[rows, first].astype(float) * fusion[rows, first]
        ratio_ok &= support > opposition
        robust &= support > opposition * penalty
    return {
        "mri_only": raw["mri_only"],
        "protein_only": raw["protein_only"],
        "agreement_only": raw["agreement_only"],
        "original": first,
        "v1": raw["both_margins"],
        "ratio_only": np.where(ratio_ok, second, first),
        "v2": np.where(robust, second, first),
    }


def predict_from_logits(fusion, mri, protein, prior):
    """Use the three logits returned by model(... )[:3] and the saved training prior."""
    import torch
    probabilities = [x.detach().float().softmax(-1).cpu().numpy() for x in (fusion, mri, protein)]
    decision = decision_rules(*probabilities, prior)["v2"]
    return torch.as_tensor(decision, device=fusion.device, dtype=torch.long)


def review_task(root, task, device, dest):
    base, val = v1.read_split(root, task)
    prior = training_prior(base)
    c = v1.TASKS[task]
    diagnostic = []
    y = val.label.to_numpy(int)
    subjects, group = np.unique(val.subject, return_inverse=True)
    n = len(subjects)
    print(task, "training prior", prior.round(5), "validation visits", len(y), "subjects", n)
    rows, events, grouped = [], [], {}
    for arm in v1.ARMS:
        heads = v1.checkpoint_predictions(root, task, arm, base, val, device)
        if len(heads) != 5:
            raise ValueError("Expected five seeds")
        for seed, scores in enumerate(heads):
            if scores.shape != (3, len(y), c) or not np.isfinite(scores).all():
                raise ValueError("Unexpected probability block")
            pred = decision_rules(*scores, prior)
            old = pred["original"]
            # AUROC/AUPR use the same score matrix under every hard decision rule.
            auc = roc_auc_score(np.eye(c)[y], scores[0], average="macro")
            ap = average_precision_score(np.eye(c)[y], scores[0], average="macro")
            for rule, answer in pred.items():
                cm = np.zeros((n, c*c), dtype=int)
                np.add.at(cm, (group, c*y + answer), 1)
                grouped.setdefault((arm, rule), []).append(cm)
                result = {k:float(v) for k,v in v1.metrics(cm.sum(0).reshape(c, c)).items()}
                rows.append(dict(task=task, arm=arm, seed=seed, rule=rule, **result,
                                 raw_auroc=auc, raw_aupr=ap, changed=int((old != answer).sum()),
                                 fixed=int(((old != y) & (answer == y)).sum()),
                                 broken=int(((old == y) & (answer != y)).sum())))
            second = np.argsort(-scores[0], axis=1, kind="stable")[:, 1]
            row = np.arange(len(y))
            for k in range(c):
                mask = y == k
                wrong = mask & (old != y)
                possible = wrong & (second == y)
                both = possible & (pred["agreement_only"] != old)
                diagnostic.append(dict(task=task, arm=arm, seed=seed, true_class=k,
                    support=mask.sum(), wrong=wrong.sum(), outside_top2=(wrong & ~possible).sum(),
                    recoverable_top2=possible.sum(), both_prefer_true=both.sum(),
                    fixed_v1=(possible & (pred["v1"] == y)).sum(),
                    fixed_ratio=(possible & (pred["ratio_only"] == y)).sum(),
                    fixed_v2=(possible & (pred["v2"] == y)).sum(),
                    broken_v2=(mask & (old==y) & (pred["v2"] != y)).sum(),
                    wrong_to_wrong_v2=(wrong & (pred["v2"] != y) & (pred["v2"] != old)).sum()))
            for idx in np.flatnonzero(old != pred["v1"]):
                candidate = pred["v1"][idx]
                outcome = "fixed" if candidate == y[idx] else ("broken" if old[idx] == y[idx] else "wrong_to_wrong")
                events.append(dict(arm=arm, before=int(old[idx]), candidate=int(candidate), outcome=outcome,
                                   retained=int(pred["v2"][idx] != old[idx])))
    diag = pd.DataFrame(diagnostic)
    diag.to_csv(dest / f"{task}_opportunity_seeds.csv", index=False)
    totals = diag.drop(columns=["seed","task"]).groupby(["arm","true_class"]).sum()
    totals.to_csv(dest / f"{task}_opportunity.csv")
    print("Counts over seeds and visits (not independent patients)")
    print(totals.to_string())
    scores = pd.DataFrame(rows)
    scores["wrong_to_wrong"] = scores["changed"] - scores["fixed"] - scores["broken"]
    cols = list(v1.metrics(np.eye(c)))
    stats = scores.groupby(["arm", "rule"])[cols + ["raw_auroc", "raw_aupr"]].mean()
    counts = scores.groupby(["arm", "rule"])[["changed", "fixed", "broken", "wrong_to_wrong"]].sum()
    means = stats.join(counts).reset_index()
    scores.to_csv(dest / f"{task}_seeds.csv", index=False)
    means.to_csv(dest / f"{task}_means.csv", index=False)
    keys = ["arm", "before", "candidate", "outcome", "retained"]
    transitions = pd.DataFrame(events, columns=keys).groupby(keys).size().reset_index(name="count")
    transitions.to_csv(dest / f"{task}_transitions.csv", index=False)
    # One draw contains all visits and all five seed predictions of the same subjects.
    draws = np.random.default_rng(42).multinomial(n, np.ones(n)/n, size=5000)
    boot = {}
    paired = {}
    for key, matrices in grouped.items():
        if key[1] not in ("original", "v1", "ratio_only", "v2"):
            continue
        replicate = [(draws @ cm).reshape(-1, c, c) for cm in matrices]
        boot[key] = v1.metrics(np.stack(replicate))["macro_f1"].mean(0)
        paired[key] = scores[(scores.arm == key[0]) & (scores.rule == key[1])].set_index("seed")[cols].sort_index()
    contrasts = {
        "CQ_v2_minus_CAPPM_v2": {("full","v2"):1, ("baseline","v2"):-1},
        "CQ_v2_minus_CQ_ratio": {("full","v2"):1, ("full","ratio_only"):-1},
        "CQ_v2_minus_CQ": {("full","v2"):1, ("full","original"):-1},
        "CQ_v2_minus_CQ_v1": {("full","v2"):1, ("full","v1"):-1},
        "CAPPM_v2_minus_CAPPM": {("baseline","v2"):1, ("baseline","original"):-1},
        "CQ_v2_minus_CAPPM": {("full","v2"):1, ("baseline","original"):-1},
        "interaction": {("full","v2"):1, ("full","original"):-1,
                        ("baseline","v2"):-1, ("baseline","original"):1},
    }
    changes, by_seed = [], []
    for name, terms in contrasts.items():
        delta = sum(sign * paired[key] for key, sign in terms.items())
        by_seed.append(delta.assign(contrast=name).reset_index())
        dist = sum(sign * boot[key] for key, sign in terms.items())
        low, high = np.quantile(dist, [.025, .975])
        changes.append(dict(task=task, contrast=name, **delta.mean().to_dict(),
                            positive_seeds=int((delta.macro_f1 > 1e-10).sum()),
                            negative_seeds=int((delta.macro_f1 < -1e-10).sum()),
                            f1_boot_low=low, f1_boot_high=high))
    summary = pd.DataFrame(changes)
    summary.to_csv(dest / f"{task}_contrasts.csv", index=False)
    pd.concat(by_seed).to_csv(dest / f"{task}_paired_seeds.csv", index=False)
    print(means[["arm","rule","macro_f1","accuracy","class1_f1","class1_recall","class0_f1","class2_f1",
                 "changed","fixed","broken"]].to_string(index=False))
    print(summary[["contrast","macro_f1","accuracy","class1_f1","positive_seeds","negative_seeds",
                   "f1_boot_low","f1_boot_high"]].to_string(index=False))
    return dict(training_prior=prior.tolist(), visits=len(val), subjects=n), summary


