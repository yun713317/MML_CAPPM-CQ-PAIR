"""Verify the published summaries with Python's standard library, without training."""

import csv
import math
from pathlib import Path
from statistics import mean, pstdev

DATA = Path(__file__).resolve().parent / "results"
TASKS = ("ANM", "ANM_early", "ANM_MMSE", "ADNI", "ADNI_early", "ADNI_MMSE")
ARMS = ("CAPPM", "CQ_PAIR", "CAPPM+V2", "CQ_PAIR+V2")
FOCUS = ("ADNI", "ADNI_early")
MODELS = tuple(
    prefix + name + post
    for prefix in ("", "aug_")
    for name in ("CAPPM", "CQ")
    for post in ("", "_V2")
)
SEEDS = range(5)
METRICS = (
    "macro_f1",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "raw_auroc",
    "raw_aupr",
)


def read(name, keys):
    table = {}
    with (DATA / name).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            index = tuple(row[k] for k in keys)
            if index in table:
                raise ValueError(f"Duplicate {name} record {index}")
            table[index] = row
    return table


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, description, tol=1e-7):
    require(
        math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tol),
        f"{description}: {actual} vs {expected}",
    )


def main():
    val = read("validation.csv", ["task", "method"])
    require(
        set(val) == {(t, a) for t in TASKS for a in ARMS},
        "Incomplete validation design",
    )
    print("Original validation, mean Macro-F1 (%) across five training seeds")
    print(f"{'Task':14}", *(f"{x:>12}" for x in ARMS), "  Full - base (pp)")
    for task in TASKS:
        for arm in ARMS:
            row = val[task, arm]
            require(
                int(row["n_seeds"]) == 5
                and all(0 <= float(row[k]) <= 1 for k in METRICS),
                f"Bad rates for {task} {arm}",
            )
        f = [100 * float(val[task, a]["macro_f1"]) for a in ARMS]
        print(f"{task:14}", *(f"{v:12.2f}" for v in f), f"{f[-1] - f[0]:+13.2f}")
    abl = read("anm_ablation.csv", ["seed"])
    require(set(abl) == {(str(i),) for i in SEEDS}, "Incomplete ANM ablation")
    print("\nANM validation, Macro-F1 (%)")
    for variant in ["no_anchor", "mri_to_protein", "protein_to_mri", "full"]:
        x = mean(float(row[variant]) for row in abl.values())
        if variant == "full":
            close(x, val["ANM", "CQ_PAIR"]["macro_f1"], "ANM CQ_PAIR", 1e-6)
        print(f"{variant:20} {100 * x:6.2f}")
    rows = read("adni_seeds.csv", ["task", "split", "model", "seed"])
    require(
        set(rows)
        == {
            (t, s, m, str(i))
            for t in FOCUS
            for s in ("val", "test")
            for m in MODELS
            for i in SEEDS
        },
        "Incomplete ADNI design",
    )
    for (t, s, m, i), r in rows.items():
        require(all(0 <= float(r[k]) <= 1 for k in METRICS), "Invalid rate")
        close(
            r["macro_f1"],
            mean(float(r[f"class{j}_f1"]) for j in range(3)),
            f"Class F1 {t}/{s}/{m}/{i}",
        )
        if m.endswith("_V2"):
            raw = rows[t, s, m[:-3], i]
            for k in ("raw_auroc", "raw_aupr"):
                close(raw[k], r[k], k)
            n = 22 if t == "ADNI" else 9
            close(
                n * (float(r["accuracy"]) - float(raw["accuracy"])),
                int(r["fixed"]) - int(r["broken"]),
                "Review counts",
            )

    def seq(t, s, m, k):
        return [float(rows[t, s, m, str(i)][k]) for i in SEEDS]

    for t in FOCUS:
        for m, a in zip(("CAPPM", "CQ", "CAPPM_V2", "CQ_V2"), ARMS):
            for k in METRICS:
                close(mean(seq(t, "val", m, k)), val[t, a][k], f"{t}/{m}/{k}", 2e-6)
        print(f"\n{t} held-out test (%), population SD over seeds")
        print("Model              Macro-F1      SD     Acc    AUROC      AP")
        for m in MODELS:
            f = seq(t, "test", m, "macro_f1")
            print(
                f"{m:18} {100 * mean(f):7.2f} {100 * pstdev(f):7.2f}",
                *(
                    f"{100 * mean(seq(t, 'test', m, k)):7.2f}"
                    for k in ("accuracy", "raw_auroc", "raw_aupr")
                ),
            )
    delta = read("adni_test_deltas_pp.csv", ["task", "contrast"])
    require(len(delta) == 16, "Expected eight test contrasts per task")
    print(
        "\nTest contrasts, percentage points. Intervals are from the original subject bootstrap."
    )
    for (t, label), r in delta.items():
        a, b = label.split(" minus ")
        for k in METRICS:
            d = [
                100 * (x - y)
                for x, y in zip(seq(t, "test", a, k), seq(t, "test", b, k))
            ]
            close(mean(d), r[k], f"{t}/{label}/{k}")
            if k == "macro_f1":
                require(
                    sum(x > 1e-8 for x in d) == int(r["wins"]), "Incorrect win count"
                )
        if a == "aug_CQ_V2" and b in ("CAPPM", "aug_CAPPM", "aug_CQ"):
            print(
                f"{t:12} {label:30} F1 {float(r['macro_f1']):+6.2f}   Acc {float(r['accuracy']):+6.2f}   F1 95% CI [{float(r['f1_boot_low_pp']):+.2f}, {float(r['f1_boot_high_pp']):+.2f}]"
            )
    print(
        "\nVerified 24 original validation summaries, 160 ADNI seed rows and 16 paired test contrasts."
    )


if __name__ == "__main__":
    main()
