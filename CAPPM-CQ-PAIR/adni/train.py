"""Run the matched MRI augmentation controls without modifying the baseline."""

import argparse
import fcntl
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("ADNI", "ADNI_early")
INJECT = """        # ADNI_AUG_V1: training-only, label-preserving small translation and intensity variation.
        # Draw independently per visit. Replicated padding avoids wrap-around artifacts.
        padded = F.pad(spec, (2, 2, 2, 2), mode="replicate")
        offsets = torch.randint(0, 5, (spec.shape[0], 2)).tolist()
        spec = torch.stack([padded[i, :, dy:dy+72, dx:dx+72]
                            for i, (dy, dx) in enumerate(offsets)])
        gain = 1.0 + 0.10 * (torch.rand((spec.shape[0],1,1,1), device=spec.device) - 0.5)
        spec = spec * gain
"""


def patch_native(s):
    start = s.index("def train_epoch(")
    end = s.index("\ndef valid(", start)
    marker = "        label = label.to(device)\n"
    part = s[start:end]
    if part.count(marker) != 1:
        raise ValueError("Native training loop differs")
    return s[:start] + part.replace(marker, marker + INJECT, 1) + s[end:]


def stage(root, task):
    """Create a private copy. The unmodified data are read through a directory link."""
    if task not in TASKS:
        raise ValueError(task)
    work = root / "agent_runs" / "adni_aug" / task
    target = work / "cappm"
    target.mkdir(parents=True, exist_ok=True)
    baseline = root / "cappm"
    files = sorted(baseline.glob("*.py")) + [root / "cappm_class_query.py"]
    if not (baseline / "train.py").is_file():
        raise FileNotFoundError("Missing local CAPPM sources")
    for src in files:
        dst = work / src.relative_to(root)
        expected = (
            patch_native(src.read_text()).encode()
            if src.name == "train.py"
            else src.read_bytes()
        )
        if dst.is_symlink():
            raise ValueError("Unexpected file link: " + str(dst))
        if dst.exists() and dst.read_bytes() != expected:
            raise ValueError(
                "Changed source in existing run, use a clean workspace: " + str(dst)
            )
        if not dst.exists():
            dst.write_bytes(expected)
    link = work / "processed_data"
    if not link.is_symlink():
        link.symlink_to(root / "processed_data", target_is_directory=True)
    if link.resolve() != (root / "processed_data").resolve():
        raise ValueError("Data directory mismatch")
    return work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="One optimizer step per arm without saving weights",
    )
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate task")
    code = ROOT / "cq_extension"
    sys.path.insert(0, str(code))
    from run import audit

    home = ROOT / "agent_runs" / "adni_aug"
    home.mkdir(parents=True, exist_ok=True)
    with (home / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for task in args.tasks:
            audit(ROOT, task)
            work = stage(ROOT, task)
            if args.check_only:
                cmd = [
                    sys.executable,
                    str(code / "cappm_cq_ablation.py"),
                    "--stage",
                    "check",
                    "--project-root",
                    str(work),
                    "--dataset",
                    task,
                    "--variants",
                    "baseline",
                    "full",
                    "--seeds",
                    "0",
                ]
            else:
                cmd = [
                    sys.executable,
                    str(code / "run.py"),
                    "--stage",
                    "run",
                    "--root",
                    str(work),
                    "--tasks",
                    task,
                    "--workers",
                    "0",
                ]
            subprocess.run(cmd + ["--device", args.device], cwd=work, check=True)


if __name__ == "__main__":
    main()
