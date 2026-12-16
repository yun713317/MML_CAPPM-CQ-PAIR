"""Controlled extension. Prepare missing splits or evaluate/fit existing project models. Validation only."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import zipfile
import pandas as pd
import numpy as np
import inference as inf
from review import review_task

HERE = Path(__file__).resolve().parent
NEW = ["ANM_early", "ADNI", "ADNI_early", "ANM_MMSE", "ADNI_MMSE"]
FLAGS = {"ADNI_early":["--resize-mri"], "ANM_MMSE":["--merge-lowest-mmse"],
         "ADNI_MMSE":["--adni-mmse-valid-only"]}

def prepare(root, task):
    base = root / "processed_data" / task / "overlap"
    if base.exists() and any(base.iterdir()):
        if not (base / "manifest.json").exists():
            raise ValueError(f"Incomplete data, preserved {base}")
        return
    script = root / "processing" / task.split("_")[0] / "prepare_tasks.py"
    subprocess.run([sys.executable, str(script), "--dataset", task, "--raw-root",str(root/"data"),
                    "--output-root",str(root/"processed_data"), "--seed","42", "--duplicate-policy","first",
                    *FLAGS.get(task,[])], check=True, cwd=root)

def audit(root, task):
    base, val = inf.read_split(root, task)
    manifest = json.loads((base / "manifest.json").read_text())
    c = inf.TASKS[task]
    spec = dict(seed=42, duplicate_policy="first", task=task, classes=c,
                merge_lowest_mmse=task=="ANM_MMSE")
    for k,v in spec.items():
        if manifest.get(k) != v:
            raise ValueError(f"{task} check manifest {k}, expected {v}")
    summary = dict(task=task, classes=c, features=manifest["features"])
    groups = {}
    for split in ("train","val","test"):
        f = pd.read_csv(base/f"y_{split}.csv",usecols=["ID_Visit"],dtype=str)
        ids = f.ID_Visit
        groups[split] = set(ids.str.rsplit("_",n=1).str[0])
        meta = manifest["splits"][split]
        digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        if (digest!=meta["visit_order_sha256"] or len(ids)!=meta["rows"] or
            len(groups[split])!=meta["subjects"] or not ids.is_unique):
            raise ValueError(f"{task} {split} manifest mismatch")
        if split == "test":
            continue  # Only check subject isolation, no test labels or input features.
        labels = pd.read_csv(base/f"y_{split}.csv").label
        plasma = pd.read_csv(base/f"X_{split}_plasma.csv",dtype={"ID_Visit":str})
        image = pd.read_pickle(base/f"X_{split}_img.pkl")
        if (set(labels)!=set(range(c)) or not plasma.ID_Visit.equals(ids)
            or plasma.shape[1]!=manifest["features"]+1 or list(image.index.astype(str))!=list(ids)
            or any(np.shape(x)!=(3,72,72) for x in image.img_array)):
            raise ValueError(f"{task} {split} alignment, shape or labels invalid")
        summary[split+"_visits"] = len(ids)
        summary[split+"_subjects"] = len(groups[split])
    if sum(map(len,groups.values()))!=len(set.union(*groups.values())):
        raise ValueError("Subject leakage within "+task)
    summary["small_tail_rebalanced"] = summary["train_visits"] % 16 == 1
    print(summary,flush=True)
    return summary

class SafeBatches:
    """Repartition only the final 16+1. Retain all visits exactly once."""
    def __init__(self, sampler, size):
        self.sampler, self.size = sampler, size
    def __len__(self):
        return (len(self.sampler)+self.size-1)//self.size
    def __iter__(self):
        ix = list(self.sampler)
        chunks = [ix[i:i+self.size] for i in range(0,len(ix),self.size)]
        if len(chunks[-1]) == 1:
            if len(chunks)<2 or self.size<3:
                raise ValueError("Training split too small")
            chunks[-1].insert(0,chunks[-2].pop())
        yield from chunks

def fit(root, task, device, workers):
    import torch
    import cappm_cq_ablation as runner
    sys.path.insert(0,str(root/"cappm"))
    import train as native
    from ANMdataloder import ANM
    from ADNIdataloder import ADNI
    data = (ADNI if task.startswith("ADNI") else ANM)(split="train",datapath=root/"processed_data"/task/"overlap")
    counts = np.bincount(data.get_true_label(), minlength=inf.TASKS[task])
    missing = {}
    for arm in inf.ARMS:
        missing[arm] = []
        for seed in inf.SEEDS:
            p = runner.checkpoint_path(root,task,f"CQABL_{task}_{arm}",seed)
            if p.exists():
                runner.validate_checkpoint(p,task,arm,data.fingerprint,counts,require_complete=True)
                print("REUSE",p)
            else:
                missing[arm].append(seed)
    del data
    if not any(missing.values()):
        return
    loader = native.DataLoader
    def balanced_loader(dataset,batch_size=1,shuffle=False,**kwargs):
        if shuffle and batch_size==16 and len(dataset)%16==1:
            print("Singleton tail: final 16+1 becomes 15+2, same order and visit count")
            batches = SafeBatches(torch.utils.data.RandomSampler(dataset),16)
            return loader(dataset,batch_sampler=batches,**kwargs)
        return loader(dataset,batch_size=batch_size,shuffle=shuffle,**kwargs)
    def launch(stage, variants, seeds):
        sys.argv = [str(HERE/"cappm_cq_ablation.py"),"--project-root",str(root),
                    "--stage",stage,"--dataset",task,"--variants",*variants,
                    "--seeds",*map(str,seeds),"--device",device,"--num-workers",str(workers)]
        runner.run()
    old = sys.argv[:]
    native.DataLoader = balanced_loader
    try:
        launch("check",list(inf.ARMS),[0])
        for arm,seeds in missing.items():
            if seeds:
                launch("train",[arm],seeds)
    finally:
        native.DataLoader = loader
        sys.argv = old

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE.parent)
    p.add_argument("--stage",required=True,choices=["prepare","eval","run"])
    p.add_argument("--tasks",nargs="+",choices=list(inf.TASKS))
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    root=a.root.resolve()
    tasks=a.tasks or (NEW if a.stage=="run" else list(inf.TASKS))
    if len(set(tasks))!=len(tasks) or (a.stage=="run" and set(tasks)-set(NEW)):
        p.error("Use unique tasks. For ANM training, use the dedicated entry point in README.md.")
    dest=root/"agent_runs"/"CQ_EXTENSION"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    info=dict(stage=a.stage,split="val",seeds=list(inf.SEEDS),tasks={},batch_policy="16, singleton tail 15+2",
              bootstrap="5000 paired subject resamples with fixed seed models, descriptive only",
              scores="Raw AUROC and AP use unchanged fusion probabilities; counts sum over seeds and visits.",
              source={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.glob("*.py")})
    tables=[]
    for task in tasks:
        if a.stage=="prepare":
            prepare(root,task)
        info["tasks"][task]=audit(root,task)
        if a.stage=="prepare":
            continue
        if a.stage=="run":
            fit(root,task,a.device,a.workers)
        meta,table=review_task(root,task,a.device,dest)
        info["tasks"][task].update(meta)
        tables.append(table)
    (dest/"settings.json").write_text(json.dumps(info,indent=2))
    if tables:
        pd.concat(tables,ignore_index=True).to_csv(dest/"all_contrasts.csv",index=False)
        out=dest.parent/(dest.name+"_summary.zip")
        with zipfile.ZipFile(out,"x",zipfile.ZIP_DEFLATED) as z:
            for f in dest.iterdir():
                if f.suffix in (".csv",".json"):
                    z.write(f,f.name)
        print("Summary:",out)
    print("DONE",dest)

if __name__=="__main__":
    main()
