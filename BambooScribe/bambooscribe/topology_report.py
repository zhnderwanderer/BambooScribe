"""Verify all predictions and quantify held-out differences with paired image resampling."""
from pathlib import Path

import numpy as np
import pandas as pd

from .efe_design import SEEDS, read
from .efe_outer import verify_hashes
from .experiment import digest
from .model import measure
from .siamese_compare import paired_bootstrap, verified_predictions
from .topology_experiment import BASE, LOCK, OUT, PLAN, TESTS, checked_table

REPORT = Path("reports/topology")


def report():
    REPORT.mkdir(exist_ok=True,parents=True)
    lock = read(LOCK)
    if digest(PLAN)!=lock["plan"]:
        raise ValueError("Protocol hash mismatch")
    verify_hashes(read(PLAN)["hashes"])
    images = checked_table(BASE,"images.csv")
    rows,intervals,per_writer = [],[],[]
    for phase in TESTS:
        log = read(OUT/phase/"metrics.json")
        if log["lock"]!=digest(LOCK):
            raise ValueError("Selection changed")
        verify_hashes(log["hashes"])
        pairs=checked_table(BASE,phase+".csv")
        y = pairs.label.to_numpy(int)
        left = pairs.image_a.map(images.set_index("image_id").scribe_id)
        outputs={}
        for name,runs in lock["records"].items():
            for seed,record in runs.items():
                cutoff=record["validation"]["threshold"]
                scores,pred=verified_predictions(OUT/phase/f"{name}_{seed}.parquet",pairs,cutoff)
                outputs[name,int(seed)]=(scores,pred)
                rows.append(dict(phase=phase,model=name,seed=seed,**measure(y,scores,cutoff)))
            for writer in sorted(set(left)):
                ix=(left.eq(writer).to_numpy() & (y==1))
                if ix.any():
                    recall=np.mean([outputs[name,s][1][ix].mean() for s in SEEDS])
                    per_writer.append(dict(phase=phase,model=name,writer=writer,n=ix.sum(),recall=recall))
        for name in (lock["winner"],"gray_curve","diffusion","walk","betti"):
            contrast={}
            for seed in SEEDS:
                contrast["siamese",seed]=outputs[name,seed]
                contrast["svm",seed]=outputs["base",seed]
            est=paired_bootstrap(images,pairs,contrast,draws=2000)
            intervals.append(est.assign(phase=phase,model=name,baseline="base"))
        print(phase,"verified",flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(REPORT/"by_seed.csv",index=False)
    df.groupby(["phase","model"])[["balanced_accuracy","auc","far","frr"]].mean().to_csv(REPORT/"summary.csv")
    pd.DataFrame(per_writer).to_csv(REPORT/"recall.csv",index=False)
    paired=pd.concat(intervals,ignore_index=True)
    paired.to_csv(REPORT/"paired.csv",index=False)
    print(paired[paired.metric!="accuracy"].round(5).to_string(index=False))


if __name__=="__main__":
    report()
