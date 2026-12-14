"""Recheck saved model decisions and compute paired uncertainty for the style search."""
from pathlib import Path

import numpy as np
import pandas as pd

from .efe_design import OUTPUT, SEEDS, read
from .efe_outer import verify_hashes
from .experiment import digest
from .model import measure
from .siamese_compare import paired_bootstrap, verified_predictions
from .style_experiment import BASE, LOCK, OUT, PLAN, TESTS, checked_table

REPORT = Path("reports/style_search")


def historical(phase, pairs):
    lock = read(OUTPUT/"locked_runs.json")
    stats = read(OUTPUT/phase/"metrics.json")
    if digest(OUTPUT/"locked_runs.json") != stats["lock_sha256"] or digest(BASE/f"{phase}.csv") != stats["test_sha256"]:
        raise ValueError("Prior comparison protocol changed")
    results = {}
    for row in stats["runs"]:
        if row["route"] == "fusion" and row["arm"] in ("evolution_kissme","raw_kissme"):
            seed, arm = int(row["seed"]), row["arm"]
            path = OUTPUT/phase/f"fusion_{arm}_{seed}.parquet"
            verify_hashes({str(path):row["predictions_sha256"]})
            cutoff = lock["routes"]["fusion"][arm][str(seed)]["threshold"]
            results["prior_"+arm,seed] = (*verified_predictions(path,pairs,cutoff),cutoff)
    return results


def summarize():
    REPORT.mkdir(exist_ok=True,parents=True)
    protocol, lock = read(PLAN), read(LOCK)
    if digest(PLAN) != lock["protocol"]:
        raise ValueError("Model roster changed")
    verify_hashes(protocol["hashes"])
    images = checked_table(BASE,"images.csv")
    writer = images.set_index("image_id").scribe_id
    rows, intervals, writer_stats = [], [], []
    for phase in TESTS:
        pairs = checked_table(BASE,phase+".csv")
        current = read(OUT/phase/"metrics.json")
        if digest(LOCK) != current["selection"]:
            raise ValueError("Selection changed")
        verify_hashes(current["hashes"])
        outputs = historical(phase,pairs)
        for run in current["runs"]:
            name, seed = run["model"], int(run["seed"])
            threshold = lock["records"][name][str(seed)]["validation"]["threshold"]
            path = OUT/phase/f"{name}_{seed}.parquet"
            outputs[name,seed] = (*verified_predictions(path,pairs,threshold),threshold)
        y = pairs.label.to_numpy(int)
        for (name,seed), (scores, decisions, threshold) in outputs.items():
            rows.append(dict(phase=phase,model=name,seed=seed,**measure(y,scores,threshold)))
        chosen = lock["selected"]
        comparisons = [(chosen,"prior_evolution_kissme"),(chosen,"prior_raw_kissme"),
                       ("new_features_old_svm","prior_raw_kissme"),(chosen,"old_features"),
                       (chosen,"fixed_layer6"),("original_only","same_centers_binary")]
        for target, baseline in comparisons:
            data = {}
            for seed in SEEDS:
                data["siamese",seed] = outputs[target,seed][:2]
                data["svm",seed] = outputs[baseline,seed][:2]
            ci = paired_bootstrap(images,pairs,data,draws=2000)
            intervals.append(ci.assign(phase=phase,model=target,baseline=baseline))
        left, right = pairs.image_a.map(writer), pairs.image_b.map(writer)
        for group in sorted(set(left) | set(right)):
            for label in (0,1):
                ix = ((left==group) | (right==group)).to_numpy() & (y==label)
                if not ix.any():
                    continue
                cells = {name:np.mean([np.mean(outputs[name,seed][1][ix]==label) for seed in SEEDS])
                         for name in ("prior_evolution_kissme",chosen)}
                writer_stats.append(dict(phase=phase,writer=group,label=label,n=ix.sum(),**cells))
    frame = pd.DataFrame(rows)
    frame.to_csv(REPORT/"by_seed.csv",index=False)
    summary = frame.groupby(["phase","model"])[["balanced_accuracy","auc","far","frr","accuracy"]].mean()
    summary.to_csv(REPORT/"summary.csv")
    table = pd.concat(intervals,ignore_index=True)
    table.to_csv(REPORT/"paired.csv",index=False)
    pd.DataFrame(writer_stats).to_csv(REPORT/"by_writer.csv",index=False)
    print(table[table.metric=="balanced_accuracy"].round(5).to_string(index=False))


if __name__ == "__main__":
    summarize()
