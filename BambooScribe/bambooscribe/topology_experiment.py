"""Predeclare graph contrasts, freeze validation thresholds and evaluate both archived tests."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .efe_design import SEEDS, read, write_once
from .efe_outer import hashes, verify_hashes
from .experiment import digest
from .glyph_topology import CACHE, KEYS
from .model import measure, validation_threshold
from .siamese_compare import verified_predictions
from .style_experiment import LOCK as PRIOR, TESTS, save_frame
from .style_search import BASE, checked_table, descriptors
from .topology_search import OUT, OLD_PLAN, topology
from .topology_model import GraphVerifier

PLAN = OUT/"plan.json"
LOCK = OUT/"selection.json"


def plan():
    screen = read(OUT/"screen.json")
    configs = read(OUT/"screen_plan.json")["configs"]
    eligible = ["base","diffusion","combined",*screen["winners"].values()]
    controls = ["neighbors",*KEYS,"walk+betti+euler","walk+betti+gray_curve+euler"]
    files = [CACHE,OLD_PLAN,PRIOR,BASE/"protocol.json",OUT/"screen_plan.json",OUT/"screen.json",
             OUT/"glyph_search.json",OUT/"graph_search.json",Path("bambooscribe/glyph_topology.py")]
    files.extend(sorted(Path("bambooscribe").glob("topology_*.py")))
    return dict(configs={k:configs[k] for k in dict.fromkeys(eligible+controls)},eligible=eligible,
                rule="max mean validation BA, then mean validation AUC, then earlier in roster",
                seeds=list(SEEDS),hashes=hashes(files))


def data(images):
    return {**descriptors(images),**topology(images)}


def pairs(images,name):
    from .efe_eval import pair_indices
    manifest = checked_table(BASE,name+".csv")
    return manifest,pair_indices(images,manifest)


def replay_baseline(phase, seed, manifest, predictions, threshold):
    old = read(PRIOR)
    key = old["selected"]
    folder = PRIOR.parent
    path = (folder/key/str(seed)/"validation.parquet" if phase=="val"
            else folder/phase/f"{key}_{seed}.parquet")
    cut = old["records"][key][str(seed)]["validation"]["threshold"]
    scores,decision = verified_predictions(path,manifest,cut)
    np.testing.assert_allclose(scores,predictions,rtol=0,atol=1e-6)
    np.testing.assert_array_equal(decision,predictions>=threshold)


def fit():
    protocol = plan()
    write_once(PLAN,protocol)
    if LOCK.exists():
        raise FileExistsError(LOCK)
    verify_hashes(read(OLD_PLAN)["hashes"])
    images = checked_table(BASE,"images.csv")
    train,valid = images[images.split.eq("train")],images[images.split.eq("val")]
    training,hold = data(train),data(valid)
    manifest,(a,b,y) = pairs(valid,"val")
    records = {}
    for seed in SEEDS:
        _,edges = pairs(train,f"train_{seed}")
        for name,config in protocol["configs"].items():
            folder = OUT/name/str(seed)
            folder.mkdir(exist_ok=True,parents=True)
            model = GraphVerifier(config).fit(training,edges)
            score = model.score(hold,a,b)
            model.threshold = validation_threshold(y,score)
            if name == "base":
                replay_baseline("val",seed,manifest,score,model.threshold)
            target = folder/"model.joblib"
            stage = folder/"tmp.joblib"
            joblib.dump(model,stage,compress=1)
            stage.replace(target)
            np.testing.assert_allclose(joblib.load(target).score(hold,b,a),score,atol=1e-7,rtol=0)
            save_frame(folder/"validation.parquet",manifest,score,model.threshold)
            stats = measure(y,score,model.threshold)
            records.setdefault(name,{})[str(seed)] = dict(validation=stats,sha256=digest(target))
        print("Completed",seed,flush=True)
    def key(name):
        return tuple(np.mean([r["validation"][k] for r in records[name].values()])
                     for k in ("balanced_accuracy","auc"))
    winner = max(protocol["eligible"],key=key)
    write_once(LOCK,dict(plan=digest(PLAN),winner=winner,records=records))
    for name in records:
        print(name, np.round(key(name),5))
    print("Locked:",winner)


def test():
    lock = read(LOCK)
    if digest(PLAN)!=lock["plan"]:
        raise ValueError("Changed protocol")
    verify_hashes(read(PLAN)["hashes"])
    verify_hashes(read(OLD_PLAN)["hashes"])
    images = checked_table(BASE,"images.csv")
    heldout = images[images.split.eq("test")]
    raw = data(heldout)
    for phase in TESTS:
        folder = OUT/phase
        folder.mkdir(exist_ok=True)
        if (folder/"metrics.json").exists():
            old = read(folder/"metrics.json")
            if old["lock"] != digest(LOCK):
                raise ValueError("Changed lock")
            verify_hashes(old["hashes"])
            continue
        manifest,(a,b,y) = pairs(heldout,phase)
        files,results = [],[]
        for name,runs in lock["records"].items():
            for seed,info in runs.items():
                path = OUT/name/seed/"model.joblib"
                verify_hashes({str(path):info["sha256"]})
                model = joblib.load(path)
                if model.threshold!=info["validation"]["threshold"]:
                    raise ValueError("Changed threshold")
                score = model.score(raw,a,b)
                np.testing.assert_allclose(score,model.score(raw,b,a),atol=1e-7,rtol=0)
                if name=="base":
                    replay_baseline(phase,seed,manifest,score,model.threshold)
                files.append(folder/f"{name}_{seed}.parquet")
                save_frame(files[-1],manifest,score,model.threshold)
                results.append(dict(model=name,seed=seed,**measure(y,score,model.threshold)))
        write_once(folder/"metrics.json",dict(lock=digest(LOCK),hashes=hashes(files),runs=results))
        print(phase,pd.DataFrame(results).groupby("model")[["balanced_accuracy","auc","far","frr"]].mean(),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fit","test"])
    with threadpool_limits(limits=1):
        if parser.parse_args().stage=="fit":
            fit()
        else:
            test()
