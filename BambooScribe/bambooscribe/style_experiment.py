"""Lock style-model selection on validation before scoring either historical test."""
import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .efe_design import SEEDS, read, write_once
from .efe_outer import hashes, verify_hashes
from .experiment import digest, read_table
from .model import VerificationModel, measure, validation_threshold
from .siamese_compare import verified_predictions
from .style_model import BASE_FAMILIES, ProfileVerifier
from .style_search import BASE, CACHE, INNER, OUT, SOURCES, checked_table, descriptors, pair_indices

LOCK = OUT / "selection.json"
PLAN = OUT / "protocol.json"
TESTS = ("test_balanced", "test_natural")


def plan():
    configs = read(OUT / "design3.json")["configs"]
    results = read(OUT / "round3.json")
    def fitness(key):
        values = results[key]
        return np.mean(values) - .25 * np.std(values, ddof=1)
    winner = max((k for k in results if not k.endswith("_direct")), key=fitness)
    direct = max((k for k in results if k.endswith("_direct")), key=fitness)
    route, columns = winner.split("_")
    best = configs[route]
    models = {"selected_svm": [best, columns], "selected_direct": [configs[direct.split("_")[0]], ""],
              "with_kissme": [best, "".join(sorted(set(columns+"3")))],
              "original_only": [configs["gray"], columns],
              "binary_only": [dict(configs["ink"],ridge=best["ridge"]), columns],
              "old_features": [dict(best, names=list(BASE_FAMILIES)), columns],
              "last_cls": [dict(best, names=["dinov2"]), columns],
              "fixed_layer6": [dict(best, names=["o_avg6"]), columns],
              "same_centers_binary": [dict(best, names=[k.replace("o_", "b_") for k in configs["gray"]["names"]]), columns],
              "new_features_old_svm": [best, "legacy"]}
    inputs = [Path("bambooscribe")/name for name in ("style_model.py","style_search.py","style_refine.py",
              "style_descriptors.py","ink_style.py","style_experiment.py","model.py","metric_learning.py","efe_eval.py")]
    inputs += [BASE/"protocol.json", INNER/"protocol.json", CACHE/"classic.npz", CACHE/"dinov2.npz"]
    inputs += [CACHE/f"style_{view}.npz" for view in SOURCES]
    inputs += [OUT/f"{key}.json" for key in ("round1","round2","design3","round3")]
    return dict(models=models, svm=winner, direct=direct, eligible=["selected_svm","selected_direct","with_kissme"],
                order="descending mean validation BA, then mean validation AUC, then roster order",
                seeds=list(SEEDS), hashes=hashes(inputs), test_hashes={k:digest(BASE/f"{k}.csv") for k in TESTS})


def save_frame(path, pairs, scores, threshold):
    frame = pairs[["pair_id","image_a","image_b","label"]].copy()
    frame["score"] = scores
    frame["prediction"] = (scores >= threshold).astype(int)
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp,path)
    verified_predictions(path, pairs, threshold)


def fit():
    protocol = plan()
    write_once(PLAN,protocol)
    if LOCK.exists():
        raise FileExistsError("Already locked")
    images = checked_table(BASE,"images.csv")
    train = images[images.split.eq("train")]
    valid = images[images.split.eq("val")]
    data, hold = descriptors(train), descriptors(valid)
    val_pairs = checked_table(BASE,"val.csv")
    a,b,y = pair_indices(valid, val_pairs)
    records = {}
    for seed in SEEDS:
        pairs = pair_indices(train, checked_table(BASE,f"train_{seed}.csv"))
        for name, (config, columns) in protocol["models"].items():
            folder = OUT/name/str(seed)
            folder.mkdir(parents=True,exist_ok=True)
            if columns == "legacy":
                families = tuple(dict.fromkeys([*BASE_FAMILIES,*config["names"]]))
                model = VerificationModel(families,"svm",c=1.,use_metric=True).fit(data,*pairs)
            else:
                model = ProfileVerifier(config, [int(c) for c in columns]).fit(data,pairs)
            scores = model.score(hold,a,b)
            threshold = validation_threshold(y,scores)
            model.threshold = threshold
            target = folder/"model.joblib"
            joblib.dump(model,folder/"tmp.joblib",compress=1)
            os.replace(folder/"tmp.joblib",target)
            reloaded = joblib.load(target)
            np.testing.assert_allclose(reloaded.score(hold,b,a), scores, atol=1e-7,rtol=0)
            save_frame(folder/"validation.parquet",val_pairs,scores,threshold)
            stats = measure(y,scores,threshold)
            records.setdefault(name,{})[str(seed)] = dict(validation=stats,sha256=digest(target))
            print(seed,name,round(stats["balanced_accuracy"],4),round(stats["auc"],4),flush=True)
    def key(name):
        return tuple(np.mean([r["validation"][k] for r in records[name].values()]) for k in ("balanced_accuracy","auc"))
    selected = max(protocol["eligible"],key=key)
    write_once(LOCK,dict(protocol=digest(PLAN),selected=selected,records=records))
    print("Locked",selected,key(selected))


def evaluate():
    protocol,lock = read(PLAN),read(LOCK)
    if digest(PLAN) != lock["protocol"]:
        raise ValueError("Changed model roster")
    verify_hashes(protocol["hashes"])
    images = checked_table(BASE,"images.csv")
    test = images[images.split.eq("test")]
    raw = descriptors(test)
    for phase in TESTS:
        folder = OUT/phase
        folder.mkdir(exist_ok=True)
        dest = folder/"metrics.json"
        if dest.exists():
            saved = read(dest)
            if saved["selection"] != digest(LOCK):
                raise ValueError("Changed selection")
            verify_hashes(saved["hashes"])
            continue
        table = checked_table(BASE,phase+".csv")
        if digest(BASE/(phase+".csv")) != protocol["test_hashes"][phase]:
            raise ValueError("Different test manifest")
        a,b,y = pair_indices(test,table)
        rows, files = [], []
        for name, runs in lock["records"].items():
            for seed, record in runs.items():
                path = OUT/name/seed/"model.joblib"
                verify_hashes({str(path):record["sha256"]})
                model = joblib.load(path)
                if model.threshold != record["validation"]["threshold"]:
                    raise ValueError("Changed threshold")
                scores = model.score(raw,a,b)
                np.testing.assert_allclose(model.score(raw,b,a),scores,atol=1e-7,rtol=0)
                rows.append(dict(model=name,seed=seed,**measure(y,scores,model.threshold)))
                files.append(folder/f"{name}_{seed}.parquet")
                save_frame(files[-1],table,scores,model.threshold)
        write_once(dest,dict(selection=digest(LOCK),hashes=hashes(files),runs=rows))
        print(phase,pd.DataFrame(rows).groupby("model")[["balanced_accuracy","auc","far","frr"]].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fit","test"])
    with threadpool_limits(limits=1):
        if parser.parse_args().stage == "fit":
            fit()
        else:
            evaluate()
