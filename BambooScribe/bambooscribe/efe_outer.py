"""Calibrate preselected programs once on validation, freeze the cohort, and score both fixed tests."""
import argparse
import os
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .efe_design import CONFIG, DESIGNS, OUTPUT, ROUTES, SEEDS, read, write_once
from .efe_eval import OuterSVM
from .experiment import CLASSIC, FeatureCache, digest, record, write_json
from .model import measure, validation_threshold

SPLIT = Path("splits/archive_pilot")
PREVIOUS = Path("results/cohort_lock.json")
CHOICES = OUTPUT / "inner_winners.json"
LOCK = OUTPUT / "locked_runs.json"
SOURCES = ["efe_design.py","efe_eval.py","efe_search.py","efe_outer.py","evolutionary_features.py","experiment.py",
           "model.py","metric_learning.py"]


def cache():
    return FeatureCache(SimpleNamespace(cache=Path("artifacts/features/classic.npz"),
                                        embedding=["dinov2=artifacts/features/dinov2.npz"]))


def raw(batch, route):
    names = CLASSIC if route == "classic" else (*CLASSIC, "dinov2")
    return {name: batch[0][name] for name in names}


def model_dir(route, arm, seed):
    return OUTPUT / "models" / route / arm / f"seed-{seed}"


def configurations(route, selection):
    fixed = read(DESIGNS / route / "fixed.json")
    arms = dict(raw=fixed[0], manual=fixed[1], **selection[route])
    arms.update(raw_kissme=arms["raw"],evolution_kissme=arms["evolution"])
    if set(arms) != set(read(CONFIG)["outer_models_per_route"]):
        raise ValueError("Outer comparison differs from prespecified models")
    return arms


def hashes(paths):
    return {str(path):digest(path) for path in paths}


def verify_hashes(expected):
    for path, value in expected.items():
        if digest(path) != value:
            raise ValueError(f"Hash mismatch: {path}")


def fit():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    c = cache()
    old, winners = read(PREVIOUS), read(CHOICES)
    for file in ("images.csv","val.csv",*(f"train_{seed}.csv" for seed in SEEDS)):
        if digest(SPLIT/file) != read(SPLIT/"protocol.json")["sha256"][file]:
            raise ValueError(file)
    valid = c.batch("val", SPLIT/"val.csv")
    rows, selected = {}, {}
    for route in ROUTES:
        choices = configurations(route, winners)
        rows[route] = {arm:{} for arm in choices}
        for seed in SEEDS:
            train = c.batch("train", SPLIT/f"train_{seed}.csv")
            for arm, spec in choices.items():
                start = time.perf_counter()
                target = model_dir(route,arm,seed)
                target.mkdir(parents=True,exist_ok=True)
                model = OuterSVM(route=route,program=spec["program"],kissme=arm.endswith("_kissme"))
                model.fit(raw(train,route),*train[1:4])
                fit_seconds = time.perf_counter()-start
                start = time.perf_counter()
                scores = model.score(raw(valid,route),*valid[1:3])
                score_seconds = time.perf_counter()-start
                threshold = validation_threshold(valid[3],scores)
                model.threshold = threshold
                joblib.dump(model,target/"model.joblib",compress=3)
                replay = joblib.load(target/"model.joblib")
                indices = np.arange(0,len(scores),97)
                again = replay.score(raw(valid,route),valid[2][indices],valid[1][indices])
                np.testing.assert_allclose(again,scores[indices],rtol=1e-5,atol=5e-6)
                record(target/"validation.parquet",valid[4],scores,threshold)
                row = dict(program_id=spec["id"],threshold=threshold,validation=measure(valid[3],scores,threshold),
                           fit_seconds=fit_seconds,validation_seconds=score_seconds,bytes=(target/"model.joblib").stat().st_size,
                           swap_reload_max_abs=float(np.max(np.abs(again-scores[indices]))),
                           sha256=hashes([target/"model.joblib",target/"validation.parquet"]))
                rows[route][arm][str(seed)] = row
                print(route,arm,seed,"validation BA",round(row["validation"]["balanced_accuracy"],4),flush=True)
        prior = old["candidates"][old["selected"]["classic" if route=="classic" else "frozen"]]
        ranking = {"previous":(prior["val_ba"],prior["val_auc"],1)}
        for arm, by_seed in rows[route].items():
            ranking[arm] = tuple(float(np.mean([x["validation"][stat] for x in by_seed.values()]))
                                 for stat in ("balanced_accuracy","auc"))+(0,)
        selected[route] = dict(arm=max(ranking,key=ranking.get),mean_validation=ranking,
                               previous_model=prior["model"])
    inputs = [CONFIG,CHOICES,PREVIOUS,SPLIT/"protocol.json",SPLIT/"images.csv",SPLIT/"val.csv",
              *(SPLIT/f"train_{seed}.csv" for seed in SEEDS),*(Path("bambooscribe")/n for n in SOURCES),
              OUTPUT/"candidate_archive.jsonl",Path("splits/efe_inner/protocol.json"),
              *sorted((OUTPUT/"design_locks").glob("*.json")),*sorted(DESIGNS.glob("*/*.json"))]
    write_once(LOCK,dict(routes=rows,selected=selected,inputs=hashes(inputs),caches=c.files,
                         test_manifests=old["test_sha256"],threshold_rule="maximize per-seed validation BA"))


def test():
    lock=read(LOCK)
    verify_hashes(lock["inputs"])
    c=cache()
    if lock["caches"]!=c.files:
        raise ValueError("Feature cache changed")
    for route in lock["routes"].values():
        for runs in route.values():
            for item in runs.values():
                verify_hashes(item["sha256"])
    for evaluation in ("test_balanced","test_natural"):
        file = SPLIT/(evaluation+".csv")
        if digest(file)!=lock["test_manifests"][evaluation]:
            raise ValueError("Test manifest changed")
        stage, target = OUTPUT/("."+evaluation),OUTPUT/evaluation
        if target.exists():
            if read(target/"metrics.json")["lock_sha256"]!=digest(LOCK):
                raise ValueError("Existing test cohort differs")
            continue
        stage.mkdir(parents=True,exist_ok=True)
        batch = c.batch("test",file)
        metrics=[]
        for route, choices in lock["routes"].items():
            for arm, runs in choices.items():
                for seed, item in runs.items():
                    model = joblib.load(model_dir(route,arm,seed)/"model.joblib")
                    start = time.perf_counter()
                    scores = model.score(raw(batch,route),*batch[1:3])
                    seconds = time.perf_counter()-start
                    path = stage/f"{route}_{arm}_{seed}.parquet"
                    record(path,batch[4],scores,item["threshold"])
                    metrics.append(dict(route=route,arm=arm,seed=int(seed),
                                        **measure(batch[3],scores,item["threshold"]),score_seconds=seconds,
                                        accuracy_at_zero=float(np.mean((scores>=0)==batch[3])),
                                        predictions_sha256=digest(path)))
        write_json(stage/"metrics.json",dict(lock_sha256=digest(LOCK),test_sha256=digest(file),runs=metrics))
        os.replace(stage,target)
        print(evaluation,len(metrics),"verified model outputs",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["fit","test"])
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        {"fit":fit,"test":test}[args.command]()

if __name__=="__main__":
    main()
