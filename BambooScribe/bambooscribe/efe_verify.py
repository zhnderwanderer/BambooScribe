"""Refit the six search winners on their original inner folds and replay every held-out score."""
import numpy as np
import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from .efe_design import OUTPUT, ROUTES, read
from .efe_eval import prepared_path, score_program
from .efe_outer import LOCK, SPLIT, cache, model_dir, raw, verify_hashes
from .experiment import digest, write_json


def verify():
    lock=read(LOCK)
    verify_hashes(lock["inputs"])
    winners=read(OUTPUT/"inner_winners.json")
    inner=[]
    for route in ROUTES:
        prepared=joblib.load(prepared_path(route))
        for arm,record in winners[route].items():
            again=score_program(prepared["folds"],record["program"])
            errors=[]
            for f,g in zip(again["folds"],record["folds"],strict=True):
                for metric in ("auc","balanced_accuracy"):
                    errors.append(abs(f[metric]-g[metric]))
                if f["feature_names"]!=g["feature_names"]:
                    raise ValueError(f"Different fitted features for {record['id']}")
            if max(errors)>1e-12:
                raise ValueError(f"Different replayed inner scores for {record['id']}")
            inner.append(dict(route=route,arm=arm,id=record["id"],folds=len(again["folds"]),max_error=max(errors)))
    full=cache()
    checked=[]
    for part in ("test_balanced","test_natural"):
        summary=read(OUTPUT/part/"metrics.json")
        if digest(LOCK)!=summary["lock_sha256"] or digest(SPLIT/(part+".csv"))!=summary["test_sha256"]:
            raise ValueError(f"Changed test selection for {part}")
        batch=full.batch("test",SPLIT/(part+".csv"))
        for row in summary["runs"]:
            route,arm,seed=row["route"],row["arm"],row["seed"]
            chosen=lock["routes"][route][arm][str(seed)]
            verify_hashes(chosen["sha256"])
            path=OUTPUT/part/f"{route}_{arm}_{seed}.parquet"
            if row["predictions_sha256"]!=digest(path):
                raise ValueError(f"Changed predictions for {path}")
            saved=pd.read_parquet(path)
            model=joblib.load(model_dir(route,arm,seed)/"model.joblib")
            scores=model.score(raw(batch,route),*batch[1:3])
            for col in ("pair_id","image_a","image_b","label"):
                if not np.array_equal(saved[col].astype(str),batch[4][col].astype(str)):
                    raise ValueError(f"Different {col}: {path}")
            error=float(np.max(np.abs(scores-saved.score)))
            if error>1e-8 or not np.array_equal(scores>=chosen["threshold"],saved.prediction):
                raise ValueError(f"Different decisions for {path}")
            checked.append(dict(split=part,route=route,arm=arm,seed=seed,pairs=len(scores),max_error=error))
    write_json(OUTPUT/"verification.json",dict(lock_sha256=digest(LOCK),inner_winners=inner,
                                               replayed_scores=sum(x["pairs"] for x in checked),outputs=checked))
    print("Replayed",len(inner)*3,"inner folds and",sum(x["pairs"] for x in checked),"outer predictions",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        verify()
