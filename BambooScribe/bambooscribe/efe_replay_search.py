"""Regenerate folds and score all frozen candidates from fresh numeric blocks."""
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .efe_design import OUTPUT, ROUTES, read
from .efe_eval import BASE, CACHE, INNER, freeze_inner, prepared_path, score_program
from .experiment import digest, write_json


def main():
    archive=OUTPUT/"candidate_archive.jsonl"
    rows=[json.loads(line) for line in archive.read_text().splitlines()]
    details=[]
    with tempfile.TemporaryDirectory() as tmp:
        inner=Path(tmp)/"inner"
        protocol=freeze_inner(BASE,inner)
        if protocol!=read(INNER/"protocol.json"):
            raise ValueError("Rebuilt fold manifests differ")
        for route in ROUTES:
            fresh=prepared_path(route,BASE,inner,CACHE,Path(tmp)/"cache")
            data=joblib.load(fresh)["folds"]
            maximum,checks=0.,0
            for row in rows:
                if row["route"]!=route:
                    continue
                repeated=score_program(data,row["program"])
                if row["status"]!=repeated["status"]:
                    raise ValueError(f"Different status: {row['id']}")
                for x,y in zip(row["folds"],repeated["folds"],strict=True):
                    if x["feature_names"]!=y["feature_names"]:
                        raise ValueError(f"Different columns: {row['id']}")
                    maximum=max(maximum,abs(x["auc"]-y["auc"]),abs(x["balanced_accuracy"]-y["balanced_accuracy"]))
                    checks+=1
            if maximum>1e-12:
                raise ValueError(f"Inner scores differ: {route} {maximum}")
            details.append(dict(route=route,fold_scores=checks,max_metric_error=maximum))
            print(route,checks,maximum,flush=True)
    write_json(OUTPUT/"search_replay.json",dict(archive_sha256=digest(archive),regenerated_manifests=protocol["sha256"],
                                                comparisons=details))

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
