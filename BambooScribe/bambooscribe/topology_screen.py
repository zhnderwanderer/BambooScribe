"""Check the whole verifier, including fold-isolated profile features for the SVM."""
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

from .efe_design import read, write_once
from .style_search import INNER, checked_table, inner_data
from .topology_model import GraphVerifier
from .topology_search import BASELINE, OUT, topology


def roster():
    glyph = read(OUT/"glyph_search.json")
    graph = read(OUT/"graph_search.json")
    best = graph["scores"][graph["chosen"]]["config"]
    configs = {"base":BASELINE,"diffusion":best,"neighbors":dict(best,steps=0),
               "combined":graph["combined"]["config"]}
    for feature in ("walk","betti","euler","gray_curve","walk+betti+euler","walk+betti+gray_curve+euler"):
        configs[feature] = glyph["scores"][feature]["config"]
    for exponent in (1,2,4):
        configs[f"conflict{exponent}"] = dict(BASELINE,conflict=exponent)
        configs[f"signed{exponent}"] = dict(best,conflict=exponent)
    return configs


def search():
    raw,folds = inner_data()
    raw.update(topology(checked_table(INNER,"images.csv")))
    configs = roster()
    write_once(OUT/"screen_plan.json",dict(configs=configs,
               rule="best mean AUC minus 0.25 sample SD in each of glyph, conflict, signed; branches fixed separately"))
    results = {}
    for name,config in configs.items():
        scores, balanced = [], []
        for mask,train,valid in folds:
            part = {k:raw[k][mask] for k in config["names"]}
            hold = {k:raw[k][~mask] for k in config["names"]}
            model = GraphVerifier(config).fit(part,train)
            pred = model.score(hold,*valid[:2])
            scores.append(float(roc_auc_score(valid[2],pred)))
            balanced.append(float(balanced_accuracy_score(valid[2],pred>=0)))
        results[name] = dict(auc=scores,ba_zero=balanced,fitness=np.mean(scores)-.25*np.std(scores,ddof=1))
        print(name,round(np.mean(scores),5),round(results[name]["fitness"],5),flush=True)
    winners = {}
    for branch,keys in [("glyph",list(configs)[4:10]),("conflict",[k for k in configs if k.startswith("conflict")]),
                        ("signed",[k for k in configs if k.startswith("signed")])]:
        winners[branch] = max(keys,key=lambda name:results[name]["fitness"])
    write_once(OUT/"screen.json",dict(scores=results,winners=winners))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        search()
