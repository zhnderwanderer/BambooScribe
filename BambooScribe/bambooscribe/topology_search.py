"""Screen graph features by training-fold AUC, keeping the previous classifier for outer comparisons."""
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .efe_design import read, write_once
from .experiment import digest
from .glyph_topology import CACHE, KEYS, MANIFEST
from .style_experiment import PLAN as OLD_PLAN
from .style_search import INNER, checked_table, inner_data
from .topology_model import GraphProfile

OUT = Path("results/topology")
BASELINE = read(OLD_PLAN)["models"]["selected_svm"][0]


def topology(images):
    info = read(CACHE.with_suffix(".json"))
    if info["sha256"]!=digest(CACHE) or info["manifest"]!=digest(MANIFEST) or info["code"]!=digest(Path(__file__).with_name("glyph_topology.py")):
        raise ValueError("Topology cache provenance differs")
    with np.load(CACHE,allow_pickle=False) as data:
        ix = pd.Index(data["image_ids"]).get_indexer(images.image_id)
        if (ix<0).any():
            raise ValueError("Unknown image")
        return {k:data[k][ix] for k in KEYS}


def assess(raw,folds,config):
    results = []
    for mask,train,valid in folds:
        graph = GraphProfile(config).fit({k:raw[k][mask] for k in config["names"]},train)
        pair = graph.features({k:raw[k][~mask] for k in config["names"]},*valid[:2])
        results.append(float(roc_auc_score(valid[2],pair[:,0])))
    return dict(config=config,auc=results,mean=np.mean(results),fitness=np.mean(results)-.25*np.std(results,ddof=1))


def search():
    raw,folds = inner_data()
    raw.update(topology(checked_table(INNER,"images.csv")))
    base = BASELINE["names"]
    rows = {"base":assess(raw,folds,BASELINE)}
    for size in range(1,len(KEYS)+1):
        for subset in combinations(KEYS,size):
            name = "+".join(subset)
            rows[name] = assess(raw,folds,dict(BASELINE,names=base+list(subset)))
            if size==1 or size==len(KEYS):
                rows["only_"+name] = assess(raw,folds,dict(BASELINE,names=list(subset)))
    chosen = max((k for k in rows if k!="base" and not k.startswith("only_")),key=lambda k:rows[k]["fitness"])
    write_once(OUT/"glyph_search.json",dict(scores=rows,chosen=chosen))
    print("Glyphs",chosen,flush=True)
    for name in ("base",chosen,"only_walk","only_euler","only_gray_curve","only_betti","only_"+"+".join(KEYS)):
        print(name,rows[name]["mean"],flush=True)
    graph_rows = {}
    for k,steps,mix in product((5,15,40),(0,1,3),(.2,.5,.8)):
        key = f"{k}_{steps}_{mix}"
        graph_rows[key] = assess(raw,folds,dict(BASELINE,k=k,steps=steps,mix=mix))
    walk = max((k for k,v in graph_rows.items() if v["config"]["steps"]>0),key=lambda k:graph_rows[k]["fitness"])
    combined = dict(graph_rows[walk]["config"],names=rows[chosen]["config"]["names"])
    write_once(OUT/"graph_search.json",dict(scores=graph_rows,chosen=walk,combined=assess(raw,folds,combined)))
    print("Diffusion",walk,graph_rows[walk],flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        search()
