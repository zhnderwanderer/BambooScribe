"""Third-round search over cross-fitted combinations of affinity features and KISSME."""
import itertools

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .efe_design import read, write_once
from .experiment import digest
from .style_search import OUT, inner_data, rank_two
from .style_model import BASE_FAMILIES, PairFeatures, cross_fit, svm


def top_config(view):
    row = rank_two(view).iloc[0]
    return {key:row[key] for key in ("names", "bandwidth", "ridge", "exponent")}


def candidates():
    seed = top_config("gray")
    ink = top_config("ink")
    return {"gray":seed, "ink":ink, "mixed":dict(seed, names=seed["names"] + ink["names"])}


def run():
    configs = candidates()
    write_once(OUT/"design3.json", dict(configs=configs, parent=digest(OUT/"round2.json"),
               criterion="mean validation AUC minus .25 times sample SD; direct profile and SVM champions separately"))
    raw, folds = inner_data()
    results = {}
    for idx, (mask, train, valid) in enumerate(folds):
        for name, config in configs.items():
            keys = set(BASE_FAMILIES).union(config["names"])
            part = {k:raw[k][mask] for k in keys}
            hold = {k:raw[k][~mask] for k in keys}
            z = cross_fit(part, train, config)
            fitted = PairFeatures(config).fit(part, train)
            v = fitted.transform(hold, *valid[:2])
            for size in range(1, 5):
                for columns in itertools.combinations(range(4), size):
                    clf = svm().fit(z[:, columns], train[2])
                    score = clf.decision_function(v[:, columns])
                    key = name + "_" + "".join(map(str, columns))
                    results.setdefault(key, []).append(float(roc_auc_score(valid[2], score)))
            results.setdefault(name+"_direct", []).append(float(roc_auc_score(valid[2], v[:,0])))
            print(idx, name, flush=True)
    write_once(OUT/"round3.json", results)
    print(sorted([(np.mean(v)-.25*np.std(v, ddof=1), k) for k,v in results.items()], reverse=True)[:12])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
