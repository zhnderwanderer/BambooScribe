"""Pair-supervised search for representations of scribal style. No writer IDs enter the model."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .efe_design import read, write_once
from .efe_eval import BASE, INNER, CACHE, freeze_inner, load_raw, pair_indices
from .experiment import digest, read_table

OUT = Path("results/style_search")
SOURCES = ("binary", "original", "ink")


def checked_table(root, filename):
    path = root / filename
    if digest(path) != read(root / "protocol.json")["sha256"][filename]:
        raise ValueError(f"Manifest mismatch: {path}")
    return read_table(path)


def descriptors(images):
    bank = load_raw(images, "fusion")
    for view in SOURCES:
        path = CACHE / f"style_{view}.npz"
        info = read(path.with_suffix(".json"))
        if digest(path) != info["sha256"] or info["manifest"] != digest(BASE / "images.csv"):
            raise ValueError(f"Changed style cache: {view}")
        with np.load(path, allow_pickle=False) as data:
            positions = pd.Index(data["image_ids"]).get_indexer(images.image_id)
            if (positions < 0).any():
                raise ValueError("Missing style features")
            for key in data.files:
                if key != "image_ids":
                    bank[f"{view[0]}_{key}"] = data[key][positions]
    return bank


def groups(train, count):
    a, b, labels = train
    same = labels == 1
    graph = coo_matrix((labels[same], (a[same], b[same])), shape=(count, count))
    _, component = connected_components(graph, directed=False)
    if (component[a[~same]] == component[b[~same]]).any():
        raise ValueError("Inconsistent training pairs")
    return component


def inner_data():
    freeze_inner()
    images = checked_table(INNER, "images.csv")
    raw = descriptors(images)
    folds = []
    for fold in range(3):
        inside = images.inner_fold.ne(str(fold)).to_numpy()
        train = pair_indices(images[inside], checked_table(INNER, f"fold_{fold}_train.csv"))
        valid = pair_indices(images[~inside], checked_table(INNER, f"fold_{fold}_val.csv"))
        folds.append((inside, train, valid))
    return raw, folds


def gram(x, n):
    # A centered, length-normalized descriptor contributes one cosine kernel.
    x = normalize(x - x[:n].mean(axis=0))
    return x @ x[:n].T


def similarities(kernel, component, ridge, min_size=2):
    n = len(component)
    counts = np.bincount(component)
    anchors = np.flatnonzero(counts[component] >= min_size)
    labels = np.unique(component[anchors], return_inverse=True)[1]
    targets = np.eye(labels.max()+1)[labels]
    system = kernel[np.ix_(anchors, anchors)].astype(float)
    system.flat[::len(anchors)+1] += ridge
    coefficients = solve(system, targets, assume_a="pos")
    return kernel[n:, anchors] @ coefficients


def agreement(pred, validation, power=1):
    x = normalize(np.maximum(pred, 0)**power)
    a, b, _ = validation
    return (x[a] * x[b]).sum(axis=1)


def first_round():
    raw, folds = inner_data()
    results = {}
    for f, (mask, train, validation) in enumerate(folds):
        group = groups(train, mask.sum())
        for name, desc in raw.items():
            kernel = gram(np.concatenate([desc[mask], desc[~mask]]), mask.sum())
            scores = agreement(similarities(kernel, group, .3), validation)
            results.setdefault(name, []).append(float(roc_auc_score(validation[2], scores)))
    write_once(OUT / "round1.json", results)
    print(pd.DataFrame(results).T.assign(mean=lambda x:x.mean(axis=1)).sort_values("mean", ascending=False).round(4))


def kernels_for_fold(raw, mask, keys):
    n = mask.sum()
    return {k: gram(np.concatenate([raw[k][mask],raw[k][~mask]]), n) for k in keys}


def blend(kernels, names, bandwidth):
    k = np.mean([kernels[name] for name in names], axis=0)
    if bandwidth:
        return np.exp((k - 1) * bandwidth)
    return k


def round_two():
    first = read(OUT / "round1.json")
    ranked = sorted(first, key=lambda k: -np.mean(first[k]))
    views = {"gray": [k for k in ranked if k.startswith("o_")],
             "ink": [k for k in ranked if k.startswith(("b_", "i_"))]}
    raw, folds = inner_data()
    rows = []
    for fold, (mask, train, valid) in enumerate(folds):
        comp = groups(train, mask.sum())
        kernels = kernels_for_fold(raw, mask, [k for keys in views.values() for k in keys[:7]])
        for view, keys in views.items():
            for count in (1, 3, 7):
                for bandwidth in (0, .5, 2.):
                    k = blend(kernels, keys[:count], bandwidth)
                    for ridge in (.02, .3, 2.):
                        pred = similarities(k, comp, ridge)
                        for exponent in (.5, 1., 2.):
                            scores = agreement(pred, valid, exponent)
                            rows.append(dict(view=view, names=keys[:count], bandwidth=bandwidth,
                                             ridge=ridge, exponent=exponent, fold=fold,
                                             auc=float(roc_auc_score(valid[2], scores))))
    write_once(OUT / "round2.json", dict(parent=digest(OUT / "round1.json"), rows=rows))


def rank_two(view):
    rows = read(OUT / "round2.json")["rows"]
    table = pd.DataFrame([r for r in rows if r["view"] == view])
    table["names"] = table.names.map(tuple)
    index = ["names","bandwidth","ridge","exponent"]
    summary = table.groupby(index).auc.agg(["mean", "std"]).reset_index()
    summary["fitness"] = summary["mean"] - .25 * summary["std"]
    return summary.sort_values("fitness", ascending=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        first_round()
        round_two()
