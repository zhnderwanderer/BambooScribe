"""Refit one image view on an existing whole-group holdout, CPU only.

    python -B image_study/fit_fusion.py --view B --fold A
    python -B image_study/fit_fusion.py --verify-legacy

The legacy check uses archived features, pair banks and models, writes no files,
and never calls compute. A normal run never reads a legacy pair-feature bank.
"""

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEGACY = ROOT / "legacy_holdout"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for lib in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "BLIS"):
    os.environ[lib + "_NUM_THREADS"] = "3"
os.environ["OMP_THREAD_LIMIT"] = "3"
os.environ["VECLIB_MAXIMUM_THREADS"] = "3"

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_limits

import train_arc as arc
from bambooscribe.arc_head import pair_features
from bambooscribe.arc_search import merge

SEEDS = (42, 123, 2026)
FOLDS = {
    "A": {"Huang Men", "Bie Gua", "Bao Xun"},
    "B": {"Yin Zhi", "Ming Xun", "Liang Chen", "Feng Xu Zhi Ming"},
    "C": {"Guan Zhong", "Shi Fa", "Chu Ju", "Cheng Wu"},
}
MODES = ("locked", "search")
DINO = ["o_" + key for key in arc.KEYS] + ["b_avg6", "b_avg9"]
WIDTHS = dict.fromkeys(DINO, 384)
WIDTHS.update(i_hinge=1120, hog=1764, lbp=112, shape=32, background=28)
LENGTH = {"train": 15000, "val": 1200, "test": 2400}
FILES = ["images.csv", "test.csv", "val.csv", "locked.json", "config.json"]
FILES += [f"train_{seed}.csv" for seed in SEEDS]
CODE = [
    "image_study/fit_fusion.py", "train_arc.py", "gpu4060/profile.py", "gpu4060/selected.json",
    "bambooscribe/arc_head.py", "bambooscribe/arc_views.py", "bambooscribe/arc_search.py",
    "bambooscribe/efe15k_bank.py", "bambooscribe/efe15k_search.py",
    "bambooscribe/evolutionary_features.py", "bambooscribe/model.py",
]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def get(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def emit(path, value):
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    stage = path.with_name(path.name + ".part")
    stage.write_bytes(raw.encode("utf-8"))
    stage.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def digests(folder, filenames):
    return {file: arc.digest(folder / file) for file in filenames}


@contextmanager
def exclusive(folder):
    """OS lock released on crash; a leftover lock file never blocks a restart."""
    with (folder / ".fit.lock").open("a+b") as fp:
        fp.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def layout(fold):
    folder = LEGACY / fold
    cfg = get(folder / "config.json")
    ref = get(ROOT / "gpu4060/checksums.json")
    for file in ("images.csv", "test.csv"):
        check(arc.digest(arc.BUNDLE / file) == ref[file], f"Release checksum mismatch: {file}")
    source = pd.read_csv(arc.BUNDLE / "images.csv")
    df = pd.read_csv(folder / "images.csv")
    held = FOLDS[fold]
    expected = source[(source.split == "test") | ~source.scribe_id.isin(held)].reset_index(drop=True)
    pd.testing.assert_frame_equal(df, expected)
    check(len(source) == 15000 and source.image_id.is_unique, "Bad source inventory")
    check(source.sha256.is_unique and source.groupby("slip_id").split.nunique().max() == 1, "Split leak")
    check(set(cfg["heldout"]) == held, "Legacy holdout changed")
    train, val = df[df.split == "train"], df[df.split == "val"]
    check(set(train.scribe_id) == set(val.scribe_id) == set(source.scribe_id) - held, "Group leak")
    check(not set(df[df.scribe_id.isin(held)].article) & set(train.article), "Held article leak")
    check((len(train), len(val)) == (cfg["n_train"], cfg["n_validation"]), "Inventory changed")
    check(arc.digest(folder / "test.csv") == ref["test.csv"], "Different test panel")
    check(arc.digest(folder / "val.csv") == cfg["sha256"]["val.csv"], "Different validation panel")
    tables = {}
    for name in [*(f"train_{s}" for s in SEEDS), "val", "test"]:
        vectors, rows = arc.pairs(folder, df, name)
        check(len(rows) == LENGTH[name.split("_")[0]], name)
        check(list(rows) == ["pair_id", "image_a", "image_b", "label"], name)
        check(not rows.duplicated(["image_a", "image_b"]).any(), name)
        tables[name] = vectors, rows
    return source, df, tables


def load_arrays(files, source, df):
    """Use one aligned view for every partition. No baseline feature fallback."""
    raw = {}
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            ids = pd.Index(z["image_id"].astype(str))
            check(ids.is_unique and len(ids) == len(source) and source.image_id.isin(ids).all(), path)
            loc = ids.get_indexer(df.image_id)
            for key in WIDTHS.keys() & set(z.files):
                check(key not in raw, f"Duplicate feature {key}")
                a = z[key]
                check(a.shape == (len(ids), WIDTHS[key]) and a.dtype.kind == "f", (path, key, a.shape))
                check(np.isfinite(a).all(), (path, key))
                raw[key] = np.ascontiguousarray(a[loc], dtype=np.float32)
    check(raw.keys() == WIDTHS.keys(), f"Missing features: {WIDTHS.keys() - raw.keys()}")
    return raw, torch.from_numpy(np.stack([raw[k] for k in DINO], axis=1))


def config(view, fold, threads, feature_file):
    return {
        "view": view, "fold": fold, "heldout": sorted(FOLDS[fold]), "seeds": list(SEEDS),
        "cpu_threads": threads, "device": "cpu", "features": WIDTHS, "dino_order": DINO,
        "feature_sha256": arc.digest(feature_file), "inputs": digests(LEGACY / fold, FILES),
        "release": digests(arc.BUNDLE, ["images.csv", "test.csv"]),
        "code": digests(ROOT, CODE),
        "versions": {m.__name__: str(m.__version__) for m in (np, pd, pa, torch, sklearn, scipy, joblib)},
        "modes": {"locked": "legacy fold formulae", "search": "forward search on three training banks"},
        "threshold": "max validation Youden J; highest cutoff on ties",
    }


def bank(folder, seed, split):
    table = pd.read_parquet(folder / f"{seed}_{split}.parquet", engine="pyarrow", use_threads=False)
    check(table.shape == (LENGTH[split], 111) and table.columns.is_unique, (seed, split, table.shape))
    check(sum(k.startswith("old_") for k in table) == 94, "Wrong bank schema")
    check(np.isfinite(table.values).all(), (seed, split))
    return table


def available(marker, token):
    if not marker.exists():
        return False
    record = get(marker)
    check(record["config"] == token, f"{marker} belongs to a different configuration")
    for fn, expected in record["files"].items():
        path = marker.parent / fn
        check(path.is_file() and arc.digest(path) == expected, f"Corrupted completed stage: {path}")
    return True


def commit(marker, token, files, **other):
    emit(marker, {"config": token, "files": digests(marker.parent, files), **other})


def banks(out, cfg, token, feature_file, source, df, tables):
    pending = [seed for seed in SEEDS if not available(out / f"bank_done_{seed}.json", token)]
    if not pending:
        return
    raw, x = load_arrays([feature_file], source, df)
    check(arc.digest(feature_file) == cfg["feature_sha256"], "View changed during loading")
    for seed in pending:
        stage = out / f".bank_{seed}"
        stage.mkdir(exist_ok=True)
        print("Compute 111 columns", cfg["view"], cfg["fold"], seed, flush=True)
        arc.compute(df, raw, x, tables[f"train_{seed}"][0], tables["val"][0], tables["test"][0],
                    seed, out, stage)
        folds = get(stage / f"folds_{seed}.json")
        check(sum(f["pairs"] for f in folds) == LENGTH["train"], "Incomplete cross-fitting")
        columns = bank(stage, seed, "train").columns
        for split in ("val", "test"):
            check(columns.equals(bank(stage, seed, split).columns), "Column order differs")
        names = [f"{seed}_{k}.parquet" for k in LENGTH] + [f"folds_{seed}.json", f"arc_{seed}.pt"]
        for filename in names:
            (stage / filename).replace(out / filename)
        commit(out / f"bank_done_{seed}.json", token, names)
        gc.collect()


def recipes(folder, training, y):
    result = {"locked": get(folder / "locked.json")["recipe"], "search": arc.search(training, y)}
    for mode, recipe in result.items():
        check(recipe["count"] == 1953 and len(set(recipe["selected"])) == len(recipe["selected"]) == 16, mode)
    return result


def evaluate(model, table, cols):
    scores = model.decision_function(arc.design(table, cols))
    check(np.isfinite(scores).all(), "Nonfinite scores")
    return scores


def write_scores(path, rows, scores, threshold):
    frame = rows.assign(score=scores, prediction=(scores >= threshold).astype(int))
    tmp = path.with_name(path.name + ".part")
    frame.to_csv(tmp, index=False, lineterminator="\n")
    check(pd.read_csv(tmp, float_precision="round_trip").equals(frame), f"CSV mismatch: {path}")
    tmp.replace(path)
    return arc.measure(rows.label.to_numpy(), scores, threshold)


def fit_heads(out, legacy, tables, token):
    marker = out / "selection_done.json"
    if available(marker, token):
        return get(out / "selection.json")
    train = {s: bank(out, s, "train") for s in SEEDS}
    y = {s: tables[f"train_{s}"][0][2] for s in SEEDS}
    if not available(out / "recipes_done.json", token):
        emit(out / "recipes.json", recipes(legacy, train, y))
        commit(out / "recipes_done.json", token, ["recipes.json"])
    plans = {}
    files = ["recipes.json", "recipes_done.json", "selection.json"]
    for mode, recipe in get(out / "recipes.json").items():
        cols = recipe["selected"]
        plan = {"recipe": recipe, "thresholds": {}, "weights": {}, "validation": {}}
        stamp = fingerprint([token, mode, cols])
        for seed in SEEDS:
            stem = f"{mode}_{seed}"
            model = out / f"{stem}.joblib"
            pred = out / f"{stem}_val.csv"
            done = out / f"{stem}_fit.json"
            if not available(done, stamp):
                clf = arc.classify("lr").fit(arc.design(train[seed], cols), y[seed])
                temp = out / (model.name + ".part")
                joblib.dump(clf, temp)
                temp.replace(model)
                scores = evaluate(joblib.load(model), bank(out, seed, "val"), cols)
                threshold = float(arc.validation_threshold(tables["val"][0][2], scores))
                stats = write_scores(pred, tables["val"][1], scores, threshold)
                commit(done, stamp, [model.name, pred.name], threshold=threshold, metrics=stats)
                print("Validation", stem, stats["accuracy"], "threshold", threshold, flush=True)
            record = get(done)
            plan["thresholds"][str(seed)] = record["threshold"]
            plan["weights"][str(seed)] = record["files"][model.name]
            plan["validation"][str(seed)] = record["metrics"]
            files.extend([model.name, pred.name, done.name])
        plans[mode] = plan
        emit(out / f"{mode}.json", plan)
        files.append(f"{mode}.json")
    # Both modes, all seeds, and every validation cutoff are fixed before test scoring.
    emit(out / "selection.json", plans)
    commit(marker, token, files)
    return plans


def score_tests(out, plans, token, tables):
    rows = []
    files = list(get(out / "selection_done.json")["files"]) + ["selection_done.json"]
    for seed in SEEDS:
        files += list(get(out / f"bank_done_{seed}.json")["files"]) + [f"bank_done_{seed}.json"]
        test = bank(out, seed, "test")
        for mode, plan in plans.items():
            stem = f"{mode}_{seed}"
            path = out / f"{stem}_test.csv"
            marker = out / f"{stem}_test.json"
            stamp = fingerprint([token, mode, seed, plan])
            if not available(marker, stamp):
                model = out / f"{stem}.joblib"
                check(arc.digest(model) == plan["weights"][str(seed)], model)
                score = evaluate(joblib.load(model), test, plan["recipe"]["selected"])
                cut = plan["thresholds"][str(seed)]
                stats = write_scores(path, tables["test"][1], score, cut)
                commit(marker, stamp, [path.name], metrics=stats)
                print("Test", stem, stats["accuracy"], stats["auc"], flush=True)
            for split, stats in (("val", plan["validation"][str(seed)]), ("test", get(marker)["metrics"])):
                rows.append({"mode": mode, "seed": seed, "split": split, **stats})
            files.extend([path.name, marker.name])
    temp = out / "metrics.csv.part"
    pd.DataFrame(rows).to_csv(temp, index=False, lineterminator="\n")
    temp.replace(out / "metrics.csv")
    return files + ["config.json", "metrics.csv"]


def fit(view, fold, threads, stage):
    path = HERE / "features" / (view + ".npz")
    check(path.is_file(), f"Missing view cache: {path}")
    out = HERE / "models" / view / fold
    out.mkdir(parents=True, exist_ok=True)
    with exclusive(out):
        cfg = config(view, fold, threads, path)
        token = fingerprint(cfg)
        if (out / "config.json").exists():
            check(get(out / "config.json") == cfg, f"Changed code, inputs or execution settings: {out}")
        else:
            emit(out / "config.json", cfg)
        if available(out / "done.json", token):
            print("Already verified", view, fold, flush=True)
            return
        source, df, tables = layout(fold)
        banks(out, cfg, token, path, source, df, tables)
        if stage == "banks":
            return
        plans = fit_heads(out, LEGACY / fold, tables, token)
        if stage == "selection":
            return
        files = score_tests(out, plans, token, tables)
        check(cfg == config(view, fold, threads, path), "Inputs changed during execution")
        commit(out / "done.json", token, files, view=view, fold=fold, modes=list(MODES), seeds=list(SEEDS))
        print("DONE", view, fold, flush=True)


def verify_legacy(fold):
    """Exercise input alignment, recipe search and stored model scoring without fitting any new head."""
    legacy = LEGACY / fold
    source, df, tables = layout(fold)
    inputs = [arc.BUNDLE / "features.npz", LEGACY / "classic.npz"]
    expected = get(legacy / "config.json")["sha256"]
    for path in inputs:
        check(arc.digest(path) == expected[path.name], path)
    raw, x = load_arrays(inputs, source, df)
    del raw
    train = {s: bank(legacy, s, "train") for s in SEEDS}
    y = {s: tables[f"train_{s}"][0][2] for s in SEEDS}
    both = recipes(legacy, train, y)
    cols = both["locked"]["selected"]
    check(cols == both["search"]["selected"], f"Legacy recipe differs: {fold}")
    lock = get(legacy / "locked.json")
    for seed in SEEDS:
        model = joblib.load(legacy / f"fusion_{seed}.joblib")
        state = torch.load(legacy / f"arc_{seed}.pt", map_location="cpu", weights_only=True)
        threshold = lock["thresholds"][str(seed)]
        errors = []
        for split, filename in (("val", f"val_{seed}.csv"), ("test", f"{seed}.csv")):
            (a, b, labels), pairs = tables[split]
            cache = bank(legacy, seed, split)
            regenerated = merge(pair_features(state, x, a, b))
            diff = np.abs((cache[regenerated.columns] - regenerated).values).max()
            check(diff < 2e-5, (fold, seed, split, "projection", diff))
            scores = evaluate(model, cache, cols)
            if split == "val":
                check(abs(arc.validation_threshold(labels, scores) - threshold) < 1e-10, "Wrong threshold")
            saved = pd.read_csv(legacy / filename, float_precision="round_trip")
            check(saved[pairs.columns].equals(pairs), "Pair order mismatch")
            check(np.array_equal(scores >= threshold, saved.prediction), "Prediction mismatch")
            errors.append(float(np.max(np.abs(scores - saved.score.values))))
        check(max(errors) < 1e-10, (fold, seed, errors))
        print("Verified legacy", fold, seed, "16 formulae matched; max score error", max(errors), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=str.upper, choices=list("ABCDEF"))
    parser.add_argument("--fold", type=str.upper, choices=list(FOLDS))
    parser.add_argument("--threads", type=int, choices=(2, 3), default=3)
    parser.add_argument("--stage", choices=("banks", "selection", "all"), default="all")
    parser.add_argument("--verify-legacy", action="store_true")
    args = parser.parse_args()
    if not args.verify_legacy and (not args.view or not args.fold):
        parser.error("--view and --fold are required for fitting")
    if args.verify_legacy and args.view:
        parser.error("--verify-legacy is independent of --view")
    check(__debug__ and tuple(arc.SEEDS) == SEEDS, "Use Python without -O and the original seed list")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(args.threads)
    pa.set_io_thread_count(1)
    start = time.monotonic()
    with threadpool_limits(limits=args.threads):
        if args.verify_legacy:
            for fold in ([args.fold] if args.fold else FOLDS):
                verify_legacy(fold)
                gc.collect()
        else:
            fit(args.view, args.fold, args.threads, args.stage)
    print("Elapsed", round(time.monotonic() - start, 2), "seconds", flush=True)


if __name__ == "__main__":
    main()

