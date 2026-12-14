"""CPU experiment entry points. Run from the project root with -m bambooscribe.experiment."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .features import VERSION, classic_features
from .model import ImageReducer, VerificationModel, measure, validation_threshold

DEFAULT_CACHE = Path("artifacts/features/classic.npz")
CLASSIC = ("hog", "lbp", "shape")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_table(path):
    # IDs can start with zero. Never allow a CSV parser to infer numeric IDs.
    return (pd.read_parquet(path) if path.suffix == ".parquet" else
            pd.read_csv(path, dtype=str, keep_default_na=False))


def table_ids(values):
    if pd.isna(values).any():
        raise ValueError("Missing identifiers in manifest")
    values = np.asarray(values, dtype=str)
    if np.any(values == ""):
        raise ValueError("Empty identifier in manifest")
    return values


def extract(args):
    table = read_table(args.images)
    ids, splits = table_ids(table["image_id"]), table_ids(table["split"])
    if len(set(ids)) != len(ids) or set(splits) != {"train", "val", "test"}:
        raise ValueError("Image manifest requires unique IDs and train, val, test rows")
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(classic_features, table["path"], chunksize=12))
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Nonfinite descriptor")
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    temp = args.cache.with_suffix(".tmp.npz")
    writers = table_ids(table.scribe_id) if "scribe_id" in table else np.array([], dtype=str)
    np.savez(temp, **arrays, image_ids=ids, splits=splits, scribes=writers)
    os.replace(temp, args.cache)
    write_json(args.cache.with_suffix(".json"), dict(feature_version=VERSION,
               image_manifest=str(args.images), manifest_sha256=digest(args.images),
               cache_sha256=digest(args.cache), seconds=time.perf_counter()-started, jobs=args.jobs,
               dimensions={k:v.shape[1] for k,v in arrays.items()}, images=len(ids)))
    print(f"Extracted {len(ids)} images to {args.cache}", flush=True)


class FeatureCache:
    def __init__(self, args):
        self.arrays = {}
        self.files = {}
        with np.load(args.cache, allow_pickle=False) as file:
            self.ids = file["image_ids"].astype(str)
            self.splits = file["splits"].astype(str)
            self.writers = file["scribes"].astype(str)
            self.arrays = {k:file[k] for k in (*CLASSIC, "background")}
        self.files["classic"] = digest(args.cache)
        self.extra = []
        for entry in args.embedding:
            name, path = entry.split("=", 1)
            if not name.isidentifier() or name in (*self.arrays, "classic"):
                raise ValueError(f"Invalid embedding name {name}")
            with np.load(path, allow_pickle=False) as file:
                other = pd.Index(file["image_ids"].astype(str))
                mapping = other.get_indexer(self.ids)
                if not other.is_unique or (mapping < 0).any():
                    raise ValueError(f"Missing or duplicated {name} embedding IDs")
                vectors = file["vectors"]
                if vectors.ndim != 2 or len(vectors) != len(other) or not np.isfinite(vectors).all():
                    raise ValueError(f"Invalid embedding shape or values in {path}")
                self.arrays[name] = vectors[mapping].astype(np.float32)
            self.extra.append(name)
            self.files[name] = digest(path)

    def batch(self, split, manifest):
        selected = self.splits == split
        ids = pd.Index(self.ids[selected])
        images = {k:v[selected] for k,v in self.arrays.items()}
        pairs = read_table(manifest).copy()
        for col in ("pair_id", "image_a", "image_b"):
            pairs[col] = table_ids(pairs[col])
        # Cast only exact class labels. Do not truncate floats to integers.
        if not pairs.label.astype(str).isin(["0", "1"]).all():
            raise ValueError("Pair labels must be exactly 0 or 1")
        y = pairs.label.astype(int).to_numpy()
        a = ids.get_indexer(pairs.image_a)
        b = ids.get_indexer(pairs.image_b)
        if (a < 0).any() or (b < 0).any():
            raise ValueError(f"{manifest} contains IDs outside {split}")
        keys = np.minimum(a, b).astype(np.int64)*len(ids) + np.maximum(a, b)
        if (a == b).any() or len(set(keys)) != len(keys) or not pairs.pair_id.is_unique:
            raise ValueError(f"Duplicate pair, pair_id or self pair in {manifest}")
        if set(y) != {0, 1}:
            raise ValueError(f"{manifest} requires both labels")
        if len(self.writers):
            writers = self.writers[selected]
            if not np.array_equal(writers[a] == writers[b], y.astype(bool)):
                raise ValueError("Pair labels disagree with writer annotations")
        return images, a, b, y, pairs


def candidates(extra):
    listing = [
        ("B0_majority", ("hog",), "majority", False),
        ("B1_hog_cos", ("hog",), "cosine", False),
        ("B1_hog_euclidean", ("hog",), "euclidean", False),
        ("B2_hog_svm", ("hog",), "svm", False),
        ("B3_classic_svm", CLASSIC, "svm", False),
        ("B4_classic_logistic", CLASSIC, "logistic", False),
        ("M2_kissme_distance", CLASSIC, "kissme", True),
        ("E2_classic_kissme_svm", CLASSIC, "svm", True),
        ("B8_background_svm", ("background",), "svm", False),
    ]
    for name in extra:
        listing.extend([(name + "_svm", (name,), "svm", False),
                        ("fusion_" + name + "_svm", (*CLASSIC,name), "svm", False)])
    return listing


def record(path, pairs, scores, threshold):
    out = pairs[["pair_id","image_a","image_b","label"]].copy()
    out["score"], out["prediction"] = scores, (scores>=threshold).astype(int)
    out.to_parquet(path, index=False)


def run_dir(args):
    return args.output / f"seed-{args.seed}"


def fit(args):
    directory = run_dir(args)
    if (directory/"locked_runs.json").exists():
        raise FileExistsError(f"Selection already locked in {directory}; use a fresh output directory.")
    cache = FeatureCache(args)
    train, ia, ib, y, _ = cache.batch("train", args.train_pairs)
    valid, va, vb, yv, vpairs = cache.batch("val", args.val_pairs)
    if len(vpairs) == 0:
        raise ValueError("Empty validation manifest")
    models, reducers = {}, {}
    family_set = getattr(args, 'family_set', 'all')
    planned = candidates(cache.extra)
    if family_set == 'frozen':
        planned = [row for row in planned if any(f in cache.extra for f in row[1])]
        if not planned:
            raise ValueError('--family-set frozen requires an embedding file')
    if family_set == 'metric':
        planned = [row for row in planned if row[0] == 'E2_classic_kissme_svm']
    for name, families, kind, use_metric in planned:
        started = time.perf_counter()
        best_key, best_model = None, None
        history = []
        if kind not in ("majority","cosine","euclidean") and families not in reducers:
            reducers[families] = ImageReducer(families, args.components).fit(train)
        for c in (args.c if kind in ("svm","logistic") else [1.]):
            model = VerificationModel(families, kind, c, use_metric)
            model.fit(train, ia, ib, y, reducer=reducers.get(families))
            scoring_start = time.perf_counter()
            scores = model.score(valid, va, vb)
            val_seconds = time.perf_counter()-scoring_start
            threshold = 0.5 if kind == "majority" else validation_threshold(yv, scores)
            result = measure(yv, scores, threshold)
            history.append({"C": c, **result})
            key = (result["balanced_accuracy"], result["auc"], -c)
            if best_key is None or key > best_key:
                best_key, best_model = key, model
                saved_scores, saved_metrics, saved_seconds = scores, result, val_seconds
                model.threshold = threshold
        target = directory/name
        target.mkdir(parents=True, exist_ok=True)
        model_path = target/"model.joblib"
        joblib.dump(best_model, model_path, compress=3)
        record(target/"val_predictions.parquet", vpairs, saved_scores, best_model.threshold)
        entry = dict(validation=saved_metrics, c=best_model.c, families=list(families),
                     model_sha256=digest(model_path), model_bytes=model_path.stat().st_size,
                     fit_select_seconds=time.perf_counter()-started, val_score_seconds=saved_seconds,
                     search=history)
        if best_model.metric is not None:
            entry["metric_rank"] = best_model.metric.factor.shape[1]
            entry["metric_eigenvalues"] = best_model.metric.eigenvalues.tolist()
        write_json(target/"val_metrics.json", entry)
        models[name] = entry
        print(f"{name} val AUC={saved_metrics['auc']:.4f} BA={saved_metrics['balanced_accuracy']:.4f}", flush=True)
    def choose(names):
        return max(names, key=lambda n:(models[n]["validation"]["balanced_accuracy"],
                                       models[n]["validation"]["auc"]))
    classic_names = [n for n in ("B2_hog_svm", "B3_classic_svm", "E2_classic_kissme_svm") if n in models]
    classic = choose(classic_names) if classic_names else None
    allowed = [n for n, _, k, _ in planned
               if k == "svm" and any(f in cache.extra for f in models[n]["families"])]
    git = subprocess.run(["git","rev-parse","HEAD"], capture_output=True, text=True)
    source_sha256 = {p.name:digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    write_json(directory/"locked_runs.json", dict(selected_classic=classic,
               selected_frozen=choose(allowed) if allowed else None, models=models, cache_sha256=cache.files,
               train_pairs_sha256=digest(args.train_pairs), val_pairs_sha256=digest(args.val_pairs),
               train_pairs=str(args.train_pairs), val_pairs=str(args.val_pairs),
               pair_seed=args.seed, components=args.components, c_grid=args.c, feature_version=VERSION,
               source_sha256=source_sha256, git_commit=git.stdout.strip() if git.returncode==0 else None,
               platform=platform.platform(), selection="validation balanced accuracy, then ROC-AUC, then lower C"))


def test_locked(args):
    directory = run_dir(args)
    lock_path = directory/"locked_runs.json"
    lock = json.loads(lock_path.read_text())
    cache = FeatureCache(args)
    if lock["cache_sha256"] != cache.files:
        raise ValueError("Feature cache differs from validation lock")
    if not args.evaluation.isidentifier():
        raise ValueError("Invalid evaluation identifier")
    images, a, b, y, pairs = cache.batch("test", args.test_pairs)
    output = directory/args.evaluation
    if output.exists():
        raise FileExistsError(f"Evaluation already exists in {output}")
    summary = {}
    stage = directory / (".evaluating-" + args.evaluation)
    stage.mkdir(exist_ok=True)
    for name, entry in lock["models"].items():
        path = directory/name/"model.joblib"
        if digest(path) != entry["model_sha256"]:
            raise ValueError("Model differs from validation lock")
        model = joblib.load(path)
        start = time.perf_counter()
        scores = model.score(images, a, b)
        seconds = time.perf_counter()-start
        threshold = entry["validation"]["threshold"]
        result = measure(y, scores, threshold)
        result["score_seconds"] = seconds
        if model.classifier is not None:
            result["accuracy_at_zero"] = float(np.mean((scores>=0) == y))
        summary[name] = result
        record(stage/(name+"_predictions.parquet"), pairs, scores, threshold)
    write_json(stage/"metrics.json", dict(models=summary, test_pairs=str(args.test_pairs),
               test_pairs_sha256=digest(args.test_pairs), validation_lock_sha256=digest(lock_path)))
    os.replace(stage, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    features = cmds.add_parser("features")
    features.add_argument("--images", required=True, type=Path)
    features.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    fit_parser = cmds.add_parser("train")
    fit_parser.add_argument("--train-pairs", type=Path, required=True)
    fit_parser.add_argument("--val-pairs", type=Path, required=True)
    fit_parser.add_argument("--family-set", choices=["all","frozen","metric"], default="all")
    fit_parser.add_argument("--components", type=int, default=32)
    fit_parser.add_argument("--c", nargs="+", type=float, default=[1.0, 10.0])
    test = cmds.add_parser("test")
    test.add_argument("--test-pairs", type=Path, required=True)
    test.add_argument("--evaluation", default="test_balanced")
    for p in (features, fit_parser, test):
        p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    for p in (fit_parser, test):
        p.add_argument("--embedding", action="append", default=[], metavar="NAME=FILE.npz")
        p.add_argument("--seed", required=True, type=int)
        p.add_argument("--output", type=Path, default=Path("results/strict"))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        {"features":extract, "train":fit, "test":test_locked}[args.command](args)


if __name__ == "__main__":
    main()
