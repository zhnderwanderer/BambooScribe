"""Replay the saved pair classifiers on CPU. Run with python -B verify_arc.py.

Default mode also rebuilds the 17 ArcFace columns from the frozen encoder and
each final projection head. The 94 EFE columns are the archived pair features.
--scores-only needs neither torch nor features.npz nor arc_*.pt.
Only load trusted, locally trained joblib models.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for name in ("OMP", "OPENBLAS", "MKL", "BLIS", "NUMEXPR"):
    os.environ[f"{name}_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["OMP_THREAD_LIMIT"] = "2"

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FEATURES = ROOT / "assets/bundle/features.npz"
OUT = ROOT / "deliverables/arc_replay.csv"
VERSIONS = ("mined", "propagated", "merged")
SEEDS = (42, 123, 2026)
MODELS = ("fusion_16_lr", "efe_16_svm")
FOLDS = {"val": 1200, "test": 2400, "shared_test": 2400}
BASE = ["pair_id", "image_a", "image_b", "label"]
BLOCKS = "o_avg3 o_avg6 o_avg9 o_std3 o_std6 o_cls6 o_cls9 b_avg6 b_avg9".split()
SCORE_TOL = 1e-10
HEAD_TOL = 2e-5


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=False)


def metadata(path):
    return json.loads(path.read_text(encoding="utf8"))


def max_error(a, b):
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    check(x.shape == y.shape, f"Shape mismatch {x.shape}, {y.shape}")
    return float(np.max(np.abs(x - y)))


def design(bank, recipe):
    """Evaluate only the flat operations used in the locked feature lists."""
    check(len(set(recipe)) == len(recipe) == 16, recipe)
    arrays = []
    for item in recipe:
        if item in bank:
            value = bank[item].to_numpy()
        else:
            op, fields = item[:-1].split("(")
            args = [bank[col].to_numpy(dtype=float) for col in fields.split(",")]
            if op == "rel":
                a, b = args
                denominator = np.abs(a) + np.abs(b)
                value = np.divide(np.abs(a - b), denominator, out=np.zeros_like(a), where=denominator > 0)
            elif op == "gap":
                value = np.abs(args[0] - args[1])
            else:
                value = {"sq": np.square, "sqrt": np.sqrt, "mul": np.multiply}[op](*args)
        arrays.append(value)
    return np.column_stack(arrays)


def pair_tables(folder, config):
    check(digest(folder / "manifest.json") == config["bank_inputs"], folder)
    hashes = metadata(folder / "manifest.json")["files"]
    for key in ("images", *FOLDS):
        check(digest(folder / f"{key}.csv") == hashes[f"{key}.csv"], key)
    images = read(folder / "images.csv").set_index("image_id", verify_integrity=True)
    check(images.groupby("slip_id").split.nunique().max() == 1, "Split overlap")
    tables = {}
    for key, n in FOLDS.items():
        table = read(folder / f"{key}.csv")
        check(len(table) == n and table.pair_id.is_unique and list(table) == BASE, key)
        a = images.loc[table.image_a]
        b = images.loc[table.image_b]
        split = "val" if key == "val" else "test"
        check(a.split.eq(split).all() and b.split.eq(split).all(), key)
        equal = a.scribe_id.values == b.scribe_id.values
        check(np.array_equal(equal, table.label) and equal.sum() == n // 2, key)
        tables[key] = table
    return images, tables


def projection_state(path, images, features):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    train = np.flatnonzero(images.split.values == "train")
    count = images.iloc[train].scribe_id.nunique()
    shapes = {"mean": (9, 384), "proj": (64, 3456), "centers": (count, 64)}
    for field, shape in shapes.items():
        x = state[field]
        check(tuple(x.shape) == shape and torch.isfinite(x).all(), (path, field))
    check(max_error(state["centers"].norm(dim=1).numpy(), np.ones(count)) < 1e-5, path)
    err = max_error(features[train].mean(0).numpy(), state["mean"].numpy())
    check(err < 5e-5, (path, "training mean", err))
    return state


def projected_columns(state, features, images, pairs):
    """Reconstruct the original CPU head and all 17 pre-selection pair statistics."""
    import torch
    import torch.nn.functional as F

    a = images.index.get_indexer(pairs.image_a)
    b = images.index.get_indexer(pairs.image_b)
    ids, inverse = np.unique(np.r_[a, b], return_inverse=True)
    i, j = inverse.reshape(2, -1)
    with torch.inference_mode():
        x = F.normalize(features[ids] - state["mean"], dim=2).flatten(1)
        z = F.normalize(F.linear(x, state["proj"]))
        responses = z @ state["centers"].T
        p = (20 * responses).softmax(1).numpy()
        softer = (5 * responses).softmax(1).numpy()
        z, raw = z.numpy(), responses.numpy()
    left, right = p[i], p[j]
    cross = left * right
    u, v = left.max(1), right.max(1)
    conf = (raw.max(1) + 1) / 2
    fields = {
        "mix_overlap": ((z[i] * z[j]).sum(1) + 1) / 2,
        "head_overlap": np.minimum(left, right).sum(1) / np.maximum(np.maximum(left, right).sum(1), 1e-9),
        "head_shared": cross.max(1),
        "head_common_peak": cross.max(1) / np.maximum(u * v, 1e-9),
        "head_min_peak": np.minimum(u, v),
        "head_max_peak": np.maximum(u, v),
        "head_peak_gap": np.abs(u - v),
        "head_affinity": np.sqrt(cross).sum(1) / np.maximum(np.sqrt(left.sum(1) * right.sum(1)), 1e-9),
        "head_agreement": (left.argmax(1) == right.argmax(1)).astype(float),
        "head_sharp": (cross * cross).sum(1)
        / np.maximum(np.linalg.norm(left * left, axis=1) * np.linalg.norm(right * right, axis=1), 1e-9),
        "mix_cos": cross.sum(1),
        "head_soft": (softer[i] * softer[j]).sum(1),
        "head_soft_overlap": np.minimum(softer[i], softer[j]).sum(1),
        "mix_min_peak": np.minimum(conf[i], conf[j]),
        "mix_max_peak": np.maximum(conf[i], conf[j]),
        "head_dist": np.abs(raw[i] - raw[j]).mean(1) / 2,
        "mix_shared": (np.minimum(raw[i], raw[j]).max(1) + 1) / 2,
    }
    return pd.DataFrame(fields).clip(0, 1)


def validation_cutoff(labels, scores):
    fpr, tpr, cutoffs = roc_curve(labels, scores, drop_intermediate=False)
    cutoffs[0] = np.nextafter(np.max(scores), np.inf, dtype=np.float64)
    return float(cutoffs[np.argmax(tpr - fpr)])


def replay(version, feature_hash):
    folder = ROOT / "datasets" / version
    out = ROOT / "outputs" / version / "arc"
    config = metadata(out / "config.json")
    check(config["name"] == version and tuple(config["seeds"]) == SEEDS, version)
    images, labels = pair_tables(folder, config)
    selection = metadata(out / "selection.json")
    metrics = read(out / "metrics.csv").set_index(["model", "seed", "split"], verify_integrity=True)
    if feature_hash:
        import torch

        check(feature_hash == config["encoder_cache"], "Frozen feature hash mismatch")
        with np.load(FEATURES, allow_pickle=False) as archive:
            index = pd.Index(archive["image_id"])
            indices = index.get_indexer(images.index)
            check(index.is_unique and indices.min() >= 0, version)
            features = torch.from_numpy(np.stack([archive[k][indices] for k in BLOCKS], axis=1))

    for seed in SEEDS:
        classifiers = {}
        projection_cutoff = None
        for tag in MODELS:
            weights = out / f"{tag}_{seed}.joblib"
            expected = selection[tag]["validation"][str(seed)]["weights"]
            check(digest(weights) == expected, weights)
            classifiers[tag] = joblib.load(weights)
        if feature_hash:
            head = out / f"arc_{seed}.pt"
            state = projection_state(head, images, features)
            head_hash = digest(head)
        for part, splits in (("val", ["val"]), ("test", ["test", "shared_test"])):
            bank_path = out / f"{seed}_{part}.parquet"
            bank = pd.read_parquet(bank_path, engine="pyarrow", use_threads=False)
            bank_hash = digest(bank_path)
            pairs = pd.concat([labels[k] for k in splits], ignore_index=True)
            check(bank.shape == (len(pairs), 111) and np.isfinite(bank.values).all(), bank_path)
            old = bank.filter(regex="^old_").rename(columns=lambda c: c[4:])
            check(old.shape[1] == 94, bank_path)
            if feature_hash:
                heads = projected_columns(state, features, images, pairs)
                delta = (heads - bank[heads.columns]).abs().max(axis=1)
                check(np.isfinite(delta).all() and delta.max() < HEAD_TOL, (head, part, delta.max()))
                regenerated = bank.copy()
                regenerated[heads.columns] = heads

            for tag, clf in classifiers.items():
                lock = selection[tag]["validation"][str(seed)]
                recipe = selection[tag]["recipe"]["selected"]
                threshold = lock["threshold"]
                fusion = tag == "fusion_16_lr"
                scores = clf.decision_function(design(bank if fusion else old, recipe))
                if fusion and feature_hash:
                    rebuilt = clf.decision_function(design(regenerated, recipe))
                start = 0
                for split in splits:
                    key = tag, seed, split
                    reference_path = out / f"{tag}_{seed}_{split}.csv"
                    reference = read(reference_path)
                    check(reference[BASE].equals(labels[split]), (reference_path, "pair order"))
                    sl = slice(start, start + FOLDS[split])
                    start = sl.stop
                    score = scores[sl]
                    prediction = (score >= threshold).astype(int)
                    truth = reference.label.to_numpy()
                    saved = reference.score.to_numpy()
                    row = metrics.loc[key]
                    err = max_error(score, saved)
                    flips = int(np.count_nonzero(prediction != reference.prediction.to_numpy()))
                    accuracy = float(np.mean(prediction == truth))
                    auc = float(roc_auc_score(truth, score))
                    check(row.n == len(score) and row.threshold == threshold, key)
                    check(abs(accuracy - row.accuracy) < SCORE_TOL and abs(auc - row.auc) < SCORE_TOL, key)
                    check(flips == 0 and err <= SCORE_TOL, (version, key, err, flips))
                    if split == "val":
                        cutoff = validation_cutoff(truth, score)
                        check(abs(cutoff - threshold) < SCORE_TOL, (version, key, cutoff, threshold))
                    detail = {
                        "dataset": version, "model": tag, "seed": seed, "split": split, "n": len(score),
                        "threshold": threshold, "accuracy": accuracy, "auc": auc,
                        "score_max_abs_error": err, "score_nonidentical": int(np.count_nonzero(score != saved)),
                        "prediction_mismatches": flips, "projection_columns": 0, "projection_max_abs_error": None,
                        "projection_score_max_abs_error": None, "projection_prediction_mismatches": None,
                        "projection_changed_ids": "", "projection_changed_ties": None,
                        "projection_changed_score_deltas": "", "projection_validation_threshold": None,
                        "projection_recalibrated_mismatches": None,
                        "joblib_sha256": lock["weights"], "bank_sha256": bank_hash, "projection_sha256": "",
                        "csv_sha256": digest(reference_path),
                    }
                    if fusion and feature_hash:
                        diff = max_error(rebuilt[sl], saved)
                        mask = (rebuilt[sl] >= threshold) != prediction
                        changes = int(mask.sum())
                        tied = int(np.count_nonzero(mask & (saved == threshold)))
                        if split == "val":
                            projection_cutoff = validation_cutoff(truth, rebuilt[sl])
                        check(projection_cutoff is not None, "No validation threshold")
                        recalibrated = int(np.count_nonzero((rebuilt[sl] >= projection_cutoff) != prediction))
                        check(diff < 1e-4, (version, key, diff))
                        detail.update(
                            projection_columns=17, projection_max_abs_error=float(delta.iloc[sl].max()),
                            projection_score_max_abs_error=diff, projection_prediction_mismatches=changes,
                            projection_changed_ids="|".join(reference.pair_id[mask]),
                            projection_changed_ties=tied,
                            projection_changed_score_deltas="|".join(map(str, (rebuilt[sl] - saved)[mask])),
                            projection_validation_threshold=projection_cutoff,
                            projection_recalibrated_mismatches=recalibrated,
                            projection_sha256=head_hash,
                        )
                    yield detail
        print(f"{version} seed {seed} checked", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-only", action="store_true", help="Skip projection reconstruction.")
    args = parser.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    feature_hash = None
    if not args.scores_only:
        import torch

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        feature_hash = digest(FEATURES)
    with threadpool_limits(limits=2):
        results = pd.DataFrame(row for name in VERSIONS for row in replay(name, feature_hash))
    check(len(results) == 54 and results.n.sum() == 108000, "Incomplete replay")
    OUT.parent.mkdir(exist_ok=True)
    for key in ("projection_prediction_mismatches", "projection_changed_ties", "projection_recalibrated_mismatches"):
        results[key] = results[key].astype("Int64")
    results.to_csv(OUT, index=False, lineterminator="\n")
    print(f"Verified {results.n.sum()} rows, max score error {results.score_max_abs_error.max():.3g}")
    if feature_hash:
        print(f"Head max error {results.projection_max_abs_error.max():.3g}")
        print(f"With regenerated heads, {int(results.projection_prediction_mismatches.sum())} changed decisions")
    print(OUT)


if __name__ == "__main__":
    main()

