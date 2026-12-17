"""Train a single ArcFace cosine head and a matched zero-margin control, on CPU."""

import os
import sys
import hashlib
import json
import time
from pathlib import Path

sys.dont_write_bytecode = True
DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TEMP"] = os.environ["TMP"] = str(DEST)
for lib in ("OMP", "MKL", "OPENBLAS", "BLIS", "NUMEXPR"):
    os.environ[lib + "_NUM_THREADS"] = "3"
os.environ["OMP_THREAD_LIMIT"] = "3"
os.environ["VECLIB_MAXIMUM_THREADS"] = "3"

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from bambooscribe.arc_head import DIM, EPOCHS, MARGIN, SCALE, encode, train_head
from bambooscribe.arc_views import KEYS
from bambooscribe.model import measure, validation_threshold

SETS = ("mined", "propagated", "merged")
SEEDS = (42, 123, 2026)
HEADS = {"arcface_cosine": MARGIN, "margin0_cosine": 0.0}
BLOCKS = ["o_" + k for k in KEYS] + ["b_avg6", "b_avg9"]
FROZEN = ROOT / "assets/bundle/features.npz"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def vectors():
    assert digest(FROZEN) == json.loads((ROOT / "gpu4060/checksums.json").read_text())["features.npz"]
    with np.load(FROZEN, allow_pickle=False) as z:
        idx = pd.Index(z["image_id"])
        x = torch.from_numpy(np.stack([z[k] for k in BLOCKS], axis=1))
    assert idx.is_unique and x.device.type == "cpu" and torch.isfinite(x).all()
    return idx, x


def inputs(idx):
    data = {}
    for name in SETS:
        src = ROOT / "datasets" / name
        manifest = json.loads((src / "manifest.json").read_text())
        for key in ("images.csv", "test.csv", "val.csv"):
            assert manifest["files"][key] == digest(src / key)
        df = pd.read_csv(src / "images.csv").set_index("image_id", verify_integrity=True)
        assert df.groupby("slip_id").split.nunique().max() == 1
        tr = df.loc[df.split == "train"]
        train_ids = idx.get_indexer(tr.index)
        assert train_ids.min() >= 0
        y, names = pd.factorize(tr.scribe_id, sort=True)
        splits = {}
        for fold, n in [("val", 1200), ("test", 2400)]:
            p = pd.read_csv(src / f"{fold}.csv")
            assert len(p) == n and p.pair_id.is_unique and (p.image_a < p.image_b).all()
            a, b = df.loc[p.image_a], df.loc[p.image_b]
            assert a.split.eq(fold).all() and b.split.eq(fold).all()
            assert np.array_equal(a.scribe_id.values == b.scribe_id.values, p.label)
            assert int(p.label.sum()) * 2 == n
            assert min(idx.get_indexer(p.image_a).min(), idx.get_indexer(p.image_b).min()) >= 0
            splits[fold] = p
        data[name] = (train_ids, y.astype("int64"), names.tolist(), splits, df)
    pooled = pd.concat([row[-1] for row in data.values()]).reset_index()
    assert pooled.groupby("image_id").split.nunique().max() == 1
    assert pooled.groupby("slip_id").split.nunique().max() == 1
    return data


def scores(state, x, idx, pairs):
    # Raw cosine on 64-D unit vectors. No EFE or other pair classifier.
    a, b = idx.get_indexer(pairs.image_a), idx.get_indexer(pairs.image_b)
    ids, inverse = np.unique(np.r_[a, b], return_inverse=True)
    i, j = inverse.reshape(2, -1)
    z, _ = encode(state, x, ids)
    result = (z[i] * z[j]).sum(1).astype(np.float64)
    assert np.isfinite(result).all() and np.abs(result).max() < 1.00001
    return result


def predictions(folder, name, pairs, values, threshold):
    p = pairs.assign(score=values, prediction=(values >= threshold).astype("int64"))
    p.to_csv(folder / (name + ".csv"), index=False, lineterminator="\n")
    return measure(p.label.values, values, threshold)


def run():
    started = time.monotonic()
    idx, x = vectors()
    data = inputs(idx)
    checkpoint = {
        "features": BLOCKS, "frozen_sha256": digest(FROZEN), "torch": str(torch.__version__),
        "margin": HEADS, "seeds": SEEDS, "dim": DIM, "epochs": EPOCHS, "scale": SCALE,
        "device": "cpu", "threads": torch.get_num_threads(),
        "score": "cosine of normalized 64-dimensional embeddings",
        "threshold": "maximum validation Youden J on the fitting dataset, taking highest cutoff on ties",
        "training": "train_head on the complete train image subset with the stated seed",
        "arc_head_sha256": digest(ROOT / "bambooscribe/arc_head.py"),
        "manifest_sha256": {d: digest(ROOT / "datasets" / d / "manifest.json") for d in SETS},
    }
    save(DEST / "config.json", checkpoint)
    # Complete all supervised fits and validation cutoffs before looking at any test scores.
    for name in SETS:
        train_ids, y, groups, folds, _ = data[name]
        for seed in SEEDS:
            for model, margin in HEADS.items():
                folder = DEST / name / model / str(seed)
                folder.mkdir(parents=True, exist_ok=True)
                print("Training", name, model, seed, len(train_ids), flush=True)
                state = train_head(x, train_ids, y, seed, margin)
                assert all(v.device.type == "cpu" and torch.isfinite(v).all() for v in state.values())
                path = folder / "head.pt"
                torch.save(state, path)
                validation = folds["val"]
                values = scores(state, x, idx, validation)
                cutoff = validation_threshold(validation.label.values, values)
                val = predictions(folder, "val", validation, values, cutoff)
                save(folder / "lock.json", {
                    "dataset": name, "model": model, "seed": seed, "margin": margin,
                    "classes": groups, "train_images": len(y), "threshold": cutoff,
                    "validation": val, "weights_sha256": digest(path),
                })
                print("Validated", round(val["accuracy"], 6), f"{time.monotonic()-started:.1f}s", flush=True)

    rows = []
    for name in SETS:
        for seed in SEEDS:
            for model in HEADS:
                folder = DEST / name / model / str(seed)
                lock = json.loads((folder / "lock.json").read_text())
                path = folder / "head.pt"
                assert digest(path) == lock["weights_sha256"]
                state = torch.load(path, map_location="cpu", weights_only=True)
                cutoff = lock["threshold"]
                for panel in SETS:
                    p = data[panel][3]["test"]
                    values = scores(state, x, idx, p)
                    stats = predictions(folder, "test_" + panel, p, values, cutoff)
                    rows.append({
                        "dataset": name, "model": model, "seed": seed, "panel": panel,
                        "acc": stats["accuracy"], "auc": stats["auc"], "ba": stats["balanced_accuracy"],
                        "threshold": cutoff,
                    })
    results = pd.DataFrame(rows)
    assert len(results) == 54 and not results.duplicated(["dataset", "model", "seed", "panel"]).any()
    results.to_csv(DEST / "summary.csv", index=False, lineterminator="\n")
    print(results.groupby(["dataset", "model", "panel"])[["acc", "auc"]].mean().to_string())
    print(f"Finished in {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=3):
        run()

