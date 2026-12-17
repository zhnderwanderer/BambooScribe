"""Recover original CHUBS-15k primary predictions from the pinned local Git objects."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["GIT_NO_LAZY_FETCH"] = "1"
os.environ["GIT_OPTIONAL_LOCKS"] = "0"
for lib in ("OMP", "MKL", "OPENBLAS", "BLIS", "NUMEXPR"):
    os.environ[lib + "_NUM_THREADS"] = "2"
os.environ["OMP_THREAD_LIMIT"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

DEST = Path(__file__).resolve().parent
REV = "85ec07059a6953d50489d561a9f388fc26faa26b"
SOURCE = "results/arc15k/"
MODEL = "mix_25_fusion_efe16_lr"
SEEDS = {42: 2262, 123: 2266, 2026: 2256}
TEST_SHA = "e0277e37826625e3750c8606e82553ad0178c3df0b973bef8916a1263db49765"
KEYS = ["pair_id", "image_a", "image_b", "label"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(repo, filename):
    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "gc.auto=0", "show", f"{REV}:BambooScribe/{SOURCE}{filename}"]
    )


def reconstruct(repo, test):
    manifest = json.loads(load(repo, "test_files.json"))
    files = {}
    for name in ("lock.json", "scores.parquet", "test.csv"):
        raw = load(repo, name)
        require(hashlib.sha256(raw).hexdigest() == manifest[SOURCE + name], f"Git digest mismatch {name}")
        files[name] = raw
    lock = json.loads(files["lock.json"])
    require(lock["winner"] == MODEL, "Original selected model has changed")
    recorded = pd.read_csv(io.BytesIO(files["test.csv"]), float_precision="round_trip")
    recorded = recorded.set_index(["name", "seed"], verify_integrity=True)
    columns = KEYS + [f"{MODEL}_{s}" for s in SEEDS]
    scores = pq.read_table(io.BytesIO(files["scores.parquet"]), columns=columns, use_threads=False)
    scores = scores.to_pandas(use_threads=False)
    require(hashlib.sha256(test.read_bytes()).hexdigest() == TEST_SHA, "Release pair manifest hash mismatch")
    pairs = pd.read_csv(test)
    require(len(pairs) == 2400 and pairs.label.sum() == 1200, "Unexpected test set")
    require(pairs.pair_id.is_unique and (pairs.image_a < pairs.image_b).all(), "Repeated or reversed pairs")
    for pid, a, b, y in pairs.itertuples(index=False, name=None):
        expected = hashlib.sha256(json.dumps([a, b], ensure_ascii=False).encode()).hexdigest()[:24]
        require(expected == pid and y in (0, 1), f"Invalid id or label {pid}")
    # Compare by position. Sorting or joining could conceal endpoint or row changes.
    require(scores[KEYS].equals(pairs), "Pair IDs, order, directed endpoints, or labels differ")
    restored = {}
    for seed, count in SEEDS.items():
        key = f"{MODEL}_{seed}"
        threshold = lock["thresholds"][key]
        baseline = recorded.loc[MODEL, seed]
        require(baseline.threshold == threshold, f"Wrong locked threshold {seed}")
        value = scores[key].to_numpy()
        require(np.isfinite(value).all(), f"Invalid scores {seed}")
        pred = (value >= threshold).astype(np.int64)
        correct = int(np.count_nonzero(pred == pairs.label.to_numpy()))
        auc = float(roc_auc_score(pairs.label, value))
        require(correct == count and correct / len(pairs) == baseline.accuracy, f"Accuracy mismatch {seed}")
        require(abs(auc - baseline.auc) < 1e-14, f"AUC mismatch {seed}")
        restored[seed] = pairs.assign(score=value, prediction=pred)
        print(f"{seed} threshold={threshold:.16g} correct={correct}/2400 AUC={auc:.15f}")
    for seed, frame in restored.items():
        path = DEST / f"{seed}.csv"
        frame.to_csv(path, index=False, lineterminator="\n")
        verified = pd.read_csv(path, float_precision="round_trip")
        require(verified.equals(frame), f"Lossy score export {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--test", type=Path, default=DEST.parents[1] / "assets/bundle/test.csv")
    args = parser.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    with threadpool_limits(limits=2):
        reconstruct(args.repo, args.test)

