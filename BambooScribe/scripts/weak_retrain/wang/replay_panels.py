"""Replay locked Wang seed 42 models on all three test panels. No fitting or threshold search."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
sys.path.insert(0, str(ROOT))
NAMES = ("mined", "propagated", "merged")
DATA = ROOT / "datasets"
OUT = ROOT / "panels"
SEED = 42

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--datasets", nargs="+", choices=NAMES, default=list(NAMES),
                        help="Models to evaluate. Every model scores all three panels.")
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from gpu4060 import run as repo

repo.DATA = ROOT / "assets" / "bundle"


def read(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def panels():
    slips, image_ids, hashes = {}, {}, {}
    tests, pairs, manifests = {}, {}, {}
    for name in NAMES:
        d = DATA / name
        m = load(d / "manifest.json")
        manifests[name] = repo.sha(d / "manifest.json")
        for fn in ("images.csv", "test.csv", "val.csv", "train_42.csv", "shared_test.csv"):
            require(repo.sha(d / fn) == m["files"][fn], f"{name}/{fn} has changed")
        require(repo.sha(d / "shared_test.csv") == repo.sha(DATA / "mined" / "test.csv"),
                f"{name}: shared test changed")
        rows = read(d / "images.csv")
        require(len(rows) == len({r["image_id"] for r in rows}) == m["n_images"], f"{name}: invalid IDs")
        for r in rows:
            s = r["split"]
            require(s in {"train", "val", "test"}, f"{name}: invalid split")
            for key, groups in (("slip_id", slips), ("image_id", image_ids), ("sha256", hashes)):
                require(groups.setdefault(r[key], s) == s, f"Split leak across datasets: {key} {r[key]}")
        test = tests[name] = {r["image_id"]: r for r in rows if r["split"] == "test"}
        q = pairs[name] = read(d / "test.csv")
        require(len(test) == m["splits"]["test"], f"{name}: invalid test size")
        require(len(q) == len({r["pair_id"] for r in q}) == 2400
                and len({tuple(sorted((r["image_a"],r["image_b"]))) for r in q}) == len(q)
                and sum(int(r["label"]) for r in q) == 1200, f"{name}: invalid test pairs")
        for r in q:
            a, b = r["image_a"], r["image_b"]
            require(a != b and a in test and b in test
                    and int(r["label"]) == int(test[a]["scribe_id"] == test[b]["scribe_id"]),
                    f"{name}: invalid pair {r['pair_id']}")
    merged = tests["merged"]
    require(len(merged) == 1631, "Expected 1631 merged test images")
    for name, subset in tests.items():
        require(all(merged.get(uid) == row for uid,row in subset.items()), f"{name}: merged rows inconsistent")
    counts = {part: sum(s == part for s in slips.values()) for part in ("train", "val", "test")}
    print("Disjoint slips across all datasets", counts, "test images", len(merged), flush=True)
    return list(merged.values()), pairs, manifests, counts


def score(z, lookup, pairs):
    a,b = np.asarray([(lookup[r["image_a"]],lookup[r["image_b"]]) for r in pairs], dtype=np.int64).T
    return -np.linalg.norm(z[a] - z[b], axis=1).astype("float64")


@torch.inference_mode()
def infer(net, images, batch, lookup, native, used_rows):
    net.eval()
    # Repeat the original inference order and batch boundaries on the training device.
    # Additional images are embedded only after the native paired and unpaired images.
    used = np.unique([lookup[r[k]] for r in native for k in ("image_a", "image_b")])
    native_rows = np.asarray([lookup[uid] for uid in used_rows])
    z = np.empty((len(images),10),dtype="float32")
    for group in (used, np.setdiff1d(native_rows,used), np.setdiff1d(np.arange(len(images)),native_rows)):
        for i in range(0,len(group),batch):
            ids = group[i:i+batch]
            z[ids] = net(repo.batch(images,ids)).float().cpu().numpy()
    require(z.shape == (1631,10) and np.isfinite(z).all(), "Invalid test embeddings")
    return z


def compare(path, pairs, new, locked, threshold):
    saved = read(path)
    require([(r["pair_id"],r["label"]) for r in pairs] == [(r["pair_id"],r["label"]) for r in saved],
            f"Pair order or labels changed in {path}")
    old = np.asarray([float(r["score"]) for r in saved])
    require(np.array_equal(old >= threshold, [int(r["prediction"]) for r in saved]),
            f"Locked threshold inconsistent with {path}")
    require(np.array_equal(locked,old), f"Archived embeddings do not reproduce {path}")
    diff = np.abs(new-old)
    changes = np.flatnonzero((old >= threshold) != (new >= threshold))
    return dict(archived_embeddings_exact=True, max_abs_error=float(diff.max()), mean_abs_error=float(diff.mean()),
                changed=len(changes), changed_pair_ids=[pairs[i]["pair_id"] for i in changes],
                within_tolerance=bool(np.allclose(old, new, atol=5e-3, rtol=5e-3)))


def replay(name, images, rows, pairs, manifests, counts, glyphs):
    start = time.monotonic()
    folder = HOME / name / str(SEED)
    m = load(folder / "metrics.json")
    sig = m["signature"]
    require(name == m["dataset"] == sig["dataset"] and SEED == m["seed"] == sig["seed"]
            and sig["manifest"] == manifests[name] and sig["glyphs"] == glyphs, "Training inputs changed")
    require(sig["run"] == repo.sha(ROOT / "gpu4060" / "run.py")
            and sig["encoder"] == repo.sha(ROOT / "bambooscribe" / "siamese_model.py")
            and sig["adapter"] == repo.sha(HOME / "train.py"), "Model or preprocessing source changed")
    for fn in ("best.pt", "test.csv", "shared_test.csv", "val.csv", "history.json", "test_embeddings.npz"):
        require(repo.sha(folder / fn) == m["files"][fn], f"{name}: {fn} changed")
    threshold = float(m["val"]["threshold"])
    best = max(load(folder / "history.json"), key=lambda x:(x["val"]["balanced_accuracy"],x["val"]["auc"]))
    require(best["epoch"] == m["best_epoch"] and np.isfinite(threshold)
            and best["val"]["threshold"] == threshold == m["test"]["threshold"] == m["shared_test"]["threshold"],
            "Inconsistent epoch or threshold")
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    require(state["epoch"] == m["best_epoch"], "Checkpoint epoch mismatch")
    net = repo.network(images.device)
    net.load_state_dict(state["model"], strict=True)
    batch = sig["batch"] * 2 if images.device.type == "cuda" else 16
    lookup = {r["image_id"]:i for i,r in enumerate(rows)}
    with np.load(folder / "test_embeddings.npz",allow_pickle=False) as saved:
        ids, previous = saved["image_id"].tolist(), saved["embedding"]
    previous_lookup = {uid:i for i,uid in enumerate(ids)}
    require(len(ids) == len(previous_lookup) == m["test_images"], "Unexpected native image count")
    z = infer(net,images,batch,lookup,pairs[name],ids)
    values = {ds:score(z,lookup,p) for ds,p in pairs.items()}
    checks = {tag:compare(folder / file,pairs[ds],values[ds],score(previous,previous_lookup,pairs[ds]),threshold)
              for tag,file,ds in [("native","test.csv",name),("shared","shared_test.csv","mined")]}
    print(name, "baseline replay", checks, flush=True)
    require(all(c["within_tolerance"] for c in checks.values()), "Model replay exceeds tolerance")
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    report = dict(model="wang", seed=SEED, dataset=name, best_epoch=state["epoch"], threshold=threshold,
                  device=str(images.device), torch=str(torch.__version__), batch=batch, test_images=len(rows),
                  disjoint_slips=counts, check=checks, tolerance=dict(atol=5e-3, rtol=5e-3),
                  checkpoint=m["files"]["best.pt"], training_metrics=repo.sha(folder / "metrics.json"),
                  manifests=manifests, glyphs=glyphs, script=repo.sha(Path(__file__)), panels={}, files={})
    for ds, records in pairs.items():
        scores = values[ds]
        truth = np.asarray([int(r["label"]) for r in records])
        report["panels"][ds] = repo.measure(truth, scores, threshold)
        f = dest / f"wang_{SEED}_{ds}.csv"
        temp = f.with_suffix(".csv.tmp")
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["pair_id", "image_a", "image_b", "label", "score", "prediction"])
            for row,s in zip(records, scores, strict=True):
                writer.writerow([row["pair_id"],row["image_a"],row["image_b"],row["label"],float(s),int(s>=threshold)])
        temp.replace(f)
        report["files"][f.name] = repo.sha(f)
    report["seconds"] = time.monotonic() - start
    repo.write(dest / f"wang_{SEED}_replay.json",report)
    print(name, "accuracy", {k:r["accuracy"] for k,r in report["panels"].items()},
          "seconds", round(report["seconds"],2), flush=True)


def main(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    rows, pairs, manifests, counts = panels()
    glyphs = repo.sha(repo.DATA / "glyphs.zip")
    require(glyphs == load(repo.HERE / "checksums.json")["glyphs.zip"], "Unexpected glyphs.zip digest")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    images = repo.pixels(rows, np.arange(len(rows)), args.device)
    for name in args.datasets:
        replay(name,images,rows,pairs,manifests,counts,glyphs)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main(args)

