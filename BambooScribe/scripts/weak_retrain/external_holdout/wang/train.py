"""Wang reconstruction on the locked CHUBS-15k group rotations.

Training uses gpu4060.run.train, including its original optimizer, shuffle,
validation selection, epoch-wise resume state and early stopping.
    python -B external_holdout/wang/train.py --fold A --seed 42
    python -B external_holdout/wang/train.py --fold A --seed 42 --mode replay
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TMP"] = os.environ["TEMP"] = str(HERE)
for key in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS"):
    os.environ[key + "_NUM_THREADS"] = "2"
os.environ["OMP_THREAD_LIMIT"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import numpy as np
import PIL
import sklearn
import torch
from threadpoolctl import threadpool_limits
from gpu4060 import run as repo

repo.DATA = ROOT / "assets/bundle"
BS = 32
HELD = {
    "A": {"Bao Xun", "Bie Gua", "Huang Men"},
    "B": {"Feng Xu Zhi Ming", "Liang Chen", "Ming Xun", "Yin Zhi"},
    "C": {"Cheng Wu", "Chu Ju", "Guan Zhong", "Shi Fa"},
}
MODEL_SOURCES = {
    "run": ROOT / "gpu4060/run.py",
    "encoder": ROOT / "bambooscribe/siamese_model.py",
    "measure": ROOT / "bambooscribe/model.py",
}
ORIGINAL = {
    "run": "501ba05b97990b21c4557e9e3b27c0da731776c95ae95d9d0cc66c01ff41ce99",
    "encoder": "8b8073d5c5cc4deca66aafb9024ed3e4d77597396dc92f0df911ab97c770146e",
    "measure": "9edb9c422918ac3e95f108b64addaf2e6f0c2d56b284171786f2a6bf134cb7d1",
}
COLUMNS = ["pair_id", "image_a", "image_b", "label"]
ORIGINAL_BATCH = repo.batch
ORIGINAL_SCORES = repo.scores


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_table(path, fields, rows):
    temp = path.with_suffix(".csv.partial")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)
    temp.replace(path)


def inputs(fold, seed):
    base = ROOT / "legacy_holdout" / fold
    cfg = load(base / "config.json")
    released = load(repo.HERE / "checksums.json")
    for k, path in MODEL_SOURCES.items():
        require(repo.sha(path) == ORIGINAL[k], f"Different Wang implementation: {path}")
    for name in ("glyphs.zip", "images.csv"):
        require(repo.sha(repo.DATA / name) == released[name], f"Release checksum mismatch {name}")
    files = ["config.json", "images.csv", "val.csv", "test.csv", f"train_{seed}.csv"]
    hashes = {k: repo.sha(base / k) for k in files}
    require(hashes["test.csv"] == released["test.csv"], "Unexpected test manifest")
    require(hashes["val.csv"] == cfg["sha256"]["val.csv"], "Unexpected validation manifest")
    require(set(cfg["heldout"]) == HELD[fold], "Different holdout")
    rows = read(base / "images.csv")
    source = read(repo.DATA / "images.csv")
    expected = [r for r in source if r["split"] == "test" or r["scribe_id"] not in HELD[fold]]
    require(rows == expected, f"Manifest mismatch {base}")
    ids = {r["image_id"]: i for i, r in enumerate(rows)}
    require(len(ids) == len(rows) == len({r["sha256"] for r in rows}), "Duplicate images")
    split = np.array([r["split"] for r in rows])
    labels = np.array([r["scribe_id"] for r in rows])
    holdout = set(labels[split == "test"]) - HELD[fold]
    require(set(labels[split == "train"]) == set(labels[split == "val"]) == holdout, "Group leak")
    require(not ({r["article"] for r in rows if r["scribe_id"] in HELD[fold]} &
                 {r["article"] for r in rows if r["split"] != "test"}), "Article leak")
    require(len({r["slip_id"] for r in rows}) == len({(r["slip_id"], r["split"]) for r in rows}),
            "Shared slips")
    pairs, manifests = {}, {}
    for name, n in [(f"train_{seed}", 15000), ("val", 1200), ("test", 2400)]:
        part = name.split("_")[0]
        table = read(base / (name + ".csv"))
        require(len(table) == len({r["pair_id"] for r in table}) == n, f"Pair count mismatch {name}")
        require(all(hashlib.sha256(json.dumps([r["image_a"], r["image_b"]]).encode()).hexdigest()[:24]
                    == r["pair_id"] for r in table), f"Pair ID mismatch {name}")
        a, b, y = np.array([(ids[r["image_a"]], ids[r["image_b"]], int(r["label"]))
                             for r in table], dtype=np.int64).T
        require(np.all(a < b) and (split[a] == part).all() and (split[b] == part).all(), name)
        require(y.sum() == n // 2 and np.array_equal(labels[a] == labels[b], y), name)
        pairs[name] = tuple(v.copy() for v in (a, b, y))
        if part in ("val", "test"):
            manifests[part] = table
    print(f"Verified {fold} seed {seed} images {len(rows)}, train {(split=='train').sum()}, "
          f"val {(split=='val').sum()}, test {(split=='test').sum()}, held out {sorted(HELD[fold])}", flush=True)
    return rows, pairs, manifests, hashes


class HostCache:
    def __init__(self, data, device):
        self.data = data
        self.device = torch.device(device)


def host_batch(cache, ids):
    if not isinstance(cache, HostCache):
        return ORIGINAL_BATCH(cache, ids)
    selected = cache.data[torch.as_tensor(ids, device="cpu")].to(cache.device)
    return ORIGINAL_BATCH(selected, torch.arange(len(ids), device=cache.device))


def scores_with_release(net, cache, pairs, bs):
    if cache.device.type == "cuda":
        torch.cuda.empty_cache()
    try:
        return ORIGINAL_SCORES(net, cache, pairs, bs)
    finally:
        if cache.device.type == "cuda":
            torch.cuda.empty_cache()


@contextmanager
def host_batches():
    repo.batch, repo.scores = host_batch, scores_with_release
    try:
        yield
    finally:
        repo.batch, repo.scores = ORIGINAL_BATCH, ORIGINAL_SCORES


@contextmanager
def exclusive(folder):
    with (folder / ".train.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def pixels(rows, device, indices=None):
    if indices is None:
        indices = np.arange(len(rows))
    data = repo.pixels(rows, indices, "cpu")
    cache = HostCache(data, device)
    # Compare a short, permuted, repeated batch before training.
    ref = data[indices[:64]].to(cache.device)
    order = np.arange(len(ref))[::-1].copy()
    order[-1] = order[0]
    lhs = ORIGINAL_BATCH(ref, order)
    rhs = host_batch(cache, indices[order])
    require(lhs.stride() == rhs.stride() and torch.equal(lhs, rhs), "Different batch preprocessing")
    return cache


def from_vectors(ids, z, pair):
    a, b, _ = pair
    i, j = np.searchsorted(ids, [a, b])
    require(np.array_equal(ids[i], a) and np.array_equal(ids[j], b), "Missing embeddings")
    return -np.linalg.norm(z[i] - z[j], axis=1).astype(np.float64)


@torch.inference_mode()
def extract(net, cache, pair):
    net.eval()
    ids = np.unique(np.r_[pair[0], pair[1]])
    z = np.concatenate([net(host_batch(cache, ids[i:i + 2 * BS])).float().cpu().numpy()
                        for i in range(0, len(ids), 2 * BS)])
    require(z.shape == (len(ids), 10) and np.isfinite(z).all(), "Invalid model output")
    return ids, z, from_vectors(ids, z, pair)


def smoke(rows, pairs, seed, device):
    small = {k: tuple(x[:4] for x in triple) for k, triple in pairs.items()}
    ids = np.unique(np.concatenate([x for triple in small.values() for x in triple[:2]]))
    cache = pixels(rows, device, ids)
    torch.manual_seed(seed)
    net = repo.network(device)
    opt = torch.optim.Adam(net.parameters(), lr=.001, foreach=False)
    with host_batches():
        loss = repo.step(net, opt, cache, small[f"train_{seed}"], np.arange(4), device == "cuda")
        require(torch.isfinite(loss), "Nonfinite loss")
        before = repo.scores(net, cache, small["test"], 2 * BS)
        restored = repo.network(device)
        restored.load_state_dict(net.state_dict())
        after = extract(restored, cache, small["test"])[2]
        require(np.array_equal(before, after), "Smoke replay mismatch")
    print(f"{device} smoke passed: loss={loss.item():.6g}, identical reloaded predictions", flush=True)


def verify_best(history, epoch, threshold):
    selected = max(history, key=lambda h: (h["val"]["balanced_accuracy"], h["val"]["auc"]))
    require(5 <= len(history) <= 12 and selected["epoch"] == epoch, "Unexpected selected epoch")
    require(selected["val"]["threshold"] == threshold, "Wrong threshold after reload")


def readback(folder, rows, pairs, manifests, hashes, result, device=None):
    require(result["signature"]["inputs"] == hashes, "Changed inputs")
    for name, checksum in result["files"].items():
        require(repo.sha(folder / name) == checksum, f"Changed output {name}")
    threshold = result["threshold"]
    verify_best(load(folder / "history.json"), result["epoch"], threshold)
    best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    require(best["epoch"] == result["epoch"], "Unexpected weights")
    if device:
        net = repo.network(device)
        net.load_state_dict(best["model"])
        unique = np.unique(np.concatenate([x for k in ("val", "test") for x in pairs[k][:2]]))
        cache = pixels(rows, device, unique)
    with np.load(folder / "embeddings.npz", allow_pickle=False) as archive:
        for part in ("val", "test"):
            source = manifests[part]
            table = read(folder / f"{part}.csv")
            require(all({k: r[k] for k in COLUMNS} == s for r, s in zip(table, source, strict=True)),
                    f"Pair mismatch {part}")
            scores = np.array([float(r["score"]) for r in table])
            predictions = [int(r["prediction"]) for r in table]
            ids = np.unique(np.r_[pairs[part][0], pairs[part][1]])
            require(archive[part + "_ids"].tolist() == [rows[i]["image_id"] for i in ids], part)
            rebuilt = from_vectors(ids, archive[part + "_vectors"], pairs[part])
            require(np.array_equal(scores, rebuilt), "Embedding score mismatch")
            require(np.array_equal(scores >= threshold, predictions), "Classifier mismatch")
            y = pairs[part][2]
            if part == "val":
                require(repo.validation_threshold(y, scores) == threshold, "Threshold mismatch")
            require(result[part] == repo.measure(y, scores, threshold), "Metric mismatch")
            if device:
                _, _, values = extract(net, cache, pairs[part])
                maximum = np.abs(scores - values).max()
                changed = np.count_nonzero((values >= threshold) != predictions)
                print(f"{device} {part} max score difference {maximum:.8g}, changed {changed}", flush=True)
                require(np.allclose(scores, values, atol=5e-3, rtol=5e-3), "Model score difference")
    print("Exact saved-vector replay passed", folder, flush=True)


def fit(args, rows, pairs, manifests, hashes, folder):
    start = time.monotonic()
    amp = torch.cuda.is_bf16_supported()
    require(amp, "The original Wang runs used BF16")
    signature = dict(
        fold=args.fold, seed=args.seed, batch=BS, bf16=amp, inputs=hashes, code=ORIGINAL,
        adapter=repo.sha(Path(__file__)), glyphs=repo.sha(repo.DATA / "glyphs.zip"),
        engine=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        torch=str(torch.__version__), numpy=np.__version__, pillow=PIL.__version__, sklearn=sklearn.__version__,
    )
    path = folder / "signature.json"
    if path.exists():
        require(load(path) == signature, f"Different configuration in {folder}")
    else:
        repo.write(path, signature)
    cache = pixels(rows, "cuda")
    print("Starting", args.fold, args.seed, signature["engine"], "BF16", amp,
          "batch", BS, "host bytes", cache.data.numel(), "CUDA fraction", args.fraction, flush=True)
    with host_batches():
        val, test = repo.train(folder, args.seed, cache, pairs, BS, amp, signature)
    threshold = float(repo.validation_threshold(pairs["val"][2], val))
    best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
    hist = state["history"]
    verify_best(hist, best["epoch"], threshold)
    require(state["signature"] == signature, "Resume configuration mismatch")
    del state
    repo.write(folder / "history.json", hist)
    write_table(folder / "epochs.csv", ["epoch", "loss", "seconds", "threshold", "val_ba", "val_auc"],
                ((h["epoch"], h["loss"], h["seconds"], h["val"]["threshold"],
                  h["val"]["balanced_accuracy"], h["val"]["auc"]) for h in hist))
    net = repo.network("cuda")
    net.load_state_dict(best["model"])
    result = dict(model="wang", fold=args.fold, seed=args.seed, epoch=best["epoch"], threshold=threshold,
                  epochs=len(hist), heldout=sorted(HELD[args.fold]), signature=signature,
                  score="negative Euclidean distance", fit_seconds=sum(h["seconds"] for h in hist))
    embeddings = {}
    for part, scores in (("val", val), ("test", test)):
        ids, vectors, replayed = extract(net, cache, pairs[part])
        require(np.array_equal(replayed, scores), f"Reloaded weights differ for {part}")
        embeddings[part + "_ids"] = np.asarray([rows[i]["image_id"] for i in ids])
        embeddings[part + "_vectors"] = vectors
        result[part] = repo.measure(pairs[part][2], scores, threshold)
        write_table(folder / f"{part}.csv", [*COLUMNS, "score", "prediction"],
                    ((*[row[k] for k in COLUMNS], float(s), int(s >= threshold))
                     for row, s in zip(manifests[part], scores, strict=True)))
    np.savez(folder / "embeddings.npz", **embeddings)
    result["files"] = {k: repo.sha(folder / k) for k in (
        "signature.json", "best.pt", "history.json", "epochs.csv", "embeddings.npz", "val.csv", "test.csv"
    )}
    result.update(reload_exact=True, seconds=time.monotonic()-start,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    readback(folder, rows, pairs, manifests, hashes, result)
    repo.write(folder / "summary.json", result)
    print("DONE", args.fold, args.seed, "epoch", best["epoch"],
          "seconds", round(result["seconds"], 2), "peak reserved MiB", result["peak_reserved_mib"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, choices=list(HELD))
    parser.add_argument("--seed", required=True, type=int, choices=repo.SEEDS)
    parser.add_argument("--mode", choices=("train", "smoke", "verify", "replay", "replay-model"), default="train")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="For smoke/replay-model only")
    parser.add_argument("--fraction", type=float, default=.33, help="CUDA allocator cap as a fraction of VRAM")
    args = parser.parse_args()
    gpu = args.mode == "train" or (args.mode in ("smoke", "replay-model") and args.device == "cuda")
    if not gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dataset = inputs(args.fold, args.seed)
    if args.mode == "verify":
        return
    folder = HERE / args.fold / str(args.seed)
    finished = folder / "summary.json"
    if args.mode == "replay" or (args.mode == "train" and finished.is_file()):
        readback(folder, *dataset, load(finished))
        return
    if gpu:
        require(torch.cuda.is_available(), "CUDA is required")
        require(0 < args.fraction <= 1, "Invalid VRAM fraction")
        torch.cuda.set_per_process_memory_fraction(args.fraction, 0)
    if args.mode == "smoke":
        smoke(dataset[0], dataset[1], args.seed, args.device)
    elif args.mode == "replay-model":
        readback(folder, *dataset, load(finished), device=args.device)
    else:
        folder.mkdir(exist_ok=True, parents=True)
        with exclusive(folder):
            fit(args, *dataset, folder)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

