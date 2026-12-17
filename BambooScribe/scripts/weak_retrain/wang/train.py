"""Train the repository's Wang reconstruction from scratch on fixed literature manifests."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys
import time

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
sys.path.insert(0, str(ROOT))
if "--mode" not in sys.argv or sys.argv[sys.argv.index("--mode")+1:][:1] != ["train"]:
    if "--mode=train" not in sys.argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
import PIL
import sklearn
from gpu4060 import run as repo

repo.DATA = ROOT / "assets" / "bundle"
DATASETS = ("mined", "propagated", "merged")
SPLITS = ("val", "test", "shared_test")


def read(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def inputs(name):
    d = ROOT / "datasets" / name
    manifest = json.loads((d/"manifest.json").read_text(encoding="utf-8"))
    for file, sha in manifest["files"].items():
        if repo.sha(d/file) != sha:
            raise ValueError(f"{name}: hash changed for {file}")
    if repo.sha(d/"shared_test.csv") != repo.sha(ROOT/"datasets"/"mined"/"test.csv"):
        raise ValueError("Shared test differs from mined test")
    rows = read(d/"images.csv")
    ids = {r["image_id"]: i for i, r in enumerate(rows)}
    split = np.array([r["split"] for r in rows])
    label = np.array([r["scribe_id"] for r in rows])
    slips = {}
    for r in rows:
        spec = (r["split"], r["scribe_id"])
        if slips.setdefault(r["slip_id"], spec) != spec:
            raise ValueError(f"Shared or inconsistent slip: {r['slip_id']}")
    if not (len(rows) == len(ids) == len({r["sha256"] for r in rows}) == manifest["n_images"]
            and len(slips) == manifest["slips"] and Counter(split) == manifest["splits"]
            and len(set(label)) == manifest["n_classes"] and "" not in label
            and len(set(label[split == "train"])) == manifest["train_classes"]):
        raise ValueError("Unexpected image or class counts")
    pairs, source = {}, {}
    for part in [f"train_{s}" for s in repo.SEEDS] + list(SPLITS):
        which = "test" if part == "shared_test" else part.split("_")[0]
        data = read(d/(part+".csv"))
        a,b,y = np.asarray([(ids[r["image_a"]], ids[r["image_b"]], int(r["label"]))
                            for r in data], dtype=np.int64).T
        if not (len(y) == dict(train=15000, val=1200, test=2400)[which]
                and y.sum() == len(y)//2 and np.all(a < b)
                and len({r["pair_id"] for r in data}) == len(set(zip(a,b))) == len(y)
                and np.all(split[a] == which) and np.all(split[b] == which)
                and np.array_equal(label[a] == label[b], y)):
            raise ValueError(f"Invalid {name} {part} pairs")
        pairs[part] = tuple(x.copy() for x in (a,b,y))
        if part in SPLITS:
            source[part] = data
    print(name, len(rows), "images", len(slips), "slips", manifest["splits"],
          "train classes", manifest["train_classes"], "pairs verified", flush=True)
    return rows, pairs, source, np.flatnonzero(split == "test")


@torch.inference_mode()
def embed(net, images, rows, ids, pairs, bs):
    # Match the official inference batches exactly, then embed unused test images separately.
    net.eval()
    a,b,_ = pairs["test"]
    used = np.unique(np.r_[a,b])
    extra = np.setdiff1d(ids, used)
    z = np.empty((len(ids),10), dtype=np.float32)
    for subset in (used, extra):
        for i in range(0, len(subset), bs):
            idx = subset[i:i+bs]
            z[np.searchsorted(ids, idx)] = net(repo.batch(images,idx)).float().cpu().numpy()
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite embeddings")
    scores = {}
    for part in ("test","shared_test"):
        a,b,_ = pairs[part]
        u,v = np.searchsorted(ids, [a,b])
        scores[part] = -np.linalg.norm(z[u]-z[v], axis=1).astype("float64")
    return dict(image_id=np.array([rows[i]["image_id"] for i in ids]), embedding=z), scores


def smoke(rows, images, pairs, test_ids):
    torch.manual_seed(42)
    net = repo.network("cpu")
    loss = repo.step(net,torch.optim.Adam(net.parameters(),lr=.001,foreach=False),
                     images,pairs["train_42"],np.arange(2),False)
    small = {p: tuple(x[:2] for x in pairs[p]) for p in SPLITS}
    idx = np.unique(np.concatenate([test_ids[:2], *small["test"][:2], *small["shared_test"][:2]]))
    em, score = embed(net, images, rows, idx, small, 4)
    if not (torch.isfinite(loss) and np.isfinite(repo.scores(net,images,small["val"],4)).all()
            and np.array_equal(score["test"], repo.scores(net,images,small["test"],4))):
        raise ValueError("Failed CPU smoke test")
    print("CPU backprop and embedding replay passed", float(loss), em["embedding"].shape, flush=True)


def train(name, seed, batch, rows, images, pairs, source, test_ids, base):
    dest = HOME / name / str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    amp = torch.cuda.is_bf16_supported()
    signature = dict(base, dataset=name, seed=seed, batch=batch, bf16=amp,
                     engine=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                     cudnn=torch.backends.cudnn.version())
    record = dest/"metrics.json"
    if record.is_file():
        r = json.loads(record.read_text(encoding="utf-8"))
        if r["signature"] != signature or any(repo.sha(dest/k) != v for k,v in r["files"].items()):
            raise ValueError(f"Run or outputs changed: {dest}")
        print("Verified complete run", name, seed, flush=True)
        return r
    print("Starting",name,seed,signature["engine"],"BF16",amp,flush=True)
    t = time.monotonic()
    val,test = repo.train(dest, seed, images, pairs, batch, amp, signature)
    best = torch.load(dest/"best.pt", map_location="cpu", weights_only=True)
    net = repo.network(images.device)
    net.load_state_dict(best["model"])
    em, score = embed(net,images,rows,test_ids,pairs,batch*2)
    if not np.array_equal(score["test"],test):
        raise ValueError("Test embeddings failed exact score replay")
    np.savez(dest/"test_embeddings.npz", **em)
    score["val"] = val
    threshold = repo.validation_threshold(pairs["val"][2], val)
    result = dict(model="siamese",dataset=name,seed=seed,signature=signature,
                  best_epoch=best["epoch"],test_images=len(test_ids))
    for part in SPLITS:
        s = score[part]
        if not np.isfinite(s).all():
            raise ValueError("Nonfinite scores")
        result[part] = repo.measure(pairs[part][2], s, threshold)
        with (dest/(part+".csv")).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["pair_id","label","score","prediction"])
            for r, value in zip(source[part],s,strict=True):
                w.writerow([r["pair_id"],r["label"],float(value),int(value>=threshold)])
    result["files"] = {f:repo.sha(dest/f) for f in ("best.pt","history.json","test_embeddings.npz",
                                                   "test.csv","shared_test.csv","val.csv")}
    result["seconds"] = time.monotonic()-t
    repo.write(record,result)
    (dest/"resume.pt").unlink(missing_ok=True)
    print("Complete",name,seed,"best",best["epoch"],"seconds",round(result["seconds"],2),
          "BA", {p:result[p]["balanced_accuracy"] for p in SPLITS},flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode",choices=("smoke","verify","train"),default="smoke")
    ap.add_argument("--datasets",choices=DATASETS,nargs="+",default=DATASETS)
    ap.add_argument("--seeds",choices=repo.SEEDS,nargs="+",type=int,default=[42])
    ap.add_argument("--batch",choices=[8,16,32],type=int,default=32)
    args=ap.parse_args()
    torch.set_num_threads(3)
    glyphs = repo.sha(repo.DATA/"glyphs.zip")
    if glyphs != json.loads((repo.HERE/"checksums.json").read_text())["glyphs.zip"]:
        raise ValueError("Unexpected glyph archive")
    device = "cuda" if args.mode=="train" else "cpu"
    if device=="cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; training requires CUDA")
    for name in args.datasets:
        rows,pairs,source,test_ids = inputs(name)
        images = repo.pixels(rows,np.arange(len(rows)),device)
        print(name, "PNG hashes and preprocessing passed",flush=True)
        if args.mode=="smoke":
            smoke(rows,images,pairs,test_ids)
        if args.mode=="train":
            base = dict(glyphs=glyphs, manifest=repo.sha(ROOT/"datasets"/name/"manifest.json"),
                        run=repo.sha(repo.HERE/"run.py"), adapter=repo.sha(Path(__file__)),
                        encoder=repo.sha(ROOT/"bambooscribe"/"siamese_model.py"),
                        measure=repo.sha(ROOT/"bambooscribe"/"model.py"),torch=str(torch.__version__),
                        numpy=np.__version__,pillow=PIL.__version__,sklearn=sklearn.__version__)
            for seed in args.seeds:
                train(name,seed,args.batch,rows,images,pairs,source,test_ids,base)
        del images
    print("DONE",args.mode,flush=True)


if __name__=="__main__":
    main()

