"""Rebuild raw ArcFace banks with the identical 94 legacy features and audit before publishing."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from l2_ablation.train import (
    KEYS, SEEDS, assignments, build, classify, csv, design, joblib, np, pairs, pd,
    threadpool_limits, torch, validation_threshold,
)

PARTS = ("train", "val", "test")


def run(fold, seeds):
    src = ROOT / "legacy_holdout" / fold
    ref = ROOT / "l2_ablation" / fold
    dst = DIR / fold
    dst.mkdir(exist_ok=True, parents=True)
    df = csv(src / "images.csv")
    ids = np.flatnonzero(df.split == "train")
    held = set(json.loads((src / "config.json").read_text())["heldout"])
    assert not held & set(df.loc[df.split != "test", "scribe_id"])
    assert set(df.loc[df.split == "test", "slip_id"]).isdisjoint(df.loc[df.split != "test", "slip_id"])
    keys = ["o_" + n for n in KEYS] + ["b_avg6", "b_avg9"]
    with np.load(ROOT / "assets/bundle/features.npz", allow_pickle=False) as raw:
        idx = pd.Index(raw["image_id"]).get_indexer(df.image_id)
        assert idx.min() >= 0
        x = torch.from_numpy(np.stack([raw[n][idx] for n in keys], axis=1))
    folds = assignments(df, ids)
    cols = json.loads((src / "locked.json").read_text())["recipe"]["selected"]
    assert len(cols) == 16
    val, va = pairs(src, df, "val")
    test, te = pairs(src, df, "test")
    assert len(te) == 2400

    for seed in seeds:
        start = time.monotonic()
        name = f"{seed}_raw.pt"
        names = {p: f"{seed}_{p}.parquet" for p in PARTS}
        print(fold, seed, "start", time.ctime(), flush=True)
        tr, _ = pairs(src, df, f"train_{seed}")
        banks = {p: pd.read_parquet(src / n) for p, n in names.items()}
        assert all(b.shape[1] == 111 for b in banks.values())
        refs = {"val": csv(ref / f"val_{seed}.csv"), "test": csv(ref / f"test_{seed}.csv")}
        assert refs["val"][va.columns].equals(va) and refs["test"][te.columns].equals(te)
        config = json.loads((ref / f"config_{seed}.json").read_text())
        assert config["formulas"] == cols and config["feature_blocks"] == keys
        with TemporaryDirectory(dir=dst, prefix=f"prepare_{seed}_") as tmp:
            stage = Path(tmp)
            fresh = build(df, x, ids, folds, tr, val, test, banks, seed, alpha=0,
                          block_l2=False, save_path=stage / name)
            state = torch.load(stage / name, map_location="cpu", weights_only=True)
            old = torch.load(ref / name, map_location="cpu", weights_only=True)
            assert not state["block_l2"] and not old["block_l2"]
            assert not state["input_mean"].count_nonzero().item()
            state_err = max((old[k] - state[k]).abs().max().item() for k in ("input_mean", "proj", "centers"))
            assert state_err < 1e-6, state_err
            if (dst / name).exists():
                saved = torch.load(dst / name, map_location="cpu", weights_only=True)
                assert not saved["block_l2"] and all(torch.equal(saved[k], state[k])
                                                    for k in ("input_mean", "proj", "centers"))
            matrix = {}
            for part, filename in names.items():
                tab = fresh[part]
                assert tab.columns.equals(banks[part].columns)
                assert tab.iloc[:, 17:].equals(banks[part].iloc[:, 17:])
                assert np.isfinite(tab.values).all()
                path = dst / filename
                if not path.exists():
                    path = stage / filename
                    tab.to_parquet(path, index=False)
                disk = pd.read_parquet(path)
                assert disk.equals(tab.reset_index(drop=True)), filename
                matrix[part] = design(disk, cols)
            model = classify("lr").fit(matrix["train"], tr[2])
            saved_lr = joblib.load(ref / f"{seed}_raw.joblib")
            scores = {p: model.decision_function(matrix[p]) for p in refs}
            errors = {p: float(np.abs(scores[p] - refs[p].raw.to_numpy()).max()) for p in refs}
            saved_err = max(float(np.abs(saved_lr.decision_function(matrix[p]) - refs[p].raw.to_numpy()).max())
                            for p in refs)
            threshold = validation_threshold(val[2], scores["val"])
            audit = csv(ref / f"audit_{seed}.csv")
            baseline = float(audit.loc[audit.method.eq("raw"), "threshold"].item())
            flips = int(np.sum((scores["test"] >= threshold) != refs["test"].raw_pred.to_numpy()))
            print(fold, seed, "state_err", state_err, "score_err", errors, "saved_lr_err", saved_err,
                  "threshold_err", abs(threshold - baseline), "flips", flips, flush=True)
            assert max(*errors.values(), saved_err, abs(threshold - baseline)) < 1e-6 and flips == 0
            # Publish only verified files, never replacing existing files. Test is last.
            for filename in (name, *names.values()):
                if (stage / filename).exists() and not (dst / filename).exists():
                    os.link(stage / filename, dst / filename)
        print(fold, seed, "ready", {p: fresh[p].shape for p in PARTS},
              round(time.monotonic() - start, 1), "seconds", flush=True)
        del fresh, banks, matrix, tab, disk
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", choices=("A", "B", "C"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=3):
        run(args.fold, args.seeds)
