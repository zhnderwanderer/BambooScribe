"""Reload all 18 CPU heads and compare 72 pair files and 54 result rows."""

from run import DEST, SETS, SEEDS, HEADS, digest, inputs, vectors, threadpool_limits

import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from torch.nn import functional as F


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


@torch.inference_mode()
def verify():
    idx, x = vectors()
    data = inputs(idx)
    summary = read(DEST / "summary.csv").set_index(
        ["dataset", "model", "seed", "panel"], verify_integrity=True
    )
    assert len(summary) == 54
    total = 0
    for name in SETS:
        train_ids, y, groups, _, _ = data[name]
        for seed in SEEDS:
            parameter_hashes = set()
            for model, margin in HEADS.items():
                folder = DEST / name / model / str(seed)
                path = folder / "head.pt"
                lock = json.loads((folder / "lock.json").read_text())
                assert digest(path) == lock["weights_sha256"]
                assert (name, seed, margin, groups, len(y)) == (
                    lock["dataset"], lock["seed"], lock["margin"], lock["classes"], lock["train_images"]
                )
                state = torch.load(path, map_location="cpu", weights_only=True)
                assert torch.equal(x[train_ids].mean(0), state["mean"])
                assert all(s.device.type == "cpu" and torch.isfinite(s).all() for s in state.values())
                parameter_hashes.add(state["proj"].numpy().tobytes())
                for panel in ("val", *SETS):
                    val = panel == "val"
                    ref = data[name][3]["val"] if val else data[panel][3]["test"]
                    out = read(folder / ("val.csv" if val else f"test_{panel}.csv"))
                    assert out[ref.columns].equals(ref)
                    ids, inverse = np.unique(idx.get_indexer(np.r_[ref.image_a, ref.image_b]), return_inverse=True)
                    left, right = inverse.reshape(2, -1)
                    z = F.normalize(x[ids] - state["mean"], dim=2).flatten(1)
                    proj = F.normalize(z @ state["proj"].T).numpy()
                    values = (proj[left] * proj[right]).sum(axis=1).astype(np.float64)
                    assert np.array_equal(values, out.score.to_numpy())
                    if val:
                        fpr, tpr, thresholds = roc_curve(ref.label, values, drop_intermediate=False)
                        threshold = float(thresholds[np.argmax(tpr - fpr)])
                        assert threshold == lock["threshold"]
                    predicted = (values >= threshold).astype(int)
                    assert np.array_equal(predicted, out.prediction.to_numpy())
                    acc = (predicted == ref.label.to_numpy()).mean()
                    auc = roc_auc_score(ref.label, values)
                    ba = balanced_accuracy_score(ref.label, predicted)
                    if val:
                        saved = lock["validation"]
                        assert (acc, auc, ba) == (saved["accuracy"], saved["auc"], saved["balanced_accuracy"])
                    else:
                        saved = summary.loc[name, model, seed, panel]
                        assert (acc, auc, ba, threshold) == (saved.acc, saved.auc, saved.ba, saved.threshold)
                    total += len(out)
            assert len(parameter_hashes) == len(HEADS)
    assert total == 151200
    print(f"Verified 18 trained heads, 18 locked thresholds, 54 test summaries and {total} pair scores.")


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=3):
        verify()

