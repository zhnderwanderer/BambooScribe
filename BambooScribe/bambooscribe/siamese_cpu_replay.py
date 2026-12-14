"""Replay a prespecified spread of held-out pairs from source PNGs on CPU in float32."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .experiment import digest, write_json
from .siamese_model import WangSiameseEncoder

BASE = Path("splits/archive_pilot")
RUNS = Path("results/siamese")
TARGET = Path("reports/siamese_comparison/cpu_replay.json")
SEEDS = (42, 123, 2026)
PAIRS = 24
RTOL = 1e-4
ATOL = 1e-5


def verified(path, checksum):
    if digest(path) != checksum:
        raise ValueError(f"File does not match its recorded SHA256: {path}")


@torch.inference_mode()
def main():
    # Require every fit and evaluation before inspecting any held-out predictions.
    required = [RUNS / "cohort_lock.json"]
    for seed in SEEDS:
        folder = RUNS / f"seed-{seed}"
        required.extend(folder / f for f in ("locked_run.json", "test_predictions.parquet", "test_metrics.json", "best.pt"))
    missing = [str(f) for f in required if not f.is_file()]
    if missing:
        raise FileNotFoundError("Run after all three frozen evaluations are complete: " + ", ".join(missing))
    cohort = json.loads((RUNS / "cohort_lock.json").read_text())
    protocol = json.loads((BASE / "protocol.json").read_text())
    verified(BASE / "protocol.json",cohort["protocol_sha256"])
    verified(BASE / "images.csv",protocol["sha256"]["images.csv"])
    verified(BASE / "test_balanced.csv",cohort["test_sha256"])
    for seed in SEEDS:
        verified(RUNS / f"seed-{seed}/locked_run.json",cohort["locks"][str(seed)])
    images = pd.read_csv(BASE / "images.csv",dtype=str).set_index("image_id")
    if not images.index.is_unique:
        raise ValueError("Duplicate image IDs in locked image manifest")
    pairs = pd.read_csv(BASE / "test_balanced.csv",dtype={"pair_id":str,"image_a":str,"image_b":str})
    if len(pairs)!=2400 or not pairs.pair_id.is_unique:
        raise ValueError("Expected the frozen 2,400-pair test manifest")
    positions = np.linspace(0,len(pairs)-1,PAIRS,dtype=int)
    sample = pairs.iloc[positions]
    # Input construction is independent of the MPS runner's tensor cache and pair scoring code.
    ids = sorted(set(sample.image_a)|set(sample.image_b))
    loc = {image_id:i for i,image_id in enumerate(ids)}
    originals = []
    for image_id in ids:
        row = images.loc[image_id]
        if row.split != "test":
            raise ValueError(f"Unexpected non-test image {image_id}")
        data = Path(row.path).read_bytes()
        if hashlib.sha256(data).hexdigest()!=row.sha256:
            raise ValueError(f"Changed original file {row.path}")
        with Image.open(io.BytesIO(data)) as source:
            if source.size!=(224,224):
                raise ValueError("Expected archived 224px crop")
            pixels = np.asarray(source.convert("RGB"),dtype=np.float32)
        originals.append(pixels.transpose(2,0,1))
    torch.set_num_threads(1)
    inputs = torch.from_numpy(np.stack(originals)).to(dtype=torch.float32,device="cpu")
    inputs = (inputs / 127.5 - 1.).contiguous()
    a = torch.tensor([loc[key] for key in sample.image_a])
    b = torch.tensor([loc[key] for key in sample.image_b])
    labels = (images.loc[sample.image_a,"scribe_id"].to_numpy()==images.loc[sample.image_b,"scribe_id"].to_numpy()).astype(int)
    if not np.array_equal(labels,sample.label):
        raise ValueError("Held-out labels disagree with image annotations")
    result = {"test_manifest_sha256":cohort["test_sha256"],"cohort_sha256":digest(RUNS/"cohort_lock.json"),
              "torch_version":str(torch.__version__),"device":"cpu","dtype":"float32",
              "selection":"np.linspace(0,2399,24,dtype=int), indexed on frozen test file order",
              "rows_one_based":(positions+1).tolist(),"pairs_per_seed":len(sample),"distinct_images":len(ids),
              "positive_pairs":int(labels.sum()),"relative_tolerance":RTOL,"absolute_tolerance":ATOL,"seeds":{}}
    for seed in SEEDS:
        folder = RUNS / f"seed-{seed}"
        lock = json.loads((folder/"locked_run.json").read_text())
        metrics = json.loads((folder/"test_metrics.json").read_text())
        verified(folder/"locked_run.json",metrics["fit_lock_sha256"])
        verified(folder/"test_predictions.parquet",metrics["predictions_sha256"])
        verified(folder/"best.pt",lock["checkpoint_sha256"])
        verified(Path(__file__).with_name("siamese_model.py"),lock["code_sha256"]["siamese_model.py"])
        if lock["seed"]!=seed or cohort["test_sha256"]!=metrics["test_sha256"]:
            raise ValueError("Result belongs to a different fit or test manifest")
        table=pd.read_parquet(folder/"test_predictions.parquet").set_index("pair_id")
        if not table.index.is_unique:
            raise ValueError("Repeated pair ID in frozen predictions")
        table=table.loc[sample.pair_id]
        for column in ("image_a","image_b","label"):
            if not np.array_equal(table[column].astype(str),sample[column].astype(str)):
                raise ValueError("Prediction and test manifest disagree")
        checkpoint = torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
        if checkpoint["epoch"] != lock["epoch"]:
            raise ValueError("Checkpoint does not match selected epoch")
        model = WangSiameseEncoder().cpu().float().eval()
        model.load_state_dict(checkpoint["model"],strict=True)
        embeddings = torch.cat([model(batch) for batch in inputs.split(8)])
        replay = (-torch.linalg.vector_norm(embeddings[a]-embeddings[b],dim=1)).numpy().astype(float)
        stored = table.score.to_numpy(dtype=float)
        expected = table.prediction.to_numpy(dtype=int)
        threshold = float(lock["threshold"])
        if not np.array_equal(stored>=threshold,expected):
            raise ValueError("Stored decision diverges from locked threshold")
        delta = np.abs(replay-stored)
        within = np.isclose(replay,stored,atol=ATOL,rtol=RTOL)
        decisions = (replay>=threshold)==expected
        result["seeds"][str(seed)]={"checkpoint_sha256":lock["checkpoint_sha256"],"original_device":lock["device"],
                 "selected_epoch":lock["epoch"],"threshold":threshold,"max_abs_score_difference":float(delta.max()),
                 "mean_abs_score_difference":float(delta.mean()),"largest_difference_pair":str(sample.iloc[delta.argmax()].pair_id),
                 "score_tolerance_failures":int((~within).sum()),"decision_differences":int((~decisions).sum())}
    results=list(result["seeds"].values())
    result.update(total_pair_seed_evaluations=len(SEEDS)*len(sample),max_abs_score_difference=max(r["max_abs_score_difference"] for r in results),
                  score_tolerance_failures=sum(r["score_tolerance_failures"] for r in results),
                  decision_differences=sum(r["decision_differences"] for r in results))
    write_json(TARGET,result)
    print(json.dumps({k:result[k] for k in ["total_pair_seed_evaluations","max_abs_score_difference",
                                             "score_tolerance_failures","decision_differences"]}))


if __name__=="__main__":
    main()
