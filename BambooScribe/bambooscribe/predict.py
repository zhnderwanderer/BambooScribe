"""Score two supplied glyphs with a locked classical verification model."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from .cohort import LOCK, load
from .experiment import CLASSIC, digest
from .features import classic_features

EFE_LOCK = Path("results/efe/locked_runs.json")
MODEL_OPTIONS = ("previous", "efe-selected", "efe-kissme")


def previous_model(seed):
    lock = load(LOCK)
    if seed not in lock["seeds"]:
        raise ValueError(f'Available training seeds: {lock["seeds"]}')
    candidate = lock["selected"]["classic"]
    entry = lock["candidates"][candidate]
    run = Path(entry["directory"]) / f"seed-{seed}"
    fit_path = run / "locked_runs.json"
    if digest(fit_path) != lock["fit_lock_sha256"][str(fit_path)]:
        raise ValueError("Fit lock changed")
    record = load(fit_path)["models"][entry["model"]]
    model_path = run / entry["model"] / "model.joblib"
    return candidate, model_path, record["model_sha256"], record["validation"]["threshold"], None


def resolve_model(choice, seed):
    if choice not in MODEL_OPTIONS:
        raise ValueError(f"Unknown model choice {choice}")
    if choice == "previous":
        return previous_model(seed)
    if not EFE_LOCK.is_file():
        raise FileNotFoundError(f"EFE validation selection is not yet available at {EFE_LOCK}")
    lock = load(EFE_LOCK)
    if digest(LOCK) != lock["inputs"][str(LOCK)]:
        raise ValueError("Previous cohort differs from EFE validation lock")
    arm = lock["selected"]["classic"]["arm"] if choice=="efe-selected" else "evolution_kissme"
    if arm == "previous":
        return previous_model(seed)
    runs = lock["routes"]["classic"][arm]
    if str(seed) not in runs:
        raise ValueError(f"Available training seeds: {sorted(runs)}")
    record = runs[str(seed)]
    if record["threshold"] != record["validation"]["threshold"]:
        raise ValueError("Threshold in EFE selection differs from validation record")
    path = EFE_LOCK.parent / "models" / "classic" / arm / f"seed-{seed}" / "model.joblib"
    return arm, path, record["sha256"][str(path)], record["threshold"], record["program_id"]


def score_two(left, right, seed=42, model="previous"):
    candidate, path, expected, threshold, program_id = resolve_model(model,seed)
    if digest(path) != expected:
        raise ValueError("Serialized model changed")
    estimator = joblib.load(path)
    if not np.isfinite(threshold) or estimator.threshold != threshold:
        raise ValueError("Serialized model threshold differs from validation lock")
    families = CLASSIC if program_id is not None else estimator.families
    values = [classic_features(left),classic_features(right)]
    batch = {family:np.stack([v[family] for v in values]) for family in families}
    score = float(estimator.score(batch,np.array([0]),np.array([1]))[0])
    if not np.isfinite(score):
        raise ValueError("Nonfinite decision score")
    result = dict(model=candidate,seed=seed,decision_score=score,validation_threshold=threshold,
                  prediction=int(score>=threshold),predicted_label="同书手" if score>=threshold else "异书手")
    if model != "previous":
        result.update(requested_model=model,route="classic",program_id=program_id)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_a",type=Path)
    parser.add_argument("image_b",type=Path)
    parser.add_argument("--seed",default=42,type=int)
    parser.add_argument("--model",choices=MODEL_OPTIONS,default="previous")
    args=parser.parse_args()
    print(json.dumps(score_two(args.image_a,args.image_b,args.seed,args.model),indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
