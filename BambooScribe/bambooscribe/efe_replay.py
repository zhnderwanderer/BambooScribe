"""Re-extract a fixed pair of raw validation images and compare with the saved scores."""
from pathlib import Path

import numpy as np
import pandas as pd

from .cohort import LOCK, load
from .experiment import digest, read_table, write_json
from .predict import EFE_LOCK, resolve_model, score_two


def main():
    seed=42
    path=Path("splits/archive_pilot")
    efe=load(EFE_LOCK)
    svm=load(LOCK)
    validation=path/"val.csv"
    if digest(validation)!=efe["inputs"][str(validation)]:
        raise ValueError("Validation manifest changed")
    image_table=path/"images.csv"
    if digest(image_table)!=efe["inputs"][str(image_table)]:
        raise ValueError("Image manifest changed")
    images=read_table(image_table).set_index("image_id")
    pair=read_table(validation).iloc[0]
    rows=images.loc[[pair.image_a,pair.image_b]]
    if not rows.split.eq("val").all():
        raise ValueError("Selected pair is outside validation images")
    left,right=rows.path
    for row in rows.itertuples():
        if digest(row.path)!=row.sha256:
            raise ValueError(f"Image hash mismatch: {row.path}")
    records={}
    for choice in ("previous","efe-selected","efe-kissme"):
        resolved, model_path, model_hash, threshold, program=resolve_model(choice,seed)
        if program is None:
            preds=model_path.parent/"val_predictions.parquet"
        else:
            preds=model_path.parent/"validation.parquet"
            stored_hash=efe["routes"]["classic"][resolved][str(seed)]["sha256"][str(preds)]
            if digest(preds)!=stored_hash:
                raise ValueError("Validation predictions changed")
        expected=pd.read_parquet(preds).set_index("pair_id").loc[pair.pair_id]
        if expected.image_a!=pair.image_a or expected.image_b!=pair.image_b or int(expected.label)!=int(pair.label):
            raise ValueError("Validation row differs from pair manifest")
        scored=score_two(left,right,seed,model=choice)
        swapped=score_two(right,left,seed,model=choice)
        for output in (scored,swapped):
            if output["prediction"]!=int(expected.prediction) or output["validation_threshold"]!=threshold:
                raise ValueError("Replayed decision or threshold differs")
            np.testing.assert_allclose(output["decision_score"],expected.score,atol=5e-6,rtol=1e-5)
        records[choice]=dict(**scored,model_sha256=model_hash,reference=str(preds),
                            reference_sha256=digest(preds),reference_score=float(expected.score),
                            reversed_score=swapped["decision_score"],absolute_score_difference=abs(scored["decision_score"]-expected.score))
    report=dict(command="python -m bambooscribe.efe_replay",selection="first row of fixed validation manifest",seed=seed,
                images=[{"image_id":r.Index,"path":r.path,"sha256":r.sha256} for r in rows.itertuples()],
                validation_manifest_sha256=digest(validation),efe_lock_sha256=digest(EFE_LOCK),
                previous_cohort_sha256=digest(LOCK),pair_id=pair.pair_id,label=int(pair.label),results=records)
    out=Path("reports/efe/inference_replay.json")
    write_json(out,report)
    print(out)


if __name__=="__main__":
    main()
