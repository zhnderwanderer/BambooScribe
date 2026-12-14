"""Evaluate locked Siamese weights under fixed alternative pair multiplicities."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from .experiment import digest, read_table, write_json
from .external_heldout import BASE as EXTERNAL, COVERAGE, ROWS, UNIQUE, load
from .model import measure
from .siamese import BASE, CONFIG, DEFAULT_OUTPUT, SVM_COHORT, ImageFold, check_file, pair_data, protocol, scores
from .siamese_model import WangSiameseEncoder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["cpu","mps","cuda"],default="mps" if torch.backends.mps.is_available() else "cpu")
    args=parser.parse_args()
    torch.set_num_threads(3)
    cfg=load(CONFIG)
    cover=load(COVERAGE)
    data=protocol()
    lockfile=DEFAULT_OUTPUT/"cohort_lock.json"
    lock=load(lockfile)
    check_file(SVM_COHORT,lock["svm_cohort_sha256"])
    check_file(CONFIG,lock["config_sha256"])
    check_file(BASE/"protocol.json",lock["protocol_sha256"])
    check_file(BASE/"images.csv",cover["image_split_sha256"])
    check_file(EXTERNAL/"test_pairs.csv",cover["source_sha256"])
    balanced=BASE/"test_balanced.csv"
    check_file(balanced,lock["test_sha256"])
    for file in (UNIQUE,ROWS):
        check_file(file,cover["hashes"][file.name])
    fold=ImageFold(read_table(BASE/"images.csv"),"test",args.device)
    uq,iu,ju,yu=pair_data(fold,UNIQUE,{"sha256":cover["hashes"]})
    local,il,jl,yl=pair_data(fold,balanced,data)
    repeated=read_table(ROWS)
    ids=pd.Index(uq.pair_id)
    idx=ids.get_indexer(repeated.pair_id)
    if len(uq)!=cover["eligible_unique_pairs"] or len(idx)!=cover["eligible_rows"] or np.any(idx<0):
        raise ValueError("Coverage count or identifiers disagree")
    if not np.array_equal(repeated.label.astype(int),yu[idx]):
        raise ValueError("Original row label differs from unique pair")
    ordered=np.sort(repeated[["source_image_1","source_image_2"]].to_numpy(),axis=1)
    if not np.array_equal(ordered,uq.iloc[idx][["image_a","image_b"]].to_numpy()):
        raise ValueError("Original row endpoints differ from assigned unique pair")
    positions=ids.get_indexer(local.pair_id)
    overlap=positions>=0
    if not np.array_equal(uq.iloc[positions[overlap]][["image_a","image_b","label"]].to_numpy(),
                          local.loc[overlap,["image_a","image_b","label"]].to_numpy()):
        raise ValueError("Overlapping pair identifiers have different endpoints or labels")
    rows=[]
    checks=[]
    for seed in cfg["seeds"]:
        run=DEFAULT_OUTPUT/f"seed-{seed}"
        fitfile=run/"locked_run.json"
        check_file(fitfile,lock["locks"][str(seed)])
        fit=load(fitfile)
        ckp=run/"best.pt"
        check_file(ckp,fit["checkpoint_sha256"])
        check_file(Path(__file__).with_name("siamese_model.py"),fit["code_sha256"]["siamese_model.py"])
        check_file(Path(__file__).with_name("siamese.py"),fit["code_sha256"]["siamese.py"])
        prior=load(run/"test_metrics.json")
        check_file(fitfile,prior["fit_lock_sha256"])
        check_file(balanced,prior["test_sha256"])
        ref=run/"test_predictions.parquet"
        check_file(ref,prior["predictions_sha256"])
        threshold=fit["threshold"]
        if threshold!=prior["threshold"]:
            raise ValueError("Test threshold differs from validation lock")
        net=WangSiameseEncoder().to(device=args.device,memory_format=torch.channels_last)
        net.load_state_dict(torch.load(ckp,map_location="cpu",weights_only=True)["model"])
        # One pass through the 1518 images. Scores uses negative Euclidean distance.
        all_scores=scores(net,fold,(None,np.r_[iu,il],np.r_[ju,jl],None))
        su,sl=np.split(all_scores,[len(uq)])
        saved=pd.read_parquet(ref).set_index("pair_id").loc[local.pair_id]
        if not np.array_equal(saved[["image_a","image_b","label"]].to_numpy(),
                              local[["image_a","image_b","label"]].to_numpy()):
            raise ValueError("Archived controlled test endpoints differ")
        np.testing.assert_allclose(sl,saved.score.to_numpy(),rtol=1e-5,atol=1e-6)
        if not np.array_equal(sl>=threshold,saved.prediction.astype(bool)):
            raise ValueError("Replay changes a locked decision")
        np.testing.assert_array_equal(su[positions[overlap]],sl[overlap])
        checks.append(dict(seed=seed,checkpoint_sha256=digest(ckp),fit_lock_sha256=digest(fitfile),
                           frozen_threshold=threshold,earlier_balanced_predictions_sha256=digest(ref),
                           max_score_difference_all_2400=float(np.max(np.abs(sl-saved.score))),
                           max_score_difference_overlap_to_archive=float(np.max(np.abs(su[positions[overlap]]-saved.score[overlap]))),
                           changed_balanced_predictions=0))
        for unit,label,sc in (("external_repeated_rows",yu[idx],su[idx]),("external_unique_pairs",yu,su),
                              ("project_balanced_pairs",yl,sl)):
            val=measure(label,sc,threshold)
            rows.append(dict(seed=seed,unit=unit,**val))
        print(seed,"verified",flush=True)
    grouped=pd.DataFrame(rows).groupby("unit")[["accuracy","balanced_accuracy","auc"]]
    report=dict(command="python -m bambooscribe.siamese_pairing_sensitivity --device "+args.device,
                device=args.device,score="negative Euclidean distance between frozen 10D embeddings",
                seeds=cfg["seeds"],fold_images=len(fold.ids),external_unique_images=cover["images_in_eligible_pairs"],
                coverage_sha256=digest(COVERAGE),cohort_sha256=digest(lockfile),
                external_rows_sha256=digest(ROWS),external_unique_sha256=digest(UNIQUE),balanced_pairs_sha256=digest(balanced),
                overlap=dict(unique_pairs=int(overlap.sum()),positive=int(yl[overlap].sum()),
                             negative=int((1-yl[overlap]).sum()),external_row_occurrences=int(repeated.pair_id.isin(local.pair_id).sum())),
                checks=checks,results=rows,three_seed_mean=grouped.mean().to_dict(orient="index"),
                three_seed_sample_std=grouped.std().to_dict(orient="index"))
    write_json(EXTERNAL/"siamese_pairing_sensitivity.json",report)
    print(grouped.mean().to_string())


if __name__=="__main__":
    main()
