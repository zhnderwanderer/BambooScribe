import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from bambooscribe.siamese_compare import SEEDS, paired_bootstrap, verified_predictions, weighted_auc


def test_weighted_auc_ties_and_zero_endpoint_weights():
    scores = np.array([.1, .1, .7, .7, .9, .9, .9])
    labels = np.array([0, 1, 1, 1, 0, 0, 1], dtype=bool)
    weights = np.array([2, 4, 0, 1, 3, 0, 2], dtype=float)
    order = np.argsort(scores)
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order]))]
    assert weighted_auc(labels, order, starts, weights) == pytest.approx(
        roc_auc_score(labels, scores, sample_weight=weights))


def test_identical_models_have_zero_paired_interval():
    images = pd.DataFrame({"image_id":list("abcd"),"split":"test","scribe_id":["a","a","b","b"]})
    pairs = pd.DataFrame({"image_a":["a","c","b","a"],"image_b":["b","d","c","d"],"label":[1,1,0,0]})
    scores = np.array([.8,.4,.2,.5])
    predictions = { (name,seed):(scores,scores>=.5) for name in ["siamese","svm"] for seed in SEEDS }
    values = paired_bootstrap(images,pairs,predictions,draws=100)
    assert (values[["difference","lower","upper"]]==0).all().all()


def test_verified_replay_rejects_changed_endpoint_and_threshold(tmp_path):
    pairs=pd.DataFrame(dict(image_a=["a"],image_b=["b"],label=[1],pair_id=["x"]))
    preds=pairs.assign(score=.51,prediction=1)
    p=tmp_path/"pred.parquet"
    preds.to_parquet(p,index=False)
    verified_predictions(p,pairs,.5)
    with pytest.raises(ValueError,match="threshold"):
        verified_predictions(p,pairs,.52)
    with pytest.raises(ValueError,match="image_b"):
        verified_predictions(p,pairs.assign(image_b="c"),.5)
