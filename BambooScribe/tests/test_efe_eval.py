import itertools

import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from bambooscribe.efe_eval import CLASSIC, OuterSVM, image_folds, pair_indices
from bambooscribe.model import VerificationModel


def test_image_folds_keep_groups_and_only_outer_train():
    ids = [f"i{i:03}" for i in range(36)]
    rows = pd.DataFrame({"image_id": ids, "scribe_id": np.repeat(["A","B","C"], 12),
                         "split": "train", "family": [f"g{i//2:02}" for i in range(36)]})
    split = image_folds(rows)
    assert split.groupby("inner_group").inner_fold.nunique().max() == 1
    assert split.groupby(["scribe_id","inner_fold"]).size().eq(4).all()
    assert split.equals(image_folds(rows.sample(frac=1, random_state=29)).sort_index())
    with pytest.raises(ValueError,match="outer training"):
        image_folds(rows.assign(split="test"))
    with pytest.raises(ValueError,match="cross-scribe"):
        image_folds(rows.assign(source_group="same"))


def test_pair_indices_reject_contamination():
    images = pd.DataFrame({"image_id":["a","b","c","d"],"scribe_id":["one","one","two","two"]})
    pairs = pd.DataFrame({"image_a":["a","b"],"image_b":["b","d"],"pair_id":["x","y"],"label":[1,0]})
    a,b,y = pair_indices(images,pairs)
    assert list(a)==[0,1] and list(b)==[1,3] and list(y)==[1,0]
    with pytest.raises(ValueError,match="outside fold"):
        pair_indices(images,pairs.assign(image_b=["b","external"]))
    with pytest.raises(ValueError,match="labels disagree"):
        pair_indices(images,pairs.assign(label=[0,1]))


def test_outer_raw_matches_original_and_program_round_trip(tmp_path):
    rng = np.random.default_rng(9)
    raw = {name:rng.uniform(size=(24,dim)).astype("float32") for name,dim in
           [("hog",1764),("lbp",112),("shape",32)]}
    raw["shape"][:,7:12] = np.sort(raw["shape"][:,7:12], axis=1)
    a,b=np.asarray(list(itertools.combinations(range(24),2))).T
    y=((a//4)==(b//4)).astype(int)
    with threadpool_limits(limits=1):
        reference=VerificationModel(CLASSIC,"svm",c=1.,use_metric=True).fit(raw,a,b,y)
        simple=OuterSVM("classic",None,True).fit(raw,a,b,y)
        np.testing.assert_allclose(simple.score(raw,a,b),reference.score(raw,a,b),rtol=1e-10,atol=1e-10)
        model=OuterSVM("classic",["hog_cosine","width_mean_rel"],True).fit(raw,a,b,y)
        scores=model.score(raw,a,b)
        np.testing.assert_allclose(scores,model.score(raw,b,a),rtol=1e-8,atol=1e-8)
        path=tmp_path/"model.joblib"
        joblib.dump(model,path)
        np.testing.assert_array_equal(scores,joblib.load(path).score(raw,a,b))
