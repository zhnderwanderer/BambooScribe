import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from bambooscribe.evolutionary_features import ProgramTransformer, base_feature_names, feature_catalog, pair_bank


def raw_fixture():
    rng = np.random.default_rng(1108)
    shape = rng.uniform(size=(5,32))
    shape[:,7:12] = np.sort(shape[:,7:12],axis=1)
    return dict(hog=rng.uniform(size=(5,1764)), lbp=rng.uniform(size=(5,112)),
                shape=shape, dinov2=rng.normal(size=(5,384)))


def test_column_descriptions_bounds_swap_and_empty_ink():
    raw = raw_fixture()
    for v in raw.values():
        v[0] = 0
    a,b = np.array([0,0,1,2]), np.array([0,1,3,4])
    data = pair_bank(raw,a,b)
    assert tuple(data.columns) == base_feature_names(True) == tuple(feature_catalog(True))
    assert len(base_feature_names(False)) == 34
    assert (data.to_numpy() >= 0).all() and (data.to_numpy() <= 1).all()
    pd.testing.assert_frame_equal(data,pair_bank(raw,b,a),check_exact=True)
    assert data.loc[0,"hog_block_hellinger_mean"] == 0
    for name in ("hog_outer_hellinger","lbp_fine_intersection_loss","contour_direction_chi2"):
        assert data.loc[1,name] == pytest.approx(1)
    assert data.loc[1,"dinov2_cosine"] == .5


def test_known_spatial_and_width_positions():
    raw=raw_fixture()
    for v in raw.values():
        v[:]=0
    # The middle HOG block, in one cell and direction of the second image.
    raw["hog"][1].reshape(7,7,4,9)[3,3,2,8]=1
    # First quadrant of the coarse LBP histogram. Fine radius remains empty.
    raw["lbp"][1,40+7]=1
    # Width statistics begin at mean=6; q10..q90=7..11; contour hist=12..23.
    raw["shape"][1,6:12]=[3,1,2,3,4,5]
    raw["shape"][1,24]=1
    result=pair_bank(raw,[1],[0]).iloc[0]
    assert result.hog_center_hellinger==pytest.approx(1/9)
    assert result.hog_outer_hellinger==0
    assert result.hog_block_chi2_mean==pytest.approx(1/49)
    assert result.lbp_fine_hellinger_mean==0
    assert result.lbp_coarse_hellinger_mean==pytest.approx(.25)
    assert result.width_mean_max==pytest.approx(.75)
    assert result.width_iqr_rel==1 and result.contour_turn_hellinger==1
    assert result.contour_direction_hellinger==0


def test_training_pruning_does_not_consume_labels_or_reestimate_on_new_rows(tmp_path):
    bank=pd.DataFrame({"hog_cosine":[0.,.2,.8], "ink_fraction_abs":[0.,.3,.1], "endpoint_rate_abs":[0.,0.,0.]})
    tokens=["hog_cosine","mul(hog_cosine,ink_fraction_abs)","mul(ink_fraction_abs,hog_cosine)",
            "sqrt(hog_cosine)","sq(ink_fraction_abs)","mean(hog_cosine,ink_fraction_abs)",
            "rel(hog_cosine,ink_fraction_abs)","gap(hog_cosine,ink_fraction_abs)","endpoint_rate_abs"]
    model=clone(ProgramTransformer(tokens)).fit(bank,y=object())
    assert len(model.get_feature_names_out())==7
    changed=bank.iloc[[1]].copy()
    changed["endpoint_rate_abs"]=.8
    result=model.transform(changed)
    np.testing.assert_allclose(result[0],[.2,.06,.2**.5,.09,.25,.2,.1])
    path=tmp_path/"transformer.joblib"
    joblib.dump(model,path)
    np.testing.assert_equal(joblib.load(path).transform(changed),result)


@pytest.mark.parametrize("token", ["__import__('os')","x.__class__","mul(hog_cosine,eval(1))",
                                  "mul(ink_fraction_abs,source_group)","pow(hog_cosine)","sqrt(hog_cosine,ink_fraction_abs)"])
def test_rejects_unsupported_or_nested_tokens(token):
    with pytest.raises(ValueError,match="Unknown expression"):
        ProgramTransformer([token]).fit(pd.DataFrame({"hog_cosine":[0.,.3],"ink_fraction_abs":[0.,.1]}))


def test_rejects_metadata_invalid_rows_and_shape_drift():
    raw=raw_fixture()
    with pytest.raises(ValueError):
        pair_bank(dict(raw,scribe_id=np.array([1]*5)),[1],[2])
    with pytest.raises(ValueError):
        pair_bank(raw,[-1],[2])
    raw["shape"][2,1]=np.nan
    # Unused images cannot influence fitting-fold features.
    pair_bank(raw,[0],[1])
    with pytest.raises(ValueError,match="Invalid numerical"):
        pair_bank(raw,[2],[1])
    model=ProgramTransformer(["hog_cosine"]).fit(pd.DataFrame({"hog_cosine":[.1,.5]}))
    with pytest.raises(ValueError):
        model.transform(pd.DataFrame({"hog_cosine":[.5],"label":[1]}))
