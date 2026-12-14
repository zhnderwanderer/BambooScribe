"""Regression checks for pair-only training and graph-derived SVM features."""
import numpy as np
import pytest

from bambooscribe.style_model import StyleProfile, cross_fit
from bambooscribe.style_search import groups


def test_transitivity_only_from_positive_edges():
    train = (np.array([0,1,2]), np.array([1,2,3]), np.array([1,1,0]))
    labels = groups(train, 4)
    assert labels[0] == labels[2] != labels[3]
    with pytest.raises(ValueError, match="Inconsistent"):
        groups((train[0], np.array([1,2,0]), train[2]), 4)


def test_new_images_are_inductive_and_swapping_is_symmetric():
    rng = np.random.default_rng(811)
    x = rng.normal(size=(16,8))
    config = dict(names=["data"], bandwidth=0, ridge=2, exponent=1)
    pairs = (np.array([0,2,4,6,8]),np.array([1,3,5,7,9]),np.ones(5))
    model = StyleProfile(config).fit({"data":x[:10]},pairs)
    small = model.features({"data":x[10:12]},[0],[1])
    large = model.features({"data":x[10:]},[1],[0])
    np.testing.assert_allclose(small,large,atol=1e-7)


def test_cross_fit_excludes_both_endpoints(monkeypatch):
    class Guard:
        def __init__(self, config):
            pass

        def fit(self, raw, pairs):
            self.seen = set(raw["shape"][:,0])
            return self

        def transform(self, raw, a, b):
            assert not self.seen.intersection(raw["shape"][:,0])
            return np.column_stack([raw["shape"][a],raw["shape"][b]]*2)

    monkeypatch.setattr("bambooscribe.style_model.PairFeatures", Guard)
    a,b = np.triu_indices(30,1)
    result = cross_fit({"shape":np.arange(30)[:,None]},(a,b,np.ones(len(a))),{})
    np.testing.assert_equal(result[:,:2],np.column_stack([a,b]))
