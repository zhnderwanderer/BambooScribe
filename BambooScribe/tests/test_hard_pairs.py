from collections import Counter

import numpy as np
import pandas as pd
import pytest

from bambooscribe.hard_pairs import mine
from bambooscribe.split import controlled_pairs


def test_mining_respects_exposure_and_writer_quotas():
    rng = np.random.default_rng(4)
    ids = np.array([f"g-{i:02}" for i in range(36)])
    writers = np.repeat(["A", "B", "C"], 12)
    writer = dict(zip(ids, writers))
    vectors = rng.normal(size=(36, 10))
    similarity = vectors @ vectors.T
    base = controlled_pairs(pd.DataFrame({"image_id": ids, "scribe_id": writers}), 90, seed=2)
    target, log = mine(ids, writers, similarity, base, 50, seed=7)
    repeat, _ = mine(ids, writers, similarity, base, 50, seed=7)
    assert target.equals(repeat)
    assert len(target) == len(base) == target.pair_id.nunique()
    def strata(table):
        return Counter((tuple(sorted([writer[a],writer[b]])),lab) for a,b,lab in
                       table[["image_a","image_b","label"]].itertuples(index=False,name=None))
    assert strata(target) == strata(base)
    for w, maximum in log["writer_max_reuse_mined"].items():
        assert maximum <= log["writer_max_reuse_baseline"][w]
    assert log["replacements"] > 0
    wrong = base.copy()
    wrong.loc[0, "image_a"] = "held-out-id"
    with pytest.raises(ValueError, match="outside training"):
        mine(ids, writers, similarity, wrong, 50, seed=7)
