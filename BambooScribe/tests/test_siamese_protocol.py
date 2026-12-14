from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bambooscribe.experiment import digest
from bambooscribe.siamese import pair_data


def test_siamese_pairs_must_match_committed_hash_writer_labels_and_fold(tmp_path):
    path = tmp_path / 'pairs.csv'
    fold = SimpleNamespace(ids=pd.Index(['a', 'b', 'c']), writers=np.array(['A', 'A', 'B']))
    valid = pd.DataFrame([['p','a','b',1],['q','c','a',0]],
                         columns=['pair_id','image_a','image_b','label'])
    valid.to_csv(path, index=False)
    manifest = {'sha256':{path.name:digest(path)}}
    _,left,right,labels = pair_data(fold,path,manifest)
    assert list(zip(left,right,labels)) == [(0,1,1),(2,0,0)]

    for col, value in [('image_a','outside-fold'),('label',0),('image_a','b')]:
        damaged = valid.copy()
        damaged.loc[0,col] = value
        damaged.to_csv(path,index=False)
        with pytest.raises(ValueError):
            pair_data(fold,path,manifest)
        with pytest.raises(ValueError):
            pair_data(fold,path,{'sha256':{path.name:digest(path)}})
