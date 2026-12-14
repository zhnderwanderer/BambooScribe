from itertools import combinations

import pandas as pd
from bambooscribe.split import controlled_pairs, natural_pairs, positive_at, split_images


def archive():
    rows = []
    for writer in ('A','B','C'):
        for i in range(18):
            key = f'{writer}-{i}'
            rows.append(dict(image_id=key,path=f'{key}.png',scribe_id=writer,
                             source_split='train' if i<12 else 'test',sha256=key,
                             duplicate_group=key,original_image_id='',is_augmented=pd.NA))
    return pd.DataFrame(rows)


def test_unordered_pair_index_matches_enumeration():
    for n in range(2,18):
        ids = list(range(n))
        assert [positive_at(ids,i) for i in range(n*(n-1)//2)] == list(combinations(ids,2))


def test_transitive_groups_quarantined_before_pairing():
    source = archive()
    source.loc[source.image_id.eq('A-14'),'duplicate_group'] = 'A-0'
    source.loc[source.image_id.eq('A-1'),'original_image_id'] = 'A-0'
    source.loc[source.image_id.eq('A-2'),'is_augmented'] = True
    source.loc[source.image_id.eq('C-5'),'sha256'] = 'B-2'
    rows,dropped = split_images(source,42)
    reasons = dropped.set_index('image_id').reason
    assert set(reasons.index) == {'A-14','A-0','A-1','A-2','B-2','C-5'}
    assert all(reasons[i]=='spans_archive_folders' for i in ['A-14','A-0','A-1'])
    assert reasons['A-2']=='documented_augmentation'
    assert (rows.groupby('family').split.nunique() == 1).all()
    assert (rows.loc[rows.split.eq('test'),'source_split'] == 'test').all()
    second,_ = split_images(source.sample(frac=1,random_state=2),42)
    assert list(rows.image_id) == list(second.image_id)
    assert list(rows.split)==list(second.split)


def test_pair_capacity_labels_balance_and_seed():
    rows,_ = split_images(archive(),42)
    val = rows[rows.split.eq('val')]
    writers = val.set_index('image_id').scribe_id
    for make_pairs in (controlled_pairs,natural_pairs):
        pairs = make_pairs(val,1000,3)
        assert not pairs.duplicated(['image_a','image_b']).any()
        assert (pairs.image_a < pairs.image_b).all()
        labels = pairs.image_a.map(writers) == pairs.image_b.map(writers)
        assert (labels.astype(int)==pairs.label).all()
        pd.testing.assert_frame_equal(pairs,make_pairs(val,1000,3))
    assert controlled_pairs(val,1000,3).label.value_counts().nunique()==1
    assert len(natural_pairs(val,1000,3)) == len(val)*(len(val)-1)//2


def test_second_screen_edges_union_with_original_families():
    data = archive()
    data.loc[data.image_id.eq('A-1'),'duplicate_group']='A-0'
    _,removed=split_images(data,42,edges=[('A-1','A-15'),('B-2','C-8')])
    reasons=removed.set_index('image_id').reason.to_dict()
    assert {key for key,value in reasons.items() if value=='spans_archive_folders'}=={'A-0','A-1','A-15'}
    assert reasons['B-2']==reasons['C-8']=='conflicting_scribes'
