"""Offline feature cache for CHUBS-15k. Run from BambooScribe."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .experiment import digest
from .features import classic_features

DATA=Path(os.environ.get('CHUBS_BUNDLE','artifacts/gpu-test/bundle'))
CACHE=Path('artifacts/efe15k')
OUT=Path('results/efe15k')
CHECKS=Path('gpu4060/checksums.json')
SEEDS=(42,123,2026)


def checked(name):
    if digest(DATA/name)!=json.loads(CHECKS.read_text())[name]:
        raise ValueError(f'Unexpected release asset: {name}')
    return DATA/name


def load_images():
    df=pd.read_csv(checked('images.csv'),dtype=str)
    assert len(df)==15000 and df.image_id.is_unique and df.sha256.is_unique
    assert df.groupby('slip_id').split.nunique().max()==1
    return df


def read_pairs(df,name):
    p=pd.read_csv(checked(name+'.csv'))
    a,b=(pd.Index(df.image_id).get_indexer(p[c]) for c in ['image_a','image_b'])
    y=p.label.to_numpy(int)
    assert (a>=0).all() and (a<b).all() and p.pair_id.is_unique and len(set(zip(a,b)))==len(a)
    assert df.split.iloc[np.r_[a,b]].eq(name.split('_')[0]).all()
    assert np.array_equal(df.scribe_id.values[a]==df.scribe_id.values[b],y)
    assert y.sum()==len(p)//2
    return (a,b,y),p.pair_id.values


def extract():
    df=load_images()
    folder=CACHE/'png'
    folder.mkdir(parents=True,exist_ok=True)
    paths=[]
    with ZipFile(checked('glyphs.zip')) as z:
        for row in df.itertuples():
            name=row.image_id+'.png'
            buf=z.read(name)
            assert hashlib.sha256(buf).hexdigest()==row.sha256
            path=folder/name
            path.write_bytes(buf)
            paths.append(path)
    with ProcessPoolExecutor(max_workers=5) as pool:
        records=[]
        for i,row in enumerate(pool.map(classic_features,paths,chunksize=48)):
            if i%2000==0: print('classic features',i,flush=True)
            records.append(row)
    np.savez(CACHE/'classic.npz',image_id=df.image_id.to_numpy(str),
             **{k:np.stack([r[k] for r in records]) for k in records[0]})


def load_features(df):
    result={}
    for path in (checked('features.npz'),CACHE/'classic.npz'):
        with np.load(path,allow_pickle=False) as f:
            assert np.array_equal(f['image_id'],df.image_id.values)
            for k in f.files:
                if k!='image_id':
                    result[k]=f[k]
                    assert np.isfinite(result[k]).all()
    return result


if __name__=='__main__':
    extract()
