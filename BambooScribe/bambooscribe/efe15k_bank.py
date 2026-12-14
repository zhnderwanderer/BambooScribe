"""Construct pair primitives. Fit response models only on training edges, excluding both endpoint folds."""
import json
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from gpu4060.profile import profiles
from .efe15k_features import CACHE,SEEDS,load_features,load_images,read_pairs
from .evolutionary_features import pair_bank

VIEWS={
    'mix':json.load(open('gpu4060/selected.json'))[0]['names'],
    'gray':['o_avg3','o_avg6','o_std3','o_std6','o_avg9','o_cls6','o_cls9'],
    'ink':['b_avg6','b_avg9','i_hinge','shape','lbp'],
    'local':['o_avg3','o_avg6','o_std3','o_std6'],
    'texture':['i_hinge','lbp','shape','hog']
}


def response_bank(z,a,b):
    x,y=z[a],z[b]
    xy=x*y
    u,v=x.max(1),y.max(1)
    shared=xy.max(1)
    total=xy.sum(1)
    return dict(cos=total,overlap=np.minimum(x,y).sum(1)/np.maximum(np.maximum(x,y).sum(1),1e-9),
                shared=shared,common_peak=shared/np.maximum(u*v,1e-9),
                min_peak=np.minimum(u,v),max_peak=np.maximum(u,v),peak_gap=abs(u-v),
                affinity=np.sqrt(xy).sum(1)/np.maximum(np.sqrt(x.sum(1)*y.sum(1)),1e-9),
                agreement=(x.argmax(1)==y.argmax(1)).astype(float),
                sharp=(xy*xy).sum(1)/np.maximum(np.linalg.norm(x*x,axis=1)*np.linalg.norm(y*y,axis=1),1e-9))


def assignments(df,training):
    """Group entire slips. Balanced within training scribe, no identity supplied to prediction."""
    rng=np.random.default_rng(64037)
    folds=np.full(len(df),-1)
    for _,rows in df.iloc[training].groupby('scribe_id'):
        slips=rows.slip_id.unique()
        mapping=dict(zip(rng.permutation(slips),np.arange(len(slips))%5))
        folds[rows.index]=rows.slip_id.map(mapping)
    assert df.assign(fold=folds).groupby('slip_id').fold.nunique().max()==1
    return folds


def comparisons(raw,train,keep,a,b):
    ids,ab=np.unique(np.r_[a,b],return_inverse=True)
    assert not np.any(keep[ids])
    values={}
    for name,names in VIEWS.items():
        z=profiles([raw[k] for k in names],keep,train,ids)
        for k,v in response_bank(z,*ab.reshape(2,-1)).items():
            values[name+'_'+k]=v
    return pd.DataFrame(values)


def flat(raw,a,b):
    bank=pair_bank({k:raw[k] for k in ('hog','lbp','shape')},a,b)
    for name in [*VIEWS['mix'],'background']:
        x=raw[name]
        for start in range(0,len(a),1024):
            sl=slice(start,start+1024)
            u,v=x[a[sl]],x[b[sl]]
            dot=(u*v).sum(1)/np.maximum(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1),1e-9)
            if start==0:sim=np.empty(len(a))
            sim[sl]=(1+dot)/2
        bank['pixel_'+name]=sim
    return bank


def build(seed,df,raw):
    train,_=read_pairs(df,f'train_{seed}')
    va,_=read_pairs(df,'val')
    a,b,_=train
    folds=assignments(df,np.flatnonzero(df.split=='train'))
    pieces=[]
    for i in range(5):
        for j in range(i,5):
            loc=np.flatnonzero((np.minimum(folds[a],folds[b])==i)&(np.maximum(folds[a],folds[b])==j))
            keep=(folds>=0)&(folds!=i)&(folds!=j)
            result=comparisons(raw,train,keep,a[loc],b[loc])
            result.index=loc
            pieces.append(result)
        print('OOF',seed,i+1,flush=True)
    bank=pd.concat(pieces).sort_index()
    assert np.array_equal(bank.index,np.arange(len(a)))
    valid=comparisons(raw,train,folds>=0,*va[:2])
    for split,x,t in [('train',bank,train),('val',valid,va)]:
        x=pd.concat([x,flat(raw,*t[:2])],axis=1)
        assert np.isfinite(x.to_numpy()).all()
        x.clip(0,1).to_parquet(CACHE/f'{seed}_{split}.parquet',index=False)
    print('Ready',seed,flush=True)


if __name__=='__main__':
    df=load_images()
    raw=load_features(df)
    with threadpool_limits(limits=4):
        for seed in (tuple(map(int,sys.argv[1:])) or SEEDS):
            build(seed,df,raw)
