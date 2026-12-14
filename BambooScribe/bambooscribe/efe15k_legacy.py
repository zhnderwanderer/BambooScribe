"""Rescore old frozen formula libraries on the new training slips. No old sample scores reused."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .efe_eval import _prepare_fold,score_program,ROUTES,OuterSVM
from .efe15k_features import CACHE, OUT, SEEDS, load_images,read_pairs
from .efe15k_bank import assignments
from .split import controlled_pairs
from .model import validation_threshold, measure
from .experiment import write_json


def arrays(df,route):
    with np.load(CACHE/'classic.npz') as f:
        assert np.array_equal(f['image_id'],df.image_id)
        raw={k:f[k] for k in ROUTES['classic']}
    if route=='fusion':
        with np.load(CACHE/'dinov2.npz') as f:
            assert np.array_equal(f['image_ids'],df.image_id)
            raw['dinov2']=f['vectors']
    return raw


def search(route,df,raw):
    ix=np.flatnonzero(df.split=='train')
    rows=df.iloc[ix].copy()
    folds=[]
    # Deterministic within-scribe allocation of full slips, independent of test split.
    rng=np.random.default_rng(64491)
    for _,part in rows.groupby('scribe_id'):
        m={u:i%3 for i,u in enumerate(rng.permutation(part.slip_id.unique()))}
        rows.loc[part.index,'inner_fold']=part.slip_id.map(m)
    rows['inner_fold']=rows.inner_fold.astype(int)
    assert rows.groupby('slip_id').inner_fold.nunique().max()==1
    rows[['image_id','slip_id','inner_fold']].to_csv(OUT/'inner_folds.csv',index=False)
    for i in range(3):
        t=controlled_pairs(rows[rows.inner_fold!=i],1200,7710+i)
        v=controlled_pairs(rows[rows.inner_fold==i],600,8810+i)
        folds.append(_prepare_fold({k:x[ix] for k,x in raw.items()},rows,t,v,i,route))
    candidates=[]
    for group in ('fixed','random','oneshot','round1','round2','round3'):
        for r in json.loads((Path('configs/efe')/route/(group+'.json')).read_text()):
            candidates.append(dict(id=r['id'],program=r['program'],group=group))
    def evaluate(r):
        metrics=score_program(folds,r['program'])
        return {**r,**{k:metrics[k] for k in ('mean_auc','mean_ba','std_auc')},
                'fold_auc':[x['auc'] for x in metrics['folds']]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        scores=list(pool.map(evaluate,candidates))
    scores.sort(key=lambda s:(-s['mean_auc'],-s['mean_ba'],s['std_auc'],len(s['program'] or []),s['id']))
    write_json(OUT/(route+'_library.json'),scores)
    best=next(s for s in scores if s['program'])
    print(route,len(scores),best,flush=True)
    return best


def run(route):
    df=load_images()
    raw=arrays(df,route)
    best=search(route,df,raw)
    train_ix=np.flatnonzero(df.split=='train')
    remap=np.full(len(df),-1)
    remap[train_ix]=np.arange(len(train_ix))
    subset={k:x[train_ix] for k,x in raw.items()}
    (va,vb,vy),_=read_pairs(df,'val')
    def fit(spec):
        seed,add=spec
        name=route+('_efe' if add else '_raw')
        (a,b,y),_=read_pairs(df,'train_'+str(seed))
        model=OuterSVM(route,best['program'] if add else None,kissme=True)
        model.fit(subset,remap[a],remap[b],y)
        pred=model.score(raw,va,vb)
        metrics=measure(vy,pred,validation_threshold(vy,pred))
        joblib.dump(model,CACHE/f'{name}_{seed}.joblib')
        print(name,seed,'val',metrics['accuracy'],metrics['auc'],flush=True)
        return dict(name=name,seed=seed,program_id=best['id'] if add else None,**metrics)
    with ThreadPoolExecutor(max_workers=3) as pool:
        scores=list(pool.map(fit,[(s,t) for t in [True,False] for s in SEEDS]))
    write_json(OUT/(route+'_val.json'),scores)


if __name__=='__main__':
    with threadpool_limits(1):
        for route in sys.argv[1:] or ('classic','fusion'):
            run(route)
