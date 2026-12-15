"""Read the locked model list and compute test scores. Never optimize with test labels."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from .arc_head import features,pair_features
from .arc_views import ROOT,KEYS
from .arc_search import DEST,HEADS,merge,score
from .efe15k_features import SEEDS,CACHE,OUT,load_images,load_features,read_pairs
from .efe15k_bank import flat,comparisons
from .efe15k_search import design
from .efe_design import write_once
from .experiment import digest
from .model import measure

INTERVENTIONS=('smooth','median','flat')
def altered(df,kind):
    take=df.split.eq('test').to_numpy()
    with np.load(ROOT/(kind+'.npz')) as f:
        indices=take if kind=='flat' else slice(None)
        assert np.array_equal(f['image_id'][indices],df.image_id[take])
        return {'o_'+k:f[k][indices] for k in KEYS}

def old_banks(df,seed,a,b,base,changes):
    # Fit each old ridge transform once. Only gray DINO inputs differ for replicated test rows.
    train=read_pairs(df,f'train_{seed}')[0]
    te=np.flatnonzero(df.split=='test')
    where=np.full(len(df),-1)
    where[te]=np.arange(len(te))
    assert min(where[a].min(),where[b].min())>=0
    expanded={k:np.concatenate([x]+[v[k] if k in v else x[te] for v in changes.values()]) for k,x in base.items()}
    keep=np.r_[df.split.eq('train').to_numpy(),np.zeros(len(te)*len(changes),bool)]
    def indices(x):
        return np.concatenate([x]+[len(df)+i*len(te)+where[x] for i in range(len(changes))])
    ai,bi=indices(a),indices(b)
    values=pd.concat([comparisons(expanded,train,keep,ai,bi),flat(expanded,ai,bi)],axis=1).clip(0,1)
    return {k:values.iloc[i*len(a):(i+1)*len(a)].reset_index(drop=True)
            for i,k in enumerate(['standard',*changes])}

def evaluate():
    lock=json.loads((DEST/'lock.json').read_text())
    assert all(digest(k)==v for k,v in lock['files'].items())
    specs={h:json.loads((DEST/f'{h}.json').read_text()) for h in HEADS}
    for data in specs.values():
        assert all(digest(k)==v for k,v in data['files'].items())
    old=json.loads((OUT/'search_lock.json').read_text())
    prior=json.loads((OUT/'programs.json').read_text())['plan']['auto16']
    previous=pd.read_parquet(OUT/'search_scores.parquet')
    df=load_images()
    (a,b,y),ids=read_pairs(df,'test')
    assert np.array_equal(previous.pair_id,ids) and np.array_equal(previous.label,y)
    changes={k:altered(df,k) for k in INTERVENTIONS}
    raw=load_features(df)
    table={'pair_id':ids,'image_a':df.image_id.values[a],'image_b':df.image_id.values[b],'label':y}
    rows=[]
    def add(name,seed,values,threshold):
        assert np.isfinite(values).all()
        assert f'{name}_{seed}' not in table
        table[f'{name}_{seed}']=values
        rows.append(dict(name=name,seed=seed,**measure(y,values,threshold)))
    for seed in SEEDS:
        banks=old_banks(df,seed,a,b,raw,changes)
        key=f'auto16_svm_{seed}'
        path=CACHE/f'{key}.joblib'
        assert digest(path)==old['models'][path.name]
        original=joblib.load(path)
        for k,bank in banks.items():
            s=original.decision_function(design(bank,prior))
            if k=='standard':
                d=np.max(np.abs(s-previous[key]))
                print('baseline recheck',seed,d,flush=True)
                assert d<1e-3
                assert np.array_equal(s>=old['thresholds'][key],previous[key]>=old['thresholds'][key])
            add('old' if k=='standard' else 'old_'+k,seed,s,old['thresholds'][key])
        for h,spec in specs.items():
            kind=h.split('_')[0]
            x=features(df,'mix' if kind=='pairs' else kind)
            state=torch.load(ROOT/f'{h}_{seed}.pt',map_location='cpu',weights_only=True)
            for k in (['standard',*INTERVENTIONS] if h=='mix_25' else ['standard']):
                if k!='standard':
                    x[df.split.eq('test').to_numpy(copy=True),:len(KEYS)]=torch.from_numpy(np.stack(list(changes[k].values()),axis=1))
                feats=pair_features(state,x,a,b)
                for record in spec['records']:
                    if record['seed']!=seed:continue
                    name=record['name']
                    if k!='standard' and name!=lock['winner']:continue
                    key=f'{name}_{seed}'
                    model=joblib.load(ROOT/(key+'.joblib')) if record['kind'] else None
                    z=merge(feats,banks[k] if record['fusion'] else None)
                    pred=score(model,record['columns'],z)
                    threshold=lock['thresholds'][key]
                    add(name if k=='standard' else name+'_'+k,seed,pred,threshold)
            del x
        print('finished',seed,flush=True)
    pd.DataFrame(rows).to_csv(DEST/'test.csv',index=False)
    pd.DataFrame(table).to_parquet(DEST/'scores.parquet',index=False)
    write_once(DEST/'test_files.json',{str(p):digest(p) for p in [
        ROOT/'smooth.npz',ROOT/'median.npz',DEST/'lock.json',DEST/'scores.parquet',DEST/'test.csv',
        *[Path('bambooscribe')/f'arc_{name}.py' for name in ('intervene','score')]]})

if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):evaluate()
