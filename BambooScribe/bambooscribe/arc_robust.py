"""Exploratory paired background augmentation after the original locked experiment.
Compare the 7-block gray-only head with or without mixed backgrounds, using same folds.
"""
import numpy as np
import json,torch,joblib
import pandas as pd
from threadpoolctl import threadpool_limits
from .arc_head import train_head,pair_features,features,tasks,MARGIN
from .arc_search import merge,score,search,classify,DEST
from .arc_views import ROOT,KEYS
from .arc_score import altered
from .efe15k_features import SEEDS,load_images,read_pairs
from .efe15k_bank import assignments
from .efe15k_search import design
from .model import measure,validation_threshold
from .efe_design import write_once
from .experiment import digest

def train(df):
    original=features(df,'gray')
    flat=features(df,'flat')
    tr=np.flatnonzero(df.split=='train')
    folds=assignments(df,tr)
    labels=np.full(len(df),-1)
    labels[tr]=pd.factorize(df.scribe_id.iloc[tr],sort=True)[0]
    va=read_pairs(df,'val')[0]
    y={};trainset={};valset={}
    for seed in SEEDS:
        a,b,t=read_pairs(df,'train_'+str(seed))[0]
        # Assign half of training images to constant backgrounds. Same assignment across folds.
        mixed=original.clone()
        chosen=np.random.default_rng(seed+601).permutation(tr)[:len(tr)//2]
        mixed[chosen]=flat[chosen]
        pieces=[]
        for i,j,rows,fit in tasks(folds,a,b):
            state=train_head(mixed,fit,labels[fit],seed+100*i+j,MARGIN)
            for k,x in enumerate((original,flat)):
                f=pair_features(state,x,a[rows],b[rows])
                f.index=rows+k*len(a)
                pieces.append(f)
        bank=pd.concat(pieces).sort_index()
        assert np.array_equal(bank.index,np.arange(2*len(a)))
        trainset[seed]=merge(bank)
        y[seed]=np.tile(t,2)
        state=train_head(mixed,tr,labels[tr],seed+777,MARGIN)
        torch.save(state,ROOT/f'robust_{seed}.pt')
        valset[seed]=merge(pd.concat([pair_features(state,x,*va[:2]) for x in (original,flat)],ignore_index=True))
    recipe=search(trainset,y)
    columns=recipe['selected']
    thresholds={};files={};val=[]
    for seed in SEEDS:
        target=np.tile(va[2],2)
        # Keep total weight equal to one row per pair.
        model=classify('lr').fit(design(trainset[seed],columns),y[seed],
                                 logisticregression__sample_weight=np.full(len(y[seed]),.5))
        joblib.dump(model,ROOT/f'robust_{seed}.joblib')
        pred=score(model,columns,valset[seed])
        th=validation_threshold(target,pred)
        thresholds[str(seed)]=th
        val.append(dict(seed=seed,**measure(target,pred,th)))
        for ext in ('pt','joblib'):
            f=ROOT/f'robust_{seed}.{ext}'
            files[str(f)]=digest(f)
    write_once(DEST/'robust_lock.json',dict(recipe=recipe,thresholds=thresholds,validation=val,files=files))

def evaluate(df):
    lock=json.loads((DEST/'robust_lock.json').read_text())
    assert all(digest(k)==v for k,v in lock['files'].items())
    normal=json.loads((DEST/'gray_25.json').read_text())
    (a,b,y),ids=read_pairs(df,'test')
    cross=(y==1)&(df.article.values[a]!=df.article.values[b])
    clean=features(df,'gray')
    previous=pd.read_parquet(DEST/'scores.parquet')
    assert np.array_equal(previous.pair_id,ids)
    summary=[];scores={'pair_id':ids,'label':y}
    for mode in ('original','flat','median','smooth'):
        x=clean.clone()
        if mode!='original':
            change=altered(df,mode)
            x[df.split.eq('test').to_numpy(copy=True)]=torch.from_numpy(np.stack([change['o_'+k] for k in KEYS],axis=1))
        for seed in SEEDS:
            for mixed in (False,True):
                tag='robust' if mixed else 'gray_25'
                state=torch.load(ROOT/f'{tag}_{seed}.pt',weights_only=True,map_location='cpu')
                f=merge(pair_features(state,x,a,b))
                if mixed:
                    th=lock['thresholds'][str(seed)]
                    cols=lock['recipe']['selected']
                    path=ROOT/f'robust_{seed}.joblib'
                else:
                    rec=next(r for r in normal['records'] if r['seed']==seed and r['name']=='gray_25_head_efe16_lr')
                    th=rec['threshold'];cols=rec['columns']
                    path=ROOT/f'gray_25_head_efe16_lr_{seed}.joblib'
                s=score(joblib.load(path),cols,f)
                if not mixed and mode=='original':np.testing.assert_allclose(s,previous[f'gray_25_head_efe16_lr_{seed}'],atol=1e-6)
                scores[f'{tag}_{mode}_{seed}']=s
                summary.append(dict(train=tag,view=mode,seed=seed,cross=float((s[cross]>=th).mean()),**measure(y,s,th)))
    pd.DataFrame(scores).to_parquet(DEST/'robust_scores.parquet',index=False)
    metrics=pd.DataFrame(summary)
    metrics.to_csv('reports/arc15k/robust.csv',index=False)
    print(metrics.groupby(['train','view'])[['accuracy','auc','far','frr','cross']].mean().to_string())

if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        df=load_images()
        train(df)
        evaluate(df)
