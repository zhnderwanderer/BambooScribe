"""Lock validation selection before evaluating the held-out pairs. No training or tuning here."""
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .efe15k_features import CACHE,OUT,SEEDS,load_images,load_features,read_pairs,checked,CHECKS
from .efe15k_bank import flat,comparisons
from .efe15k_legacy import arrays
from .efe15k_search import design
from .experiment import digest
from .model import measure
from .efe_design import write_once

RELEASE=Path('artifacts/gpu-test/output')


def read(p):
    return json.loads(p.read_text())


def lock(family):
    val=OUT/(family+'_val.json')
    meta=read(val)
    scores=pd.DataFrame(meta).groupby('name')[['accuracy','auc']].mean().sort_values(['accuracy','auc'],ascending=False)
    assert len(meta)==3*len(scores) and all({r['seed'] for r in meta if r['name']==m}==set(SEEDS) for m in scores.index)
    hashes={f"{r['name']}_{r['seed']}.joblib":digest(CACHE/f"{r['name']}_{r['seed']}.joblib") for r in meta}
    sources=[val,OUT/('programs.json' if family=='search' else family+'_library.json'),CHECKS,
             CACHE/'classic.npz',*sorted(Path('bambooscribe').glob('efe15k*.py'))]
    if family=='fusion':sources.append(CACHE/'dinov2.npz')
    record=dict(rule='mean validation BA, then AUC. All arms reported.',winner=scores.index[0],
                auc_leader=scores.auc.idxmax(),val=scores.to_dict('index'),thresholds={f"{r['name']}_{r['seed']}":r['threshold'] for r in meta},
                models=hashes,files={str(p):digest(p) for p in sources})
    write_once(OUT/(family+'_lock.json'),record)
    print('LOCKED',family,record['winner'],flush=True)


def test(family):
    record=read(OUT/(family+'_lock.json'))
    for path,value in record['files'].items():
        if digest(Path(path))!=value:raise ValueError('Changed selection input: '+path)
    table=load_images()
    (a,b,y),ids=read_pairs(table,'test')
    results=[]
    if family=='search':
        plan=read(OUT/'programs.json')['plan']
        raw=load_features(table)
        static=flat(raw,a,b)
    else:
        raw=arrays(table,family)
    preds=pd.DataFrame(dict(pair_id=ids,label=y))
    for seed in SEEDS:
        if family=='search':
            train=read_pairs(table,'train_'+str(seed))[0]
            pos=comparisons(raw,train,table.split.eq('train').to_numpy(),a,b)
            bank=pd.concat([pos,static],axis=1).clip(0,1)
            old=RELEASE/f'svm-{seed}'
            base=read(old/'metrics.json')
            assert base['signature']['data']==digest(CHECKS) and digest(old/'test.csv')==base['files']['test.csv']
            previous=pd.read_csv(old/'test.csv',float_precision='round_trip')
            assert np.array_equal(previous.pair_id,ids) and np.array_equal(previous.label,y)
            pred=previous.score.to_numpy()
            threshold=base['val']['threshold']
            assert np.array_equal(pred>=threshold,previous.prediction)
            results.append(dict(name='published_svm',seed=seed,**measure(y,pred,threshold)))
            preds[f'published_svm_{seed}']=pred
        for name in record['val']:
            token=f'{name}_{seed}'
            key=token+'.joblib'
            assert digest(CACHE/key)==record['models'][key]
            estimator=joblib.load(CACHE/key)
            if family=='search':
                program=plan[name.rsplit('_',1)[0]]
                scores=estimator.decision_function(design(bank,program))
            else:
                scores=estimator.score(raw,a,b)
            threshold=record['thresholds'][token]
            preds[token]=scores
            results.append(dict(name=name,seed=seed,**measure(y,scores,threshold)))
        print('scored',family,seed,flush=True)
    pd.DataFrame(results).to_csv(OUT/f'{family}_test.csv',index=False)
    preds.to_parquet(OUT/f'{family}_scores.parquet',index=False)
    print(pd.DataFrame(results).groupby('name')[['accuracy','auc','far','frr']].mean())


if __name__=='__main__':
    with threadpool_limits(limits=4):
        for family in sys.argv[1:]:
            lock(family)
            test(family)
