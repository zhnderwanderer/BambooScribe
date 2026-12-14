"""Paired within-scribe slip cluster bootstrap. Predictions and thresholds never refit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT=Path('results/efe15k')
REPORT=Path('reports/efe15k')
SEEDS=[42,123,2026]


def weights(images,a,b,n=2000):
    rng=np.random.default_rng(1445)
    ix,keys=pd.factorize(images.slip_id)
    counts=np.zeros((n,len(keys)),dtype=np.int16)
    for _,part in images[images.split.eq('test')].groupby('scribe_id'):
        loc=np.unique(ix[part.index])
        counts[:,loc]=rng.multinomial(len(loc),np.full(len(loc),1/len(loc)),size=n)
    # Resample a within-slip pair once for each draw of its slip, not the square.
    return counts[:,ix[a]]*np.where(ix[a]==ix[b],1,counts[:,ix[b]])


def analyze(families):
    from bambooscribe.efe15k_features import load_images,read_pairs
    REPORT.mkdir(exist_ok=True,parents=True)
    images=load_images()
    (a,b,y),ids=read_pairs(images,'test')
    w=weights(images,a,b)
    groups={'same_slip':images.slip_id.values[a]==images.slip_id.values[b],
            'other_slip_same_article':(images.slip_id.values[a]!=images.slip_id.values[b])&(images.article.values[a]==images.article.values[b]),
            'different_article_same_hand':(images.article.values[a]!=images.article.values[b])&(y==1),
            'different_hand':y==0}
    assert np.all(sum(x.astype(int) for x in groups.values())==1)
    scores,guesses,by_seed,by_group,details={},{},[],[],[]
    for family in families:
        read=pd.read_parquet(OUT/f'{family}_scores.parquet')
        assert np.array_equal(read.pair_id,ids) and np.array_equal(read.label,y)
        metrics=pd.read_csv(OUT/f'{family}_test.csv',converters={'threshold':float})
        by_seed.append(metrics)
        for name,m in metrics.groupby('name'):
            m=m.set_index('seed').loc[SEEDS]
            s=np.stack([read[f'{name}_{seed}'] for seed in SEEDS])
            pred=s>=m.threshold.to_numpy()[:,None]
            assert np.allclose((pred==y).mean(1),m.accuracy) and np.allclose([roc_auc_score(y,q) for q in s],m.auc)
            scores[name]=s
            guesses[name]=pred
            for subset,take in groups.items():
                by_group.append(dict(name=name,subset=subset,n=take.sum(),correct=(pred[:,take]==y[take]).mean()))
            for writer in sorted(images.scribe_id.unique()):
                take=(images.scribe_id.values[a]==writer)&(y==1)
                details.append(dict(name=name,scribe=writer,positive_pairs=take.sum(),recall=pred[:,take].mean()))
    data=pd.concat(by_seed,ignore_index=True)
    means=data.groupby('name')[['accuracy','auc','far','frr','f1','eer']].mean()
    means['accuracy_sd']=data.groupby('name').accuracy.std()
    means.to_csv(REPORT/'summary.csv')
    pd.DataFrame(by_group).to_csv(REPORT/'by_group.csv',index=False)
    pd.DataFrame(details).to_csv(REPORT/'by_scribe.csv',index=False)
    compare=[('auto16_svm',x) for x in ['published_svm','control_svm','manual_svm','primitive8_svm','all94_lr']]
    compare.extend([(r+'_efe',r+'_raw') for r in families if r!='search'])
    delta=[]
    for name,ref in compare:
        diff=((guesses[name]==y).astype(float)-(guesses[ref]==y)).mean(0)
        z=np.mean([(w[:,y==l]@diff[y==l])/w[:,y==l].sum(axis=1) for l in [0,1]],axis=0)
        lo,hi=np.quantile(z,[.025,.975])
        delta.append(dict(model=name,baseline=ref,delta_ba=diff.mean(),lo=lo,hi=hi,
                          delta_auc=means.loc[name,'auc']-means.loc[ref,'auc']))
    pd.DataFrame(delta).to_csv(REPORT/'paired.csv',index=False)
    print(pd.DataFrame(delta).to_string(index=False))
    print(means.to_string())
    pd.DataFrame({'pair_id':ids,'image_a':images.image_id.values[a],'image_b':images.image_id.values[b],
                  'label':y,**{f'{name}_{seed}':guesses[name][i].astype(int)
                 for name in ['published_svm','auto16_svm'] for i,seed in enumerate(SEEDS)}}).to_csv(REPORT/'decisions.csv',index=False)


if __name__=='__main__':
    import sys
    analyze(sys.argv[1:] or ['search','classic','fusion'])
