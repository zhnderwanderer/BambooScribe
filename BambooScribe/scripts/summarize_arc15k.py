"""Audit locked scores and estimate paired uncertainty clustered on test slips."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from bambooscribe.efe15k_features import SEEDS,load_images,read_pairs
from bambooscribe.experiment import digest
from bambooscribe.model import measure
from scripts.summarize_efe15k import weights

ROOT=Path('results/arc15k')
REPORT=Path('reports/arc15k')

def interval(w,diff,mask):
    counts=w[:,mask].sum(1)
    assert counts.min()>0
    return w[:,mask]@diff[mask]/counts

def compare(w,preds,y,cross,model,ref):
    corrected=(preds[model]==y)&(preds[ref]!=y)
    regressed=(preds[model]!=y)&(preds[ref]==y)
    d=corrected.mean(0)-regressed.mean(0)
    gain=(interval(w,d,y==1)+interval(w,d,y==0))/2
    lo,hi=np.quantile(gain,[.025,.975])
    c_lo,c_hi=np.quantile(interval(w,d,cross),[.025,.975])
    return dict(model=model,reference=ref,delta=d.mean(),lo=lo,hi=hi,
                corrected=corrected.sum(1).mean(),regressed=regressed.sum(1).mean(),
                net=d.sum(),delta_cross=d[cross].mean(),cross_lo=c_lo,cross_hi=c_hi)

def summarize():
    REPORT.mkdir(exist_ok=True,parents=True)
    lock=json.loads((ROOT/'lock.json').read_text())
    for name,h in json.loads((ROOT/'test_files.json').read_text()).items():
        assert digest(name)==h
    df=load_images()
    (a,b,y),ids=read_pairs(df,'test')
    data=pd.read_parquet(ROOT/'scores.parquet')
    metrics=pd.read_csv(ROOT/'test.csv',float_precision='round_trip')
    assert np.array_equal(ids,data.pair_id) and np.array_equal(y,data.label)
    scores=pd.read_csv(ROOT/'validation.csv',index_col='name')
    primary=lock['winner']
    peer=lock['pairs_only']
    w=weights(df,a,b)
    same=df.slip_id.values[a]==df.slip_id.values[b]
    article=df.article.values[a]==df.article.values[b]
    cross=(y==1)&(~article)
    groups={'same_slip':same,'same_work':article&~same,'cross':cross,'negative':y==0}
    assert np.all(sum(m.astype(int) for m in groups.values())==1)
    assert [m.sum() for m in groups.values()]==[529,357,314,1200]
    pred={}; out=[]; per=[]
    for model,m in metrics.groupby('name'):
        assert sorted(m.seed)==list(SEEDS)
        m=m.set_index('seed').loc[list(SEEDS)]
        decisions=[]
        for seed,rec in m.iterrows():
            s=data[f'{model}_{seed}'].to_numpy()
            if model in scores.index:assert rec.threshold==lock['thresholds'][f'{model}_{seed}']
            for k,val in measure(y,s,rec.threshold).items():assert np.isclose(rec[k],val)
            decision=s>=rec.threshold
            decisions.append(decision)
            per.append(dict(name=model,seed=seed,correct=int((decision==y).sum()),
                            **{k:rec[k] for k in ['accuracy','auc','far','frr','threshold']},
                            **{k:(decision[mask]==y[mask]).mean() for k,mask in groups.items()}))
        pred[model]=p=np.stack(decisions)
        out.append(dict(name=model,validation=scores.loc[model,'accuracy'] if model in scores.index else None,
                        **{k:m[k].mean() for k in ['accuracy','auc','far','frr','f1','eer']},
                        **{k:(p[:,mask]==y[mask]).mean() for k,mask in groups.items()}))
    tab=pd.DataFrame(out).set_index('name')
    tab.to_csv(REPORT/'summary.csv')
    pd.DataFrame(per).to_csv(REPORT/'by_seed.csv',index=False)
    pairs=[(primary,'old'),(peer,'old'),(primary,peer),(primary,'mix_0_fusion_efe16_lr'),
           (primary,'mix_25_head_posterior'),(primary,'mix_25_head_efe16_lr'),
           ('mix_25_head_posterior','mix_0_head_posterior'),
           ('mix_25_head_cosine','mix_0_head_cosine'),
           ('mix_25_fusion_efe16_svm','old'),('mix_0_fusion_efe16_lr','old')]
    for k in ('flat','paper','binary'):
        pairs.append((k+'_25_head_efe16_lr','gray_25_head_efe16_lr'))
    for k in ('smooth','median','flat'):
        pairs.extend([(m+'_'+k,m) for m in [primary,'old']])
    deltas=pd.DataFrame([compare(w,pred,y,cross,m,r) for m,r in pairs])
    deltas.to_csv(REPORT/'paired.csv',index=False)
    names=['old',peer,'mix_0_fusion_efe16_lr','mix_25_head_cosine','mix_25_head_posterior',
           'mix_25_head_efe16_lr','mix_25_fusion_efe16_svm',primary,
           *[x+'_25_head_efe16_lr' for x in ['gray','flat','binary','paper']],
           *[primary+'_'+k for k in ('smooth','median','flat')]]
    decisions=data.iloc[:,:4].copy()
    for name in names:
        for i,seed in enumerate(SEEDS):decisions[f'{name}_{seed}']=pred[name][i].astype(int)
    decisions.to_csv(REPORT/'decisions.csv',index=False)
    rows=[]
    for writer in sorted(df.scribe_id.unique()):
        for subgroup,take in [('positive',y==1),('cross',cross)]:
            mask=(df.scribe_id.values[a]==writer)&take
            if not mask.any():continue
            rows.append(dict(writer=writer,subset=subgroup,pairs=int(mask.sum()),
                             **{k:pred[k][:,mask].mean() for k in names}))
    pd.DataFrame(rows).to_csv(REPORT/'by_writer.csv',index=False)
    print(tab.loc[names].round(5).to_string())
    print(deltas.round(5).to_string(index=False))

if __name__=='__main__':summarize()
