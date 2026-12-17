"""Equal-pair conditional rates, and fold-level rank metrics. No tuning."""
from pathlib import Path
import json,sys,os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R))
from bambooscribe.model import validation_threshold
def read(p):return pd.read_csv(p,keep_default_na=False,float_precision='round_trip')
F=list("ABC")
seeds=[42,123,2026]
old=R/'legacy_holdout'
ref=read(old/'pair_audit.csv')
levels=np.stack([(ref.held_a==g).to_numpy().astype(int)+(ref.held_b==g).to_numpy().astype(int) for g in F])
y=ref.label.to_numpy()
same=ref.article_a.eq(ref.article_b).to_numpy();pos=y==1;neg=~pos
strict=(ref.held_a==ref.held_b).to_numpy()
cross=pos&~same
assert cross.sum()==314
strategies=['original','uncentered_l2','zscore_l2','unscaled_lr','gray_2','binary_2']
log=[];fold_result=[]
for seed in seeds:
    pr={}
    for k,g in enumerate(F):
        a=read(D/g/'audit.csv')
        te=read(D/g/f'test_{seed}.csv')
        va=read(D/g/f'val_{seed}.csv')
        assert te.pair_id.equals(ref.pair_id) and (te.label==ref.label).all()
        assert va.pair_id.equals(read(old/g/'val.csv').pair_id)
        for method in strategies:
            r=a[(a.seed==seed)&(a.arm==method)].iloc[0]
            dtype=np.float32 if method in ('gray_2','binary_2') else np.float64
            th=validation_threshold(va.label.values,va[method].values.astype(dtype))
            assert abs(th-r.threshold)<1e-9
            pred=te[method].values.astype(dtype)>=th
            assert np.array_equal(pred,te[method+'_pred'].values)
            if method=='original':assert np.array_equal(pred,ref[g+'_'+str(seed)].values)
            pr[method,g]=(pred==y).astype(float)
            for name,mask in [('seen',levels[k]==0),('unseen',levels[k]>0),('both_unseen',levels[k]==2)]:
                value=pr[method,g]
                fold_result.append(dict(method=method,seed=seed,fold=g,scenario=name,balanced_accuracy=(value[pos&mask].mean()+value[neg&mask].mean())/2,auc=roc_auc_score(y[mask],te[method].values[mask])))
    for method in strategies:
        ok=np.stack([pr[method,g] for g in F])
        for name,eligible,both in [('seen',levels==0,False),('unseen',levels>0,False),('seen_strict',levels==0,True),('both_unseen',levels==2,True)]:
            use=strict if both else np.ones(len(y),dtype=bool)
            assert np.all(eligible.sum(0)[use]>0)
            score=(eligible*ok).sum(0)/np.maximum(eligible.sum(0),1)
            tpr=score[pos&use].mean()
            tnr=score[neg&use].mean()
            log.append(dict(method=method,seed=seed,scenario=name,n=int(use.sum()),accuracy=score[use].mean(),
                       balanced_accuracy=(tpr+tnr)/2,far=1-tnr,frr=1-tpr,cross_title_recall=score[cross&use].mean()))
df=pd.DataFrame(log)
folds=pd.DataFrame(fold_result)
group=df.groupby(['method','scenario'],sort=False)
agg=group[['accuracy','balanced_accuracy','far','frr','cross_title_recall']].mean()
agg['sd_ba']=group.balanced_accuracy.std()
for key,df in [('by_fold',folds),('by_seed',pd.DataFrame(log)),('summary',agg.reset_index())]:
    df.to_csv(D/(key+'.csv'),index=False,encoding='utf-8-sig')
print(agg.balanced_accuracy.unstack().round(5).to_string())
print(agg.xs('unseen',level='scenario').round(5).to_string())
print(folds[folds.scenario=='unseen'].groupby(['method','fold']).balanced_accuracy.mean().unstack().round(5).to_string())
print('mean per-fold unseen AUC',folds[folds.scenario=='unseen'].groupby('method').auc.mean().round(5).to_dict())
assert np.isclose(agg.at[('original','unseen'),'accuracy'],.7527777777777778)
assert np.isclose(agg.at[('original','seen'),'accuracy'],.9311111111111111)
