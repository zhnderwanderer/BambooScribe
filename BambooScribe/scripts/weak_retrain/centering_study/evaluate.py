"""Per-pair matched evaluation. Optionally pass --seeds 42 while workers are running."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,roc_curve

D=Path(__file__).resolve().parent
R=D.parent
METHODS=['a0','a25','a50','a75','a100','dual_lr','dual_avg']
SEEDS=[42,123,2026]
def read(path):
    return pd.read_csv(path,keep_default_na=False,float_precision='round_trip')
def cut(y,score):
    fp,tp,t=roc_curve(y,score,drop_intermediate=False)
    t[0]=np.nextafter(np.max(score),np.inf,dtype=np.float64)
    return t[np.argmax(tp-fp)]
def collect(seeds):
    ref=read(R/'legacy_holdout/pair_audit.csv')
    y=ref.label.to_numpy()
    flds='ABC'
    eligible=np.stack([(ref.held_a.eq(f).to_numpy().astype(int)+ref.held_b.eq(f).to_numpy().astype(int)) for f in flds])
    cross=ref.article_a.ne(ref.article_b).to_numpy()
    assert (cross&(y==1)).sum()==314 and (cross&(y==0)).sum()==1200
    rules={'seen':eligible==0,'unseen':eligible>0,'both_unseen':eligible==2}
    rows=[]
    foldrows=[]
    for seed in seeds:
        tables=[]
        for k,f in enumerate(flds):
            df=read(D/f/f'test_{seed}.csv')
            v=read(D/f/f'val_{seed}.csv')
            audit=read(D/f/f'audit_{seed}.csv').set_index('method')
            assert df[ref.columns[:4]].equals(ref.iloc[:,:4])
            assert v.iloc[:,:4].equals(read(R/'legacy_holdout'/f/'val.csv'))
            assert set(audit.index)==set(METHODS)
            for method in METHODS:
                th=cut(v.label,v[method].values)
                assert abs(float(audit.at[method,'threshold'])-th)<1e-12
                assert np.all((df[method]>=th)==df[method+'_pred'])
            tables.append(df)
        for m in METHODS:
            scores=np.stack([df[m].values for df in tables])
            pred=np.stack([df[m+'_pred'].values for df in tables])
            for name,el in rules.items():
                for is_cross in [False,True]:
                    panel=('cross_' if is_cross else '')+name
                    keep=cross if is_cross else np.ones_like(cross)
                    use=keep&el.any(axis=0)
                    pos=use&(y==1)
                    neg=use&(y==0)
                    # Per-pair mean over eligible folds, not pooled fold appearances.
                    ok=((pred==y)*el).sum(axis=0)/np.maximum(1,el.sum(axis=0))
                    recall=ok[pos].mean()
                    tnr=ok[neg].mean()
                    aucs=[]
                    for i,f in enumerate(flds):
                        z=keep&el[i]
                        a=roc_auc_score(y[z],scores[i,z])
                        aucs.append(a)
                        foldrows.append(dict(method=m,seed=seed,panel=panel,fold=f,n=int(z.sum()),
                            positives=int((z&pos).sum()),negatives=int((z&neg).sum()),auc=a,
                            acc=(pred[i,z]==y[z]).mean(),recall=pred[i,z&pos].mean(),
                            tnr=1-pred[i,z&neg].mean()))
                    rows.append(dict(method=m,seed=seed,panel=panel,n=use.sum(),positives=pos.sum(),
                                     negatives=neg.sum(),acc=ok[use].mean(),ba=(recall+tnr)/2,
                                     recall=recall,tnr=tnr,auc=np.mean(aucs)))
    return pd.DataFrame(rows),pd.DataFrame(foldrows)
def main(seeds):
    s,perfold=collect(seeds)
    avg=s.groupby(['method','panel'],sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    compact=avg.set_index(['method','panel']).unstack('panel')
    def copycols(t):
        parts={'unseen_acc':('acc','unseen'),'cross_unseen_acc':('acc','cross_unseen'),
               'cross_unseen_ba':('ba','cross_unseen'),'cross_unseen_recall':('recall','cross_unseen'),
               'unseen_tnr':('tnr','unseen'),'cross_seen_recall':('recall','cross_seen'),
               'cross_seen_ba':('ba','cross_seen'),'seen_acc':('acc','seen'),
               'both_unseen_ba':('ba','both_unseen'),'cross_both_unseen_ba':('ba','cross_both_unseen'),
               'unseen_auc':('auc','unseen'),'cross_unseen_auc':('auc','cross_unseen')}
        return pd.DataFrame({k:t[v] for k,v in parts.items()})
    summary=copycols(compact).loc[METHODS]
    print((100*summary).round(3).to_string())
    if seeds!=SEEDS:
        return
    byseed=copycols(s.set_index(['method','seed','panel']).unstack('panel'))
    checks=read(D/'verify.csv')
    for m in METHODS:
        for z in [*SEEDS,'mean']:
            baseline=checks.loc[(checks.method==m)&(checks.seed==str(z))].iloc[0]
            got=summary.loc[m] if z=='mean' else byseed.loc[(m,z)]
            for field in ['unseen_acc','cross_unseen_acc','cross_unseen_ba','cross_unseen_recall','seen_acc','both_unseen_ba']:
                assert abs(got[field]-float(baseline[field]))<1e-12,(m,z,field)
    for path,table in [('summary',summary.reset_index()),('by_seed',byseed.reset_index()),('panels',avg),
                       ('by_seed_panel',s),('by_fold',perfold)]:
        table.to_csv(D/(path+'.csv'),encoding='utf-8-sig',index=False)
    print('Independent checks passed.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    main(p.parse_args().seeds)

