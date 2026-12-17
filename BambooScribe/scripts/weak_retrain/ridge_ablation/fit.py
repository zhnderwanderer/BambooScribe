"""Fit each LR from scratch on the same locked expressions. Never select a threshold from test labels."""
from worker import D,ROOT,table,pairs,MODES,SEEDS,load,log,np,pd,json,time,gc,threadpool_limits
import argparse, joblib
from bambooscribe.arc_search import classify
from bambooscribe.efe15k_search import design
from bambooscribe.model import validation_threshold
from sklearn.metrics import roc_auc_score

def finalize(f,seed):
    src=ROOT/'legacy_holdout'/f
    ref=ROOT/'l2_ablation'/f
    dst=D/f
    df=table(src/'images.csv')
    defs=json.loads((src/'locked.json').read_text())['recipe']['selected']
    assert len(defs)==16 and defs==json.loads((ref/f'config_{seed}.json').read_text())['formulas']
    a,b,y=pairs(src,df,f'train_{seed}')
    val=table(src/'val.csv')
    test=table(src/'test.csv')
    old_val,old_test=[table(ref/f'{n}_{seed}.csv') for n in ('val','test')]
    assert old_val[val.columns].equals(val) and old_test[test.columns].equals(test)
    orig=pd.concat([pd.read_parquet(dst/f'{seed}_{part}.parquet') for part in ('train','val','test')],ignore_index=True)
    assert orig.shape==(18600,111)
    ridge_cols=list(orig.columns[17:67])
    assert len(ridge_cols)==50 and all(x.startswith('old_') for x in ridge_cols)
    need=[c for c in ridge_cols if any(c in expr for expr in defs)]
    assert need and len(need)<=16*2
    audit=[]
    for mode,(center,l2) in MODES.items():
        bank=orig.copy()
        if mode!='baseline':
            specs=json.loads((dst/f'{seed}_{mode}.json').read_text())
            assert specs['center']==center and specs['block_l2']==l2 and specs['seed']==seed and specs['fold']==f
            change=pd.read_parquet(dst/f'{seed}_{mode}.parquet')
            assert len(change)==len(orig) and set(need)<=set(change.columns)<=set(ridge_cols)
            # Leave ONLY the response columns required by the locked features available.
            bank.loc[:,ridge_cols]=np.nan
            bank[change.columns]=change
            assert orig.iloc[:,:17].equals(bank.iloc[:,:17]) and orig.iloc[:,67:].equals(bank.iloc[:,67:])
        mat=design(bank,defs)
        assert np.isfinite(mat).all()
        model=classify('lr').fit(mat[:len(y)],y)
        joblib.dump(model,dst/f'{seed}_{mode}.joblib')
        sv=model.decision_function(mat[len(y):len(y)+len(val)])
        st=model.decision_function(mat[-len(test):])
        cut=validation_threshold(val.label.values,sv)
        pred=(st>=cut).astype(int)
        maxdiff=flips=None
        if mode=='baseline':
            maxdiff=max(np.max(abs(st-old_test.raw.values)),np.max(abs(sv-old_val.raw.values)))
            flips=int((pred!=old_test.raw_pred.values).sum())
            assert maxdiff<1.e-6 and flips==0,(maxdiff,flips)
        val[mode]=sv
        test[mode]=st
        test[mode+'_pred']=pred
        audit.append(dict(fold=f,seed=seed,method=mode,center=center,block_l2=l2,threshold=cut,validation_auc=roc_auc_score(val.label,sv),
                          baseline_score_error=maxdiff,baseline_flips=flips))
    for tag,tab in [('audit',pd.DataFrame(audit)),('val',val),('test',test)]:
        path=dst/f'{tag}_{seed}.csv'
        tmp=path.with_suffix('.tmp')
        tab.to_csv(tmp,index=False)
        tmp.replace(path)
    log('fitted',f,seed)
    gc.collect()
def main(wait):
    missing=[(f,s) for s in SEEDS for f in 'ABC']
    end=time.monotonic()+wait
    with threadpool_limits(limits=3):
        while missing:
            for f,s in list(missing):
                if all((D/f/f'{s}_{mode}.parquet').exists() for mode in MODES if mode!='baseline'):
                    finalize(f,s)
                    missing.remove((f,s))
            if not missing:break
            if time.monotonic()>end:
                log('not yet available',missing)
                if wait:raise RuntimeError('Incomplete features')
                break
            time.sleep(3)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',type=int,default=0)
    main(parser.parse_args().wait)

