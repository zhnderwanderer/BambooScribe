"""Check saved ridge fits and replay the logistic model without using the stored new test features."""
from worker import D,ROOT,table,load,pairs,MODES,SEEDS,np,pd,json,time,threadpool_limits,normalize,response_bank,anchors,compare
from bambooscribe.efe15k_search import design
from bambooscribe.model import validation_threshold
import joblib
def test(f,s,check_oof):
    d=D/f
    src,df,fold,views,raw=load(f)
    cols=json.loads((src/'locked.json').read_text())['recipe']['selected']
    tr=pairs(src,df,'train_'+str(s))
    val,te=[pairs(src,df,p) for p in ['val','test']]
    ta,tb,_=tr
    old=pd.read_parquet(d/f'{s}_train.parquet') if check_oof else None
    if check_oof:
        ix=np.flatnonzero((np.minimum(fold[ta],fold[tb])==0)&(np.maximum(fold[ta],fold[tb])==1))
        trial=compare(raw,(fold>=0)&(fold!=0)&(fold!=1),tr,ta[ix],tb[ix],views,'baseline','cpu')
        err=np.max(np.abs(old.loc[ix,trial.columns].values-trial.values))
        print('original cross-fit vs replay',f,s,err,flush=True)
        assert err<1.e-7
    a,b=[np.r_[val[k],te[k]] for k in [0,1]]
    ids,rev=np.unique(np.r_[a,b],return_inverse=True)
    anc,y=anchors(fold>=0,tr)
    assert np.all(fold[ids]<0) and np.all(fold[anc]>=0)
    ri,rj=rev.reshape(2,-1)
    prev=pd.concat([pd.read_parquet(d/f'{s}_{tag}.parquet') for tag in ['val','test']],ignore_index=True)
    va=table(d/f'val_{s}.csv')
    ts=table(d/f'test_{s}.csv')
    cut=table(d/f'audit_{s}.csv').set_index('method')
    result=[]
    for arm in ['no_center','no_l2','neither']:
        meta=json.loads((d/f'{s}_{arm}.json').read_text())
        assert meta['views']==views
        bank=prev.copy()
        maxres=0.
        with np.load(d/f'{s}_{arm}_weights.npz',allow_pickle=False) as saved:
            inputs={}
            for key,x in raw.items():
                sel=x[np.r_[anc,ids]]
                if arm=='no_l2':
                    mu=x[fold>=0].mean(axis=0)
                    assert np.array_equal(mu,saved['mu_'+key])
                    sel=sel-mu
                else:
                    assert 'mu_'+key not in saved.files
                inputs[key]=normalize(sel) if arm=='no_center' else sel
            for view,names in views.items():
                design_x=np.concatenate([inputs[n] for n in names],axis=1).astype(np.float64)/np.sqrt(len(names))
                X=design_x[:len(anc)]
                W=saved['weights_'+view]
                # Verify the normal equations independently for a sample of response columns.
                jj=np.linspace(0,W.shape[1]-1,9,dtype=int)
                res=X.T@(X@W[:,jj]-y[:,jj])+2*W[:,jj]
                maxres=max(maxres,float(np.abs(res).max()))
                z=normalize(np.maximum(design_x[len(anc):]@W,0.))
                for k,v in response_bank(z,ri,rj).items():
                    bank['old_'+view+'_'+k]=v.clip(0,1)
        model=joblib.load(d/f'{s}_{arm}.joblib')
        st=model.decision_function(design(bank,cols))
        diff=np.max(np.abs(st-np.r_[va[arm].values,ts[arm].values]))
        th=cut.at[arm,'threshold']
        flips=int(((st[len(va):]>=th)!=ts[arm+'_pred'].values).sum())
        assert maxres<1.e-5 and diff<1.e-6 and flips==0,(maxres,diff,flips)
        result.append(dict(fold=f,seed=s,method=arm,device=meta['device'],seconds=meta['seconds'],
                           max_residual=maxres,max_score_error=diff,flips=flips))
    print('verified',f,s,flush=True)
    return result
if __name__=='__main__':
    out=[]
    limit=time.monotonic()+600
    with threadpool_limits(limits=2):
        for s in SEEDS:
            for f in 'ABC':
                while not (D/f/f'test_{s}.csv').exists():
                    if time.monotonic()>limit:raise RuntimeError('Not ready')
                    time.sleep(3)
                out+=test(f,s,s==SEEDS[0])
                pd.DataFrame(out).to_csv(D/'replay.csv',index=False)
    print('verified all',len(out))

