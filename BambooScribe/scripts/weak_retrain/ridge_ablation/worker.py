"""Ablate ridge INPUT centering and per-block L2 while keeping lambda, response normalization and block count scaling fixed."""
from pathlib import Path
from functools import lru_cache
import sys,os,json,time,gc,argparse
D=Path(__file__).resolve().parent
ROOT=D.parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.linalg import solve
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from bambooscribe.efe15k_bank import assignments,response_bank,VIEWS
MODES={'baseline':(True,True),'no_center':(False,True),'no_l2':(True,False),'neither':(False,False)}
SEEDS=(42,123,2026)
def log(*a):
    line=' '.join(map(str,[time.strftime('%H:%M:%S'),*a]))
    print(line,flush=True)
    with (D/f'worker_{os.getpid()}.log').open('a',encoding='utf8') as out:print(line,file=out)
def table(file):
    return pd.read_csv(file,keep_default_na=False,float_precision='round_trip')
def pairs(src,df,name):
    t=table(src/(name+'.csv'))
    a,b=(pd.Index(df.image_id).get_indexer(t[c]) for c in ('image_a','image_b'))
    y=t.label.to_numpy('int64')
    assert a.min()>=0 and b.min()>=0 and t.pair_id.is_unique
    assert np.all(df.split.values[np.r_[a,b]]==name.split('_')[0])
    assert np.array_equal(df.scribe_id.values[a]==df.scribe_id.values[b],y)
    return a,b,y
@lru_cache(maxsize=1)
def vectors():
    full={}
    names=set(sum(VIEWS.values(),[]))
    for path in (ROOT/'assets/bundle/features.npz',ROOT/'legacy_holdout/classic.npz'):
        with np.load(path,allow_pickle=False) as f:
            ix=pd.Index(f['image_id'])
            for k in f.files:
                if k in names:full[k]=(ix,f[k])
    assert set(full)==names
    return full
@lru_cache(maxsize=1)
def load(fold):
    src=ROOT/'legacy_holdout'/fold
    df=table(src/'images.csv')
    tr=np.flatnonzero(df.split.eq('train'))
    assert df.groupby('slip_id').split.nunique().max()==1
    assert not set(json.loads((src/'config.json').read_text())['heldout'])&set(df.loc[df.split!='test','scribe_id'])
    cols=json.loads((src/'locked.json').read_text())['recipe']['selected']
    # Only compute the ridge views that actually feed any of this fold's locked expressions.
    needed={k:v for k,v in VIEWS.items() if any('old_'+k+'_' in c for c in cols)}
    assert 'mix' in needed and len(cols)==16
    raw={}
    for k in set(sum(needed.values(),[])):
        ix,arr=vectors()[k]
        ids=ix.get_indexer(df.image_id)
        assert ids.min()>=0
        raw[k]=np.ascontiguousarray(arr[ids])
    return src,df,assignments(df,tr),needed,raw
def anchors(keep,tr):
    a,b,y=tr
    ok=keep[a]&keep[b]
    take=ok&(y==1)
    edges=coo_matrix((y[take],(a[take],b[take])),shape=(len(keep),)*2)
    _,g=connected_components(edges,directed=False)
    assert np.array_equal(g[a[ok]]==g[b[ok]],y[ok])
    selected=np.flatnonzero(np.bincount(g)[g]>=2)
    assert keep[selected].all()
    _,ix=np.unique(g[selected],return_inverse=True)
    return selected,np.eye(ix.max()+1)[ix]
def fit_matrix(x,y,device):
    # Same primal/dual formulation as gpu4060.profile.profiles. Always solve in float64.
    dual=len(x)<=x.shape[1]
    if device=='cuda':
        import torch
        z=torch.from_numpy(x).to('cuda')
        t=torch.from_numpy(y).to('cuda')
        g=z@z.T if dual else z.T@z
        g.diagonal().add_(2.)
        w=torch.cholesky_solve(t if dual else z.T@t,torch.linalg.cholesky(g))
        w=z.T@w if dual else w
        return w.cpu().numpy()
    g=x@x.T if dual else x.T@x
    g.flat[::len(g)+1]+=2.
    w=solve(g,y if dual else x.T@y,assume_a='pos',overwrite_a=True,check_finite=False)
    return x.T@w if dual else w
def compare(raw,keep,tr,a,b,views,mode,device,save=None,validate=False):
    center,unit=MODES[mode]
    ids,ab=np.unique(np.r_[a,b],return_inverse=True)
    assert not keep[ids].any()
    anc,y=anchors(keep,tr)
    idx=np.r_[anc,ids]
    arrays={}
    weights={}
    for key,arr in raw.items():
        z=arr[idx]
        if center:
            mu=arr[keep].mean(axis=0)
            weights['mu_'+key]=mu
            z=z-mu
        arrays[key]=normalize(z) if unit else z
    out={}
    for view,names in views.items():
        # The 1/sqrt(number of blocks) factor is an unchanged global constant per view.
        x=np.column_stack([arrays[k] for k in names])/np.sqrt(len(names))
        assert x.dtype==np.float64 and np.isfinite(x).all()
        train=x[:len(anc)]
        proj=fit_matrix(train,y,device)
        if save is not None: weights['weights_'+view]=proj
        target=x[len(anc):]
        if device=='cuda':
            import torch
            score=(torch.from_numpy(target).to('cuda')@torch.from_numpy(proj).to('cuda')).cpu().numpy()
        else:
            score=target@proj
        r=normalize(np.maximum(score,0))
        if validate:
            from gpu4060.profile import profiles
            orig=profiles([raw[k] for k in names],keep,tr,ids)
            assert mode=='baseline' and np.max(np.abs(r-orig))<1e-8
        for key,v in response_bank(r,*ab.reshape(2,-1)).items():
            out['old_'+view+'_'+key]=v
        del proj,train,target,x
    if save is not None:np.savez(save,**weights)
    tab=pd.DataFrame(out).clip(0,1)
    assert np.isfinite(tab.values).all()
    return tab
def run(fold,seed,mode,device):
    start=time.monotonic()
    src,df,folds,views,raw=load(fold)
    tr=pairs(src,df,'train_'+str(seed))
    val,test=[pairs(src,df,n) for n in ('val','test')]
    a,b,_=tr
    base=D/fold/f'{seed}_{mode}'
    rows=[]
    log('START',fold,seed,mode,list(views))
    fa,fb=np.minimum(folds[a],folds[b]),np.maximum(folds[a],folds[b])
    for i in range(5):
        for j in range(i,5):
            loc=np.flatnonzero((fa==i)&(fb==j))
            if not len(loc):continue
            keep=(folds>=0)&(folds!=i)&(folds!=j)
            z=compare(raw,keep,tr,a[loc],b[loc],views,mode,device)
            z.index=loc
            rows.append(z)
        if i in (1,4):log(fold,seed,mode,'inner',len(rows),round(time.monotonic()-start,1))
    train=pd.concat(rows).sort_index()
    assert np.array_equal(train.index,np.arange(len(a)))
    # Score both disjoint splits with a single fit. No held-out vector enters the fit or mean.
    both=compare(raw,folds>=0,tr,np.r_[val[0],test[0]],np.r_[val[1],test[1]],views,mode,device,save=str(base)+'_weights.npz')
    count=len(val[0])
    assert (len(train),count,len(both))==(15000,1200,3600)
    ridge=pd.concat([train,both],ignore_index=True)
    tmp=base.with_suffix('.tmp')
    ridge.to_parquet(tmp,index=False)
    base.with_suffix('.json').write_text(json.dumps(dict(fold=fold,seed=seed,arm=mode,
       center=MODES[mode][0],block_l2=MODES[mode][1],views=views,lambda_ridge=2,
       output_normalize=True,device=device,seconds=time.monotonic()-start),indent=2),encoding='utf8')
    tmp.replace(base.with_suffix('.parquet'))
    log('DONE',fold,seed,mode,round(time.monotonic()-start,1))
def worker(device,folds,seeds,modes):
    for seed in seeds:
        for mode in modes:
            for f in folds:
                path=D/f/f'{seed}_{mode}.parquet'
                if path.exists():continue
                lock=path.with_suffix('.lock')
                try:handle=lock.open('x')
                except FileExistsError:continue
                try:
                    handle.write(str(os.getpid()));handle.close()
                    if not path.exists():run(f,seed,mode,device)
                finally:
                    handle.close()
                    lock.unlink(missing_ok=True)
                gc.collect()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--order',default='ABC')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--modes',nargs='+',choices=list(MODES),default=['no_center','no_l2','neither'])
    a=p.parse_args()
    if a.device=='cuda':
        import torch
        torch.set_num_threads(1)
        assert torch.cuda.is_available()
    with threadpool_limits(limits=a.threads):
        worker(a.device,a.order,a.seeds,a.modes)

