"""Run matched normalization controls on the three existing 15k leave-group-out splits."""
import os,sys,json,time,gc
from pathlib import Path
DIR=Path(__file__).resolve().parent
ROOT=DIR.parent
os.chdir(ROOT)
os.environ['CUDA_VISIBLE_DEVICES']='-1'
sys.path.insert(0,str(ROOT))
from train_arc import SEEDS,KEYS,np,pd,torch,pairs,merge,assignments,validation_threshold,design,classify,joblib,dump,threadpool_limits
from bambooscribe import arc_head as head
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
base_transform=head.transform
def read(p):return pd.read_csv(p,float_precision='round_trip',keep_default_na=False)
def run(k):
    src=ROOT/'legacy_holdout'/k
    dst=DIR/k
    dst.mkdir(parents=True,exist_ok=True)
    df=read(src/'images.csv')
    trids=np.where(df.split.eq('train'))[0]
    held=set(json.loads((src/'config.json').read_text())['heldout'])
    assert not set(df.loc[~df.split.eq('test'),'scribe_id']) & held
    with np.load(ROOT/'assets/bundle/features.npz',allow_pickle=False) as npz:
        idx=pd.Index(npz['image_id']).get_indexer(df.image_id)
        assert idx.min()>=0
        names=['o_'+n for n in KEYS]+['b_avg6','b_avg9']
        x=torch.from_numpy(np.stack([npz[n][idx] for n in names],axis=1))
    folds=assignments(df,trids)
    locked=json.loads((src/'locked.json').read_text())
    cols=locked['recipe']['selected']
    val,va=pairs(src,df,'val');test,te=pairs(src,df,'test')
    checks=[]
    def match(tab,flt,s,kind,sv,st,thr,anchor=None):
        assert np.isfinite(st).all() and np.isfinite(sv).all()
        assert thr==validation_threshold(val[2],sv)
        assert len(st)==2400
        pred=st>=thr
        tab[kind]=st;tab[kind+'_pred']=pred.astype(int)
        flt[kind]=sv
        maxerr=flips=None
        if anchor is not None:
            assert tab.pair_id.equals(anchor.pair_id)
            maxerr=float(np.max(np.abs(st-anchor.score)))
            flips=int((pred!=anchor.prediction.values).sum())
            assert maxerr<1e-6 and flips==0,(maxerr,flips)
        checks.append(dict(fold=k,seed=s,arm=kind,threshold=thr,val_auc=roc_auc_score(val[2],sv),replay_error=maxerr,flips=flips))
    for s in SEEDS:
        t0=time.monotonic()
        tr,t=pairs(src,df,f'train_{s}')
        banks={n:pd.read_parquet(src/f'{s}_{n}.parquet') for n in ['train','val','test']}
        tab=te.copy();flt=va.copy()
        def classify_bank(data,kind,center=True):
            clf=classify('lr') if center else LogisticRegression(C=.1,max_iter=500)
            clf.fit(design(data['train'],cols),tr[-1])
            joblib.dump(clf,dst/f'{s}_{kind}.joblib')
            sv=clf.decision_function(design(data['val'],cols))
            th=validation_threshold(val[2],sv)
            st=clf.decision_function(design(data['test'],cols))
            match(tab,flt,s,kind,sv,st,th,read(src/f'{s}.csv') if kind=='original' else None)
        classify_bank(banks,'original')
        classify_bank(banks,'unscaled_lr',False)
        def fit(z,ids,seed):
            labels=pd.factorize(df.scribe_id.iloc[ids],sort=True)[0].astype('int64')
            return head.train_head(z,ids,labels,seed,head.MARGIN)
        for arm in ('gray_2','binary_2'):
            z=x[:,[1,2] if arm=='gray_2' else [7,8],:].contiguous()
            assert names[1:3]==['o_avg6','o_avg9'] and names[7:]==['b_avg6','b_avg9']
            state=fit(z,trids,s+777)
            torch.save(state,dst/f'{s}_{arm}.pt')
            sv=head.pair_features(state,z,*val[:2])['cos'].values
            th=validation_threshold(val[2],sv)
            st=head.pair_features(state,z,*test[:2])['cos'].values
            match(tab,flt,s,arm,sv,st,th)
        print(k,s,'baseline checks and image controls',round(time.monotonic()-t0,1),flush=True)
        for arm in ('uncentered_l2','zscore_l2'):
            def project(ids,seed):
                scale=x[ids].std(dim=0,unbiased=False).clamp_min(1.e-6) if arm=='zscore_l2' else None
                def changed(v,m):
                    return F.normalize(v if scale is None else (v-m)/scale,dim=2).flatten(1)
                head.transform=changed
                state=fit(x,ids,seed)
                if scale is not None:state['scale']=scale
                return state
            def combine(m,h):
                new=merge(h)
                assert new.index.equals(m.index) and list(m.columns[:17])==list(new.columns)
                return pd.concat([new,m.iloc[:,17:]],axis=1)
            try:
                oo=[]
                for fi,fj,loc,ids in head.tasks(folds,*tr[:2]):
                    state=project(ids,s+100*fi+fj)
                    rows=head.pair_features(state,x,tr[0][loc],tr[1][loc])
                    rows.index=loc
                    oo.append(rows)
                state=project(trids,s+777)
                torch.save(state,dst/f'{s}_{arm}.pt')
                data={'train':combine(banks['train'],pd.concat(oo).sort_index()),
                      'val':combine(banks['val'],head.pair_features(state,x,*val[:2])),
                      'test':combine(banks['test'],head.pair_features(state,x,*test[:2]))}
                classify_bank(data,arm)
            finally:head.transform=base_transform
            print(k,s,arm,round(time.monotonic()-t0,1),flush=True)
        tab.to_csv(dst/f'test_{s}.csv',index=False)
        flt.to_csv(dst/f'val_{s}.csv',index=False)
        pd.DataFrame(checks).to_csv(dst/'audit.csv',index=False)
        gc.collect()
    print('DONE',k,flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=3):run(sys.argv[1])
