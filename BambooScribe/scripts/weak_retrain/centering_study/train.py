"""Matched leave-group-out trials with cached frozen DINOv2 blocks. Run from experiment root."""
import os,sys,time,json,gc,argparse
from pathlib import Path
DIR=Path(__file__).resolve().parent
ROOT=DIR.parent
sys.path.insert(0,str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from train_arc import (SEEDS,KEYS,np,pd,torch,pairs,merge,assignments,validation_threshold,
                       design,classify,joblib,threadpool_limits)
from bambooscribe import arc_head as head
from torch.nn import functional as F
from scipy.special import expit
from sklearn.metrics import roc_auc_score

ARMS=('a0','a25','a50','a75','a100','dual_lr','dual_avg')
def csv(path):
    return pd.read_csv(path,keep_default_na=False,float_precision='round_trip')

def build(df,x,trids,folds,tr,val,test,banks,seed,alpha,save_path):
    # Independent fit-specific means, including within each inner cross-fit.
    before=head.transform
    def transform(v,mean):
        return F.normalize(v-alpha*mean if alpha else v,dim=2).flatten(1)
    def fit(ids,init):
        labs=pd.factorize(df.scribe_id.iloc[ids],sort=True)[0].astype('int64')
        return head.train_head(x,ids,labs,init,head.MARGIN)
    def combine(part,rows):
        orig=banks[part]
        fresh=merge(rows)
        assert fresh.index.equals(orig.index) and list(fresh.columns)==list(orig.columns[:17])
        return pd.concat([fresh,orig.iloc[:,17:]],axis=1)
    try:
        head.transform=transform
        oof=[]
        for i,j,loc,ids in head.tasks(folds,*tr[:2]):
            state=fit(ids,seed+100*i+j)
            block=head.pair_features(state,x,tr[0][loc],tr[1][loc])
            block.index=loc
            oof.append(block)
        state=fit(trids,seed+777)
        data={'train':combine('train',pd.concat(oof).sort_index()),
              'val':combine('val',head.pair_features(state,x,*val[:2])),
              'test':combine('test',head.pair_features(state,x,*test[:2]))}
        # Store the effective mean so the unmodified arc_head.encode reproduces inference.
        torch.save({**state,'mean':alpha*state['mean'],'alpha':alpha},save_path)
        return data
    finally:
        head.transform=before

def run(k,seed_list):
    src=ROOT/'legacy_holdout'/k
    dest=DIR/k
    dest.mkdir(exist_ok=True,parents=True)
    df=csv(src/'images.csv')
    ids=np.flatnonzero(df.split=='train')
    held=set(json.loads((src/'config.json').read_text())['heldout'])
    assert not held & set(df.loc[df.split!='test','scribe_id'])
    assert set(df.loc[df.split=='test','slip_id']).isdisjoint(df.loc[df.split!='test','slip_id'])
    with np.load(ROOT/'assets/bundle/features.npz',allow_pickle=False) as raw:
        idx=pd.Index(raw['image_id']).get_indexer(df.image_id)
        assert idx.min()>=0
        keys=['o_'+n for n in KEYS]+['b_avg6','b_avg9']
        x=torch.from_numpy(np.stack([raw[n][idx] for n in keys],axis=1))
    folds=assignments(df,ids)
    cols=json.loads((src/'locked.json').read_text())['recipe']['selected']
    assert len(cols)==16
    val,va=pairs(src,df,'val')
    test,te=pairs(src,df,'test')
    assert len(te)==2400
    for seed in seed_list:
        t0=time.monotonic()
        print(k,seed,'start',time.ctime(),flush=True)
        tr,_=pairs(src,df,'train_'+str(seed))
        banks={part:pd.read_parquet(src/f'{seed}_{part}.parquet') for part in ('train','val','test')}
        prev=ROOT/'norm_audit'/k
        ref=csv(prev/f'test_{seed}.csv')
        refv=csv(prev/f'val_{seed}.csv')
        assert ref[te.columns].equals(te) and refv[va.columns].equals(va)
        out=te.copy()
        valid=va.copy()
        audit=[]
        def evaluate(name,sv,st,n):
            assert np.isfinite(sv).all() and np.isfinite(st).all()
            th=validation_threshold(val[2],sv)
            pred=(st>=th).astype(int)
            out[name]=st
            out[name+'_pred']=pred
            valid[name]=sv
            err=flips=None
            if name in ('a0','a100'):
                original='uncentered_l2' if name=='a0' else 'original'
                flips=int(np.sum(pred!=ref[original+'_pred'].values))
                err=max(float(np.abs(st-ref[original].values).max()),
                        float(np.abs(sv-refv[original].values).max()))
                print(k,seed,name,'replay',flips,err,flush=True)
                assert flips==0 and err<1e-6
            audit.append(dict(fold=k,seed=seed,method=name,dims=n,threshold=th,
                              val_auc=roc_auc_score(val[2],sv),replay_error=err,flips=flips))
            print(k,seed,name,'done',round(time.monotonic()-t0,1),flush=True)
        def lr(name,mat):
            clf=classify('lr')
            clf.fit(mat['train'],tr[2])
            joblib.dump(clf,dest/f'{seed}_{name}.joblib')
            evaluate(name,clf.decision_function(mat['val']),clf.decision_function(mat['test']),mat['train'].shape[1])
        def features(bank):
            return {part:design(table,cols) for part,table in bank.items()}
        center=features(banks)
        lr('a100',center)
        for percent in (0,25,50,75):
            name=f'a{percent}'
            bank=build(df,x,ids,folds,tr,val,test,banks,seed,percent/100.,dest/f'{seed}_{name}.pt')
            mat=features(bank)
            lr(name,mat)
            if percent==0:
                base=mat
            del bank,mat
        # Only append terms that are not identical for all training examples.
        extra=np.flatnonzero(np.any(center['train']!=base['train'],axis=0))
        assert 0<len(extra)<=16
        stacked={p:np.column_stack([base[p],center[p][:,extra]]) for p in banks}
        lr('dual_lr',stacked)
        evaluate('dual_avg',0.5*(expit(valid.a0.values)+expit(valid.a100.values)),
                 0.5*(expit(out.a0.values)+expit(out.a100.values)),2)
        (dest/f'config_{seed}.json').write_text(json.dumps(dict(
            seed=seed,fold=k,training_images=len(ids),heldout=sorted(held),feature_blocks=keys,
            formulas=cols,appended_a100_indices=extra.tolist(),arms=ARMS),indent=2),encoding='utf-8')
        for tag,tab in [('val',valid),('audit',pd.DataFrame(audit)),('test',out)]:
            path=dest/f'{tag}_{seed}.csv'
            temp=path.with_suffix('.tmp')
            tab.to_csv(temp,index=False)
            temp.replace(path)
        gc.collect()
    print('DONE',k,flush=True)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('fold',choices='ABC')
    arg.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=arg.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=3):
        run(args.fold,args.seeds)

