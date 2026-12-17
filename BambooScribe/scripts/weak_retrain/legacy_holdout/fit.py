"""Re-fit the legacy 15k ArcFace fusion with complete candidate groups held out."""
from pathlib import Path
import sys,os,gc,json,time,shutil
DIR=Path(__file__).resolve().parent
ROOT=DIR.parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from train_arc import (pairs, compute, BUNDLE, digest, dump, SEEDS, KEYS, torch, np, pd, joblib,
                       design, search, classify, validation_threshold, threadpool_limits)
from bambooscribe.split import controlled_pairs
# Groups chosen before any refits, to balance training-image counts while rotating all 11 candidates.
FOLDS={'A':['Huang Men','Bie Gua','Bao Xun'],
       'B':['Yin Zhi','Ming Xun','Liang Chen','Feng Xu Zhi Ming'],
       'C':['Guan Zhong','Shi Fa','Chu Ju','Cheng Wu']}
def load(df):
    raw={}
    for p in (BUNDLE/'features.npz',DIR/'classic.npz'):
        with np.load(p,allow_pickle=False) as z:
            idx=pd.Index(z['image_id']); loc=idx.get_indexer(df.image_id)
            assert idx.is_unique and loc.min()>=0
            for k in z.files:
                if k!='image_id':
                    raw[k]=np.ascontiguousarray(z[k][loc])
                    assert np.isfinite(raw[k]).all()
    names=['o_'+k for k in KEYS]+['b_avg6','b_avg9']
    return raw,torch.from_numpy(np.stack([raw[k] for k in names],axis=1))
def run(fold):
    folder=DIR/fold
    folder.mkdir(exist_ok=True)
    source=pd.read_csv(BUNDLE/'images.csv')
    expected=json.loads((ROOT/'gpu4060/checksums.json').read_text())
    for n in ['images.csv','features.npz','test.csv']:assert digest(BUNDLE/n)==expected[n]
    assert sorted(sum(FOLDS.values(),[]))==sorted(source.scribe_id.unique())
    ex=set(FOLDS[fold])
    df=source[(source.split=='test')|~source.scribe_id.isin(ex)].reset_index(drop=True)
    assert df.groupby('slip_id').split.nunique().max()==1
    tr=df[df.split=='train']; vv=df[df.split=='val']
    assert set(tr.scribe_id)==set(vv.scribe_id) and not (set(tr.scribe_id)|set(vv.scribe_id))&ex
    assert not set(df[df.scribe_id.isin(ex)].article)&set(tr.article)
    assert not set(tr.sha256)&set(df[df.split!='train'].sha256)
    df.to_csv(folder/'images.csv',index=False)
    for s in SEEDS:
        controlled_pairs(tr,15000,s).to_csv(folder/f'train_{s}.csv',index=False)
    controlled_pairs(vv,1200,271).to_csv(folder/'val.csv',index=False)
    shutil.copyfile(BUNDLE/'test.csv',folder/'test.csv')
    print('fold',fold,sorted(ex),'kept training images',len(tr),'validation',len(vv),flush=True)
    trains={s:pairs(folder,df,f'train_{s}')[0] for s in SEEDS}
    va,val=pairs(folder,df,'val')
    te,test=pairs(folder,df,'test')
    assert len(val)==1200 and len(test)==2400 and all(len(t[2])==15000 for t in trains.values())
    while not (DIR/'classic.npz').is_file():time.sleep(2)
    raw,x=load(df)
    config={'heldout':sorted(ex),'n_train':len(tr),'n_validation':len(vv),'n_train_groups':tr.scribe_id.nunique(),
            'n_test':len(df[df.split=='test']),'sha256':{p.name:digest(p) for p in [DIR/'classic.npz',BUNDLE/'features.npz',ROOT/'train_arc.py',Path(__file__),folder/'test.csv',folder/'val.csv']}}
    if (folder/'config.json').exists():assert json.loads((folder/'config.json').read_text())==config
    dump(folder/'config.json',config)
    for s in SEEDS:
        if not (folder/f'bank_done_{s}').exists():
            compute(df,raw,x,trains[s],va,te,s,folder,folder)
            (folder/f'bank_done_{s}').write_text('ok')
            gc.collect()
    del raw,x
    banks={s:pd.read_parquet(folder/f'{s}_train.parquet') for s in SEEDS}
    y={s:trains[s][2] for s in SEEDS}
    assert all(x.shape==(15000,111) for x in banks.values())
    recipe=search(banks,y)
    cols=recipe['selected']
    assert len(cols)==16 and recipe['count']==1953
    plan={'recipe':recipe,'thresholds':{}}
    for s in SEEDS:
        clf=classify('lr').fit(design(banks[s],cols),y[s])
        joblib.dump(clf,folder/f'fusion_{s}.joblib')
        v=clf.decision_function(design(pd.read_parquet(folder/f'{s}_val.parquet'),cols))
        th=validation_threshold(va[-1],v)
        val.assign(score=v,prediction=(v>=th).astype(int)).to_csv(folder/f'val_{s}.csv',index=False)
        plan['thresholds'][str(s)]=float(th)
    dump(folder/'locked.json',plan)
    for s in SEEDS:
        clf=joblib.load(folder/f'fusion_{s}.joblib')
        score=clf.decision_function(design(pd.read_parquet(folder/f'{s}_test.parquet'),cols))
        test.assign(score=score,prediction=(score>=plan['thresholds'][str(s)]).astype(int)).to_csv(folder/f'{s}.csv',index=False)
    print('DONE',fold,flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=3):run(sys.argv[1])
