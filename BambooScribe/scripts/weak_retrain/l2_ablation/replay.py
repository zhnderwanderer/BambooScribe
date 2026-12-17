"""Replay the saved projections, pair features and LR thresholds on the frozen test pairs."""
from train import (ROOT,DIR,SEEDS,KEYS,head,np,pd,torch,joblib,csv,threadpool_limits,design,merge,json,F)

def replay(seed_list):
    names=['o_'+k for k in KEYS]+['b_avg6','b_avg9']
    with np.load(ROOT/'assets/bundle/features.npz',allow_pickle=False) as src:
        keys=pd.Index(src['image_id'])
        vectors=torch.from_numpy(np.stack([src[n] for n in names],axis=1))
    results=[]
    magnitudes=[]
    for fold in 'ABC':
        folder=ROOT/'legacy_holdout'/fold
        df=csv(folder/'images.csv')
        ix=keys.get_indexer(df.image_id)
        assert min(ix)>=0
        x=vectors[ix]
        norms=x[df.split.eq('train').to_numpy()].norm(dim=2).double()
        square=norms.square().sum(dim=0)
        for key,a,b in zip(names,norms.mean(dim=0),square/square.sum()):
            magnitudes.append(dict(fold=fold,block=key,mean_norm=a.item(),energy_fraction=b.item()))
        for seed in seed_list:
            cfg=json.loads((DIR/fold/f'config_{seed}.json').read_text())
            assert cfg['feature_blocks']==names
            test=csv(DIR/fold/f'test_{seed}.csv')
            audit=csv(DIR/fold/f'audit_{seed}.csv').set_index('method')
            ids=pd.Index(df.image_id)
            a,b=(ids.get_indexer(test[col]) for col in ('image_a','image_b'))
            assert min(a)>=0 and min(b)>=0
            orig=pd.read_parquet(folder/f'{seed}_test.parquet')
            for name in ('raw','a0','center_only'):
                state=torch.load(DIR/fold/f'{seed}_{name}.pt',map_location='cpu',weights_only=True)
                assert state['block_l2']==(name=='a0')
                assert bool(state['input_mean'].abs().max()>0)==(name=='center_only')
                pre=x-state['input_mean']
                if state['block_l2']:
                    pre=F.normalize(pre,dim=2)
                # Inputs already preprocessed, so bypass the default centered normalizer.
                old=head.transform
                try:
                    head.transform=lambda z,unused:z.flatten(1)
                    piece=merge(head.pair_features({**state,'mean':None},pre,a,b))
                finally:
                    head.transform=old
                assert list(piece.columns)==list(orig.columns[:17])
                full=pd.concat([piece,orig.iloc[:,17:]],axis=1)
                model=joblib.load(DIR/fold/f'{seed}_{name}.joblib')
                y=model.decision_function(design(full,cfg['formulas']))
                delta=np.max(np.abs(y-test[name].values))
                flips=np.count_nonzero((y>=audit.at[name,'threshold'])!=test[name+'_pred'].values)
                assert flips==0 and delta<1e-6,(fold,seed,name,flips,delta)
                results.append(dict(fold=fold,seed=seed,method=name,n=len(y),max_diff=delta,flips=flips))
    print('Verified',len(results),'projections, max error',max(r['max_diff'] for r in results))
    if tuple(seed_list)==tuple(SEEDS):
        pd.DataFrame(magnitudes).to_csv(DIR/'block_norms.csv',index=False)
        pd.DataFrame(results).to_csv(DIR/'replay.csv',index=False)

if __name__=='__main__':
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=3):
        replay(SEEDS)

