"""Train using only positive-pair components as class labels, as in the ridge baseline."""
import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
from .arc_head import ROOT,features,train_head,pair_features,tasks,MARGIN
from .efe15k_features import load_images,read_pairs,SEEDS
from .efe15k_bank import assignments

def components(n,train,allowed):
    a,b,y=train
    keep=np.zeros(n,dtype=bool)
    keep[allowed]=True
    use=keep[a]&keep[b]&(y==1)
    edges=coo_matrix((y[use],(a[use],b[use])),shape=(n,n))
    _,labs=connected_components(edges,directed=False)
    ids=np.where(np.bincount(labs)[labs]>=2)[0]
    return ids,np.unique(labs[ids],return_inverse=True)[1]

def main():
    df=load_images()
    tr=np.flatnonzero(df.split=='train')
    folds=assignments(df,tr)
    x=features(df,'mix')
    va=read_pairs(df,'val')[0]
    for seed in SEEDS:
        name=f'pairs_25_{seed}'
        train=read_pairs(df,'train_'+str(seed))[0]
        a,b,_=train
        pieces=[]
        for i,j,rows,fit in tasks(folds,a,b):
            ids,y=components(len(df),train,fit)
            state=train_head(x,ids,y,seed+100*i+j,MARGIN)
            part=pair_features(state,x,a[rows],b[rows])
            part.index=rows
            pieces.append(part)
        out=pd.concat(pieces).sort_index()
        assert np.array_equal(out.index,np.arange(len(a)))
        ids,y=components(len(df),train,tr)
        print(name,len(ids),y.max()+1,flush=True)
        state=train_head(x,ids,y,seed+777,MARGIN)
        val=pair_features(state,x,*va[:2])
        torch.save(state,ROOT/f'{name}.pt')
        out.to_parquet(ROOT/f'{name}_train.parquet',index=False)
        val.to_parquet(ROOT/f'{name}_val.parquet',index=False)
if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):main()
