"""Fit normalized projection heads and produce slip-cross-fitted pair features."""
import argparse, math, time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from .arc_views import ROOT,KEYS
from .efe15k_bank import assignments,response_bank
from .efe15k_features import SEEDS,load_images,checked,read_pairs

EPOCHS=10
SCALE=20.
DIM=64
MARGIN=.25

def features(df,kind):
    path=checked('features.npz') if kind in ('gray','mix') else ROOT/(kind+'.npz')
    names=['o_'+k for k in KEYS] if kind in ('gray','mix') else list(KEYS)
    if kind=='mix':names+=['b_avg6','b_avg9']
    with np.load(path) as f:
        assert np.array_equal(f['image_id'],df.image_id)
        x=np.stack([f[k] for k in names],axis=1)
        assert np.isfinite(x).all()
        return torch.from_numpy(x)

def arc_logits(cosine,labels,margin):
    if margin==0:return SCALE*cosine
    pos=cosine.gather(1,labels[:,None]).clamp(-1+1e-6,1-1e-6)
    phi=pos*math.cos(margin)-(1-pos.square()).sqrt()*math.sin(margin)
    phi=torch.where(pos>math.cos(math.pi-margin),phi,pos-math.sin(margin)*margin)
    return SCALE*cosine.scatter(1,labels[:,None],phi)

def transform(x,mean):
    return F.normalize(x-mean,dim=2).flatten(1)

def train_head(x,train_ids,train_labels,seed,margin):
    # Train on individual images from the fitting slips. No labels from held-out endpoints.
    torch.manual_seed(seed)
    t=x[train_ids]
    mean=t.mean(0)
    X=transform(t,mean)
    y=torch.as_tensor(train_labels,dtype=torch.long)
    count=torch.bincount(y)
    assert len(count)>1 and count.min()>0
    projection=torch.nn.Linear(X.shape[1],DIM,bias=False)
    weight=torch.nn.Parameter(F.normalize(torch.randn(len(count),DIM)))
    opt=torch.optim.AdamW([projection.weight,weight],lr=.003,weight_decay=.01)
    # Mild reweighting, no oversampling. Same order for the two margins.
    balance=count.float().rsqrt()
    for epoch in range(EPOCHS):
        opt.param_groups[0]['lr']=.003*(.1+.9*(1+math.cos(math.pi*epoch/EPOCHS))/2)
        for ids in torch.randperm(len(y)).split(512):
            q=y[ids]
            cosine=F.normalize(projection(X[ids])) @ F.normalize(weight).T
            loss=F.cross_entropy(arc_logits(cosine,q,margin),q,weight=balance)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return {'mean':mean,'proj':projection.weight.detach(),'centers':F.normalize(weight.detach())}

@torch.no_grad()
def encode(state,x,ids):
    z=F.normalize(F.linear(transform(x[ids],state['mean']),state['proj']))
    raw=z @ state['centers'].T
    return z.numpy(),raw.numpy()

def pair_features(state,x,a,b):
    ids,rev=np.unique(np.r_[a,b],return_inverse=True)
    z,raw=encode(state,x,ids)
    i,j=rev.reshape(2,-1)
    probs=torch.softmax(torch.from_numpy(raw)*SCALE,dim=1).numpy()
    base=response_bank(probs,i,j)
    base['cos']=((z[i]*z[j]).sum(1)+1)/2
    base['posterior']=(probs[i]*probs[j]).sum(1)
    # Second, softer scale retains uncertainty in pairs with a large top score.
    soft=torch.softmax(torch.from_numpy(raw)*5,dim=1).numpy()
    base['soft']=(soft[i]*soft[j]).sum(1)
    base['soft_overlap']=np.minimum(soft[i],soft[j]).sum(1)
    conf=(raw.max(1)+1)/2
    base['low_conf']=np.minimum(conf[i],conf[j])
    base['high_conf']=np.maximum(conf[i],conf[j])
    base['dist']=np.abs(raw[i]-raw[j]).mean(1)/2
    base['support']=((np.minimum(raw[i],raw[j])).max(1)+1)/2
    res=pd.DataFrame(base).clip(0,1)
    assert np.isfinite(res.values).all()
    return res

def tasks(fold,a,b):
    for i in range(5):
        for j in range(i,5):
            rows=np.flatnonzero((np.minimum(fold[a],fold[b])==i)&(np.maximum(fold[a],fold[b])==j))
            fit=np.flatnonzero((fold>=0)&(fold!=i)&(fold!=j))
            assert not np.isin(np.r_[a[rows],b[rows]],fit).any()
            if len(rows):yield i,j,rows,fit

def run(kind,margin,seeds):
    df=load_images()
    x=features(df,kind)
    tr=np.flatnonzero(df.split=='train')
    fold=assignments(df,tr)
    labels=np.full(len(df),-1)
    labels[tr]=pd.factorize(df.scribe_id.iloc[tr],sort=True)[0]
    va=read_pairs(df,'val')[0]
    start=time.monotonic()
    for seed in seeds:
        name=f'{kind}_{int(margin*100)}_{seed}'
        a,b,_=read_pairs(df,f'train_{seed}')[0]
        pieces=[]
        for i,j,rows,fit in tasks(fold,a,b):
            state=train_head(x,fit,labels[fit],seed+100*i+j,margin)
            f=pair_features(state,x,a[rows],b[rows])
            f.index=rows
            pieces.append(f)
            if i==j:print(name,'fold',i,round(time.monotonic()-start,1),flush=True)
        out=pd.concat(pieces).sort_index()
        assert np.array_equal(out.index,np.arange(len(a)))
        state=train_head(x,tr,labels[tr],seed+777,margin)
        val=pair_features(state,x,*va[:2])
        torch.save(state,ROOT/f'{name}.pt')
        out.to_parquet(ROOT/f'{name}_train.parquet',index=False)
        val.to_parquet(ROOT/f'{name}_val.parquet',index=False)
        print(name,'val cosine AUC',round(__import__('sklearn').metrics.roc_auc_score(va[2],val['cos']),5),round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kinds',nargs='+')
    p.add_argument('--margin',default=MARGIN,type=float)
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        for k in a.kinds:run(k,a.margin,a.seeds)
