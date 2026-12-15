"""Separate luminance and gradient distributions using the original histogram control."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from bambooscribe.efe15k_features import CACHE,load_images,read_pairs,SEEDS
from bambooscribe.model import measure,validation_threshold
from bambooscribe.efe_design import write_once

def similarity(x,pair):
    a,b,_=pair
    u,v=x[a],x[b]
    return ((1+(u*v).sum(1)/np.maximum(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1),1e-9))/2).astype(float)[:,None]

def main():
    df=load_images()
    with np.load(CACHE/'classic.npz') as f:
        assert np.array_equal(df.image_id,f['image_id'])
        data=f['background']
    val=read_pairs(df,'val')[0]
    records=[];runs=[]
    for seed in SEEDS:
        tr=read_pairs(df,'train_'+str(seed))[0]
        for name,x in [('gray_hist',data[:,:16]),('gradient_hist',data[:,16:]),('combined_hist',data)]:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
            model.fit(similarity(x,tr),tr[2])
            v=model.decision_function(similarity(x,val))
            th=validation_threshold(val[2],v)
            records.append(dict(name=name,seed=seed,**measure(val[2],v,th)))
            runs.append((name,seed,x,model,th))
    write_once(Path('results/arc15k/hist_val.json'),records)
    te=read_pairs(df,'test')[0]
    metrics=[]
    for name,seed,x,model,th in runs:
        s=model.decision_function(similarity(x,te))
        metrics.append(dict(name=name,seed=seed,**measure(te[2],s,th)))
    out=pd.DataFrame(metrics)
    out.to_csv('reports/arc15k/histograms.csv',index=False)
    print(out.groupby('name')[['accuracy','auc']].mean())
if __name__=='__main__':main()
