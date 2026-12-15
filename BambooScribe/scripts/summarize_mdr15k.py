"""Compare locked scores pairwise to previous experiments. Test pairs are shared across seeds."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from bambooscribe.efe15k_features import load_images, read_pairs, SEEDS
from bambooscribe.experiment import digest
from bambooscribe.model import measure
from scripts.summarize_efe15k import weights
from scripts.summarize_arc15k import compare

OUT=Path('results/mdr15k')
DEST=Path('reports/mdr15k')
DINO=Path('results/arc15k')
SIAM=Path('reports/efe15k/returned')

def check(frame,pids,y):
    assert np.array_equal(frame.pair_id,pids)
    assert np.array_equal(frame.label,y)

def run():
    DEST.mkdir(exist_ok=True,parents=True)
    for f,h in json.loads((OUT/'hashes.json').read_text()).items():
        assert digest(OUT/f)==h
    lock=json.loads((OUT/'lock.json').read_text())
    d=load_images()
    (a,b,y),pids=read_pairs(d,'test')
    table=pd.read_parquet(OUT/'scores.parquet')
    check(table,pids,y)
    same=d.slip_id.values[a]==d.slip_id.values[b]
    work=d.article.values[a]==d.article.values[b]
    cross=(y==1)&~work
    subsets={'same_slip':same,'same_work_other_slip':work&~same,'cross':cross,'negative':y==0}
    assert [m.sum() for m in subsets.values()]==[529,357,314,1200]
    assert np.all(sum(m.astype(int) for m in subsets.values())==1)
    pred={};raw=[]
    def save(name,seed,decision,row):
        assert row['n']==len(y) and np.isclose((decision==y).mean(),row['accuracy'])
        pred.setdefault(name,{})[seed]=decision
        raw.append(dict(name=name,seed=seed,**row,correct=int((decision==y).sum()),
                        **{k:(decision[mask]==y[mask]).mean() for k,mask in subsets.items()}))
    for r in pd.read_csv(OUT/'metrics.csv',converters={'threshold':float}).itertuples():
        arm=f'{r.arm}_{r.method}'
        key=f'{arm}_{r.seed}'
        sel=lock['selections'][key]
        threshold=sel['threshold']
        assert threshold==r.threshold and sel['epoch']==r.epoch
        name=arm if r.view=='original' else arm+'_'+r.view
        s=table[key+'_'+r.view].values
        m=measure(y,s,threshold)
        for k,v in m.items():assert np.isclose(v,getattr(r,k))
        save(name,r.seed,s>=threshold,dict(epoch=r.epoch,validation=r.validation,changed=r.changed,**m))
    # Use the exact prior score vectors and thresholds, with a separate input-order check.
    old=pd.read_parquet(DINO/'scores.parquet')
    check(old,pids,y)
    keys={'mix_25_fusion_efe16_lr':'arc_efe','mix_25_head_cosine':'dino_cosine',
          'mix_25_head_posterior':'dino_posterior','old':'old_svm'}
    for view in ('flat','smooth','median'):
        keys['mix_25_fusion_efe16_lr_'+view]='arc_efe_'+view
    for r in pd.read_csv(DINO/'test.csv',converters={'threshold':float}).itertuples():
        if r.name not in keys:continue
        s=old[f'{r.name}_{r.seed}'].values
        m=measure(y,s,r.threshold)
        assert np.isclose(m['accuracy'],r.accuracy)
        save(keys[r.name],r.seed,s>=r.threshold,m)
    prev=pd.read_csv(SIAM/'decisions.csv')
    check(prev,pids,y)
    for r in pd.read_csv(SIAM/'by_seed.csv').itertuples():
        if r.model!='siamese':continue
        save('siamese',r.seed,prev[f'siamese_{r.seed}'].values.astype(bool),
             {k:getattr(r,k) for k in ('n','positives','negatives','threshold','accuracy','auc','far','frr','eer','f1')})
    per=pd.DataFrame(raw)
    per.sort_values(['name','seed']).to_csv(DEST/'by_seed.csv',index=False)
    summary=per.groupby('name')[['accuracy','auc','far','frr','f1','eer','same_slip','same_work_other_slip','cross','negative','correct','changed']].mean()
    summary.to_csv(DEST/'summary.csv')
    pred={k:np.stack([v[s] for s in SEEDS]) for k,v in pred.items()}
    q=[('full_cosine','plain_cosine'),('full_posterior','plain_posterior'),
       ('full_cosine','dino_cosine'),('full_posterior','dino_posterior'),('full_posterior','full_cosine')]
    for m in ('full_cosine','full_posterior'):
        for ref in ('arc_efe','siamese','old_svm'):q.append((m,ref))
        for view in ('smooth','median','flat'):q.append((m+'_'+view,m))
    w=weights(d,a,b)
    paired=pd.DataFrame([compare(w,pred,y,cross,m,r) for m,r in q])
    paired.to_csv(DEST/'paired.csv',index=False)
    details=table[['pair_id','image_a','image_b','label']].copy()
    rows=[]
    for name in ('full_cosine','plain_cosine','full_posterior','plain_posterior','arc_efe','dino_cosine','dino_posterior','siamese'):
        for i,seed in enumerate(SEEDS):details[f'{name}_{seed}']=pred[name][i].astype(int)
        for writer in sorted(d.scribe_id.unique()):
            for tag,idx in [('all_same_hand',y==1),('cross',cross)]:
                mask=(d.scribe_id.values[a]==writer)&idx
                if mask.any():
                    rows.append(dict(model=name,writer=writer,subset=tag,count=mask.sum(),recall=pred[name][:,mask].mean()))
    details.to_csv(DEST/'decisions.csv',index=False)
    pd.DataFrame(rows).to_csv(DEST/'by_writer.csv',index=False)
    route=pd.read_parquet(OUT/'routes.parquet')
    assert len(route)==2236*3*4
    scales=['fine','middle','coarse']
    assert np.allclose(route[scales].sum(axis=1),1)
    route.groupby(['seed','view'])[[*scales,*[s+'_zero' for s in scales]]].agg(['mean','std']).to_csv(DEST/'routes.csv')
    print(summary.round(5).to_string())
    print(paired.round(5).to_string(index=False))

if __name__=='__main__':run()
