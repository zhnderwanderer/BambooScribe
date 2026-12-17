"""Apply each frozen ArcFace/handcrafted model to each of the three fixed test lists."""
import pandas as pd
import numpy as np
import torch, joblib, json
from threadpoolctl import threadpool_limits
from train_arc import ROOT,SEEDS,load_vectors,pair_features,comparisons,flat,merge,design,digest
from score_report import DS, read, prefix, prediction, load

def main():
    tables={d:read(ROOT/'datasets'/d/'images.csv') for d in DS}
    full=tables['merged']
    idx=pd.Index(full.image_id)
    raw,x=load_vectors(full)
    def locate(records):
        a,b=idx.get_indexer(records.image_a),idx.get_indexer(records.image_b)
        y=records.label.to_numpy('int64')
        assert min(a.min(),b.min())>=0
        assert np.array_equal(full.scribe_id.values[a]==full.scribe_id.values[b],y)
        return a,b,y
    exams={p:read(ROOT/'datasets'/p/'test.csv') for p in DS}
    external=pd.concat(exams.values(),ignore_index=True)
    i,j,_=locate(external)
    assert (full.split.values[np.r_[i,j]]=='test').all()
    audits=[]
    for d,df in tables.items():
        loc=idx.get_indexer(df.image_id)
        assert loc.min()>=0
        assert full.iloc[loc].reset_index(drop=True).equals(df)
        keep=(full.split=='train').to_numpy() & full.image_id.isin(df.image_id).to_numpy()
        assert keep.sum()==(df.split=='train').sum()
        assert not set(full[keep].slip_id)&set(full[full.split=='test'].slip_id)
        base=prefix(d,'fusion_16_lr',42)
        cfg=load(base/'selection.json')
        out=ROOT/'panels'/d
        out.mkdir(exist_ok=True,parents=True)
        for s in SEEDS:
            tr=locate(read(ROOT/'datasets'/d/f'train_{s}.csv'))
            assert keep[np.r_[tr[0],tr[1]]].all()
            # Recompute ridge responses using the original training graph only.
            bw=comparisons(raw,tr,keep,i,j)
            bank=pd.concat([bw,flat(raw,i,j)],axis=1).clip(0,1)
            head=pair_features(torch.load(base/f'arc_{s}.pt',map_location='cpu',weights_only=True),x,i,j)
            cols=merge(head,bank)
            for m,rec in cfg.items():
                c=rec['validation'][str(s)]
                th=c['threshold']
                file=base/f'{m}_{s}.joblib'
                assert c['weights']==digest(file)
                model=joblib.load(file)
                features=cols if m=='fusion_16_lr' else bank.drop(columns='pixel_background')
                scores=model.decision_function(design(features,rec['recipe']['selected']))
                assert np.isfinite(scores).all()
                for p,sub in exams.items():
                    u=scores[:len(sub)]
                    scores=scores[len(sub):]
                    pred=(u>=th).astype(int)
                    if p==d or p=='mined':
                        old=read(prediction(d,m,s,'test' if p==d else 'shared_test'))
                        assert old.pair_id.equals(sub.pair_id)
                        gap=float(np.abs(old.score.values-u).max())
                        flips=int(sum(old.prediction.values!=pred))
                        print(d,s,m,p,'max_diff',gap,'flips',flips,flush=True)
                        assert gap<1.e-3 and flips==0
                        audits.append(dict(dataset=d,seed=s,model=m,panel=p,max_diff=gap,flips=flips))
                    sub.assign(score=u,prediction=pred).to_csv(out/f'{m}_{s}_{p}.csv',index=False)
                assert len(scores)==0
    pd.DataFrame(audits).to_csv(ROOT/'panels'/'arc_checks.csv',index=False)
if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):main()
