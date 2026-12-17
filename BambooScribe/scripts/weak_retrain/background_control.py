"""Diagnostic control: background histograms only, no writer or article metadata."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from score_report import ROOT, OUT, DS, read, props, calc, validation_threshold

def main():
    out=OUT
    out.mkdir(exist_ok=True,parents=True)
    table=read(ROOT/'datasets/merged/images.csv').set_index('image_id')
    with np.load(ROOT/'prep/classic.npz') as z:
        idx=pd.Index(z['image_id'])
        x=z['background']
        assert x.shape==(9800,28) and idx.equals(table.index)
    def features(t):
        a=idx.get_indexer(t.image_a); b=idx.get_indexer(t.image_b)
        assert min(a.min(),b.min())>=0
        return np.c_[np.abs(x[a]-x[b]),(x[a]+x[b])/2]
    rows=[]
    for d in DS:
        folder=ROOT/'datasets'/d
        t=read(folder/'train_42.csv')
        v=read(folder/'val.csv')
        assert (table.loc[np.r_[t.image_a,t.image_b]].split=='train').all()
        assert (table.loc[np.r_[v.image_a,v.image_b]].split=='val').all()
        model=ExtraTreesClassifier(n_estimators=256,min_samples_leaf=5,random_state=42,n_jobs=2)
        model.fit(features(t),t.label)
        # Score in a fixed tree order.
        model.n_jobs=1
        transfer=lambda f:model.predict_proba(features(f))[:,1]
        th=validation_threshold(v.label.values,transfer(v))
        for p in DS:
            q=read(ROOT/'datasets'/p/'test.csv')
            assert (table.loc[np.r_[q.image_a,q.image_b]].split=='test').all()
            z=props(q,table)
            u=transfer(q);pred=(u>=th).astype(int);y=q.label.values
            k=~z.same_article.values
            row=dict(dataset=d,panel=p,threshold=th,**calc(y,u,pred),cross_title_ba=calc(y[k],u[k],pred[k])['ba'])
            rows.append(row)
            q.assign(score=u,prediction=pred).to_csv(out/f'background_{d}_{p}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    df=pd.DataFrame(rows)
    df.to_csv(out/'background.csv',index=False,encoding='utf-8-sig')
    print(df[['dataset','panel','acc','auc','cross_title_ba']].round(4).to_string(index=False))
if __name__=='__main__':main()
