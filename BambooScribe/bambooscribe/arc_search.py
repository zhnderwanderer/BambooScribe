"""Choose ArcFace + EFE by validation BA, before evaluating any new arm on test pairs."""
from pathlib import Path
import sys,json
import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .arc_views import ROOT
from .efe15k_features import CACHE,SEEDS,load_images,read_pairs,CHECKS,OUT
from .efe15k_search import design,expressions,forward
from .efe_design import write_once
from .model import validation_threshold,measure
from .experiment import digest

DEST=Path('results/arc15k')
HEADS=['mix_25','mix_0','pairs_25','gray_25','flat_25','binary_25','paper_25']
FUSED=HEADS[:3]

def merge(head,old=None):
    # Use the original forward search unchanged. Reassign its five pivot slots.
    col={'posterior':'mix_cos','cos':'mix_overlap','low_conf':'mix_min_peak',
         'high_conf':'mix_max_peak','support':'mix_shared'}
    primary=head.rename(columns={k:col.get(k,'head_'+k) for k in head})
    if old is None:return primary
    return pd.concat([primary,old.drop(columns='pixel_background').add_prefix('old_')],axis=1)

def search(train,y):
    names=list(train[42].columns)
    tokens=expressions(names)
    grams=[];targets=[]
    for seed in SEEDS:
        x=StandardScaler().fit_transform(design(train[seed],tokens))
        g=x.T@x/len(x);g.flat[::len(g)+1]+=.002
        grams.append(g)
        targets.append(x.T@(2*y[seed]-1)/len(x))
        del x
    selected,path=forward(grams,targets,tokens)
    return dict(count=len(tokens),selected=selected,path=path)

def classify(kind):
    clf=SVC(C=1.,kernel='rbf',gamma='scale',cache_size=256) if kind=='svm' else LogisticRegression(C=.1,max_iter=500)
    return make_pipeline(StandardScaler(),clf)

def score(model,columns,bank):
    X=design(bank,columns)
    return X[:,0].astype(float) if model is None else model.decision_function(X)

def train_one(head,df):
    y={s:read_pairs(df,'train_'+str(s))[0][-1] for s in SEEDS}
    truth=read_pairs(df,'val')[0][-1]
    selections={};rows=[];files={}
    for fusion in ([False,True] if head in FUSED else [False]):
        def bank(s,split):
            base=ROOT/f'{head}_{s}'
            f=Path(f'{base}_{split}.parquet')
            files[str(f)]=digest(f)
            t=pd.read_parquet(f)
            old=None
            if fusion:
                oldpath=CACHE/f'{s}_{split}.parquet'
                files[str(oldpath)]=digest(oldpath)
                old=pd.read_parquet(oldpath)
            return merge(t,old)
        train={s:bank(s,'train') for s in SEEDS}
        valid={s:bank(s,'val') for s in SEEDS}
        recipe=search(train,y)
        k='fusion' if fusion else 'head'
        selections[k]=recipe
        print(head,k,recipe['count'],recipe['selected'][:5],flush=True)
        variants=[('efe16_lr','lr',16),('efe16_svm','svm',16)]
        if head in FUSED:variants.extend([('efe8_svm','svm',8),('efe8_lr','lr',8)])
        if not fusion:variants.extend([('cosine',None,0),('posterior',None,0)])
        for tag,kind,width in variants:
            cols=recipe['selected'][:width] if width else ['mix_cos' if tag=='posterior' else 'mix_overlap']
            name=f'{head}_{k}_{tag}'
            for s in SEEDS:
                model=None
                if kind:
                    model=classify(kind).fit(design(train[s],cols),y[s])
                    path=ROOT/f'{name}_{s}.joblib'
                    joblib.dump(model,path)
                    files[str(path)]=digest(path)
                pred=score(model,cols,valid[s])
                rows.append(dict(name=name,head=head,fusion=fusion,seed=s,columns=cols,kind=kind,
                                 **measure(truth,pred,validation_threshold(truth,pred))))
    for s in SEEDS:
        f=ROOT/f'{head}_{s}.pt'
        files[str(f)]=digest(f)
    sources=[Path('bambooscribe')/f'arc_{f}.py' for f in ('head','views','pairs','search')]
    files.update({str(p):digest(p) for p in sources})
    write_once(DEST/f'{head}.json',dict(recipes=selections,records=rows,files=files))
    print(summary(rows).to_string(),flush=True)

def summary(rows):
    return pd.DataFrame(rows).groupby('name')[['accuracy','auc']].mean().sort_values(['accuracy','auc'],ascending=False)

def freeze():
    rows=[];files={}
    for h in HEADS:
        f=DEST/f'{h}.json';r=json.loads(f.read_text())
        assert all(digest(k)==v for k,v in r['files'].items())
        rows+=r['records']
        files[str(f)]=digest(f)
    for f in [CHECKS,OUT/'search_lock.json',OUT/'programs.json',CACHE/'classic.npz',
              *[ROOT/(k+'.npz') for k in ('flat','binary','paper')]]:
        files[str(f)]=digest(f)
    data=pd.DataFrame(rows)
    assert data.groupby('name').seed.apply(lambda x:sorted(x)==list(SEEDS)).all()
    s=summary(rows)
    # Primary experiment: joint gray+binary ArcFace with generated formulas, all comparisons reported.
    eligible=s[s.index.str.startswith('mix_25_')&s.index.str.contains('_efe')]
    peers=s[s.index.str.startswith('pairs_25_')&s.index.str.contains('_efe')]
    record=dict(rule='Mean validation BA then AUC, mix_25 head or fusion, EFE 8/16 LR or RBF-SVM. '
                'Separately pick a positive-components-only model by the same rule. All arms reported.',
                winner=eligible.index[0],pairs_only=peers.index[0],files=files,
                thresholds={f"{r['name']}_{r['seed']}":r['threshold'] for r in rows})
    write_once(DEST/'lock.json',record)
    s.to_csv(DEST/'validation.csv')
    print('Locked:',record['winner'],record['pairs_only'],flush=True)
    print(s.head(12))
if __name__=='__main__':
    with threadpool_limits(limits=3):
        df=load_images()
        for h in sys.argv[1:] or HEADS+['lock']:
            if h=='lock':freeze()
            else:
                assert h in HEADS
                train_one(h,df)
