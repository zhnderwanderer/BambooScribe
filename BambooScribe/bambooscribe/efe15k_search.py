"""Forward residual search across three training seeds. Selection uses validation only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from itertools import combinations
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from .efe15k_features import load_images,read_pairs,SEEDS,CACHE,OUT
from .experiment import write_json
from .model import validation_threshold, measure
from .evolutionary_features import BINARY,UNARY

BASE=['mix_cos','mix_overlap']
PIVOTS=[*BASE,'mix_min_peak','mix_max_peak','mix_shared']


def expressions(names):
    out=list(names)
    for x in names:
        out.extend(f'{op}({x})' for op in ('sqrt','sq'))
    for a,b in combinations(names,2):
        if a in PIVOTS or b in PIVOTS:
            out.extend(f'{op}({a},{b})' for op in ('gap','mul','rel'))
    return out


def design(x,program):
    cols=[]
    for token in program:
        if token in x.columns:
            col=x[token].to_numpy()
        else:
            op,keys=token[:-1].split('(')
            values=[x[key].to_numpy(dtype=float) for key in keys.split(',')]
            col=(UNARY[op] if len(values)==1 else BINARY[op])(*values)
        cols.append(col)
    return np.column_stack(cols)


def forward(grams,targets,tokens):
    # Exact gain in regularized least squares from adding one standardized column.
    # Scores are training objectives, never performance estimates.
    start=[tokens.index(c) for c in BASE]
    path=[]
    while len(start)<16:
        gains=[]
        for g,b in zip(grams,targets):
            w=np.linalg.solve(g[np.ix_(start,start)],g[start,:])
            denom=np.diag(g)-(w*g[start,:]).sum(0)
            gains.append((b-b[start]@w)**2/np.maximum(denom,1e-10))
        values=np.mean(gains,axis=0)-.25*np.std(gains,axis=0,ddof=1)
        values[start]=-np.inf
        i=int(values.argmax())
        start.append(i)
        path.append(dict(added=tokens[i],gain=float(values[i]),seed_gains=[float(r[i]) for r in gains]))
    return [tokens[i] for i in start],path


def search():
    df=load_images()
    yv=read_pairs(df,'val')[0][-1]
    y={s:read_pairs(df,'train_'+str(s))[0][-1] for s in SEEDS}
    train={s:pd.read_parquet(CACHE/f'{s}_train.parquet') for s in SEEDS}
    val={s:pd.read_parquet(CACHE/f'{s}_val.parquet') for s in SEEDS}
    base=[k for k in train[42] if k!='pixel_background']
    tokens=expressions(base)
    grams,targets=[],[]
    for s in SEEDS:
        x=StandardScaler().fit_transform(design(train[s],tokens))
        gram=x.T@x/len(x)
        gram.flat[::len(gram)+1]+=.002
        grams.append(gram)
        targets.append(x.T@(2*y[s]-1)/len(x))
        del x
    selected,path=forward(grams,targets,tokens)
    count=len(base)
    simple,_=forward([g[:count,:count] for g in grams],[b[:count] for b in targets],base)
    plan={'control':BASE,'manual':BASE+['mix_min_peak','mix_max_peak'],
          'primitive8':simple[:8], 'auto4':selected[:4], 'auto8':selected[:8], 'auto16':selected,
          'all94':base,'background':['pixel_background']}
    print(len(tokens),selected,flush=True)
    write_json(OUT/'programs.json',dict(candidates=len(tokens),primitives=base,path=path,plan=plan))
    def evaluate(args):
        name,kind,s=args
        program=plan[name]
        classifier=SVC(C=1.,gamma='scale',kernel='rbf',cache_size=512) if kind=='svm' else LogisticRegression(C=.1,max_iter=500)
        model=make_pipeline(StandardScaler(),classifier)
        model.fit(design(train[s],program),y[s])
        scores=model.decision_function(design(val[s],program))
        record=dict(name=name+'_'+kind,seed=s,**measure(yv,scores,validation_threshold(yv,scores)))
        joblib.dump(model,CACHE/f'{name}_{kind}_{s}.joblib')
        print(record['name'],s,record['accuracy'],record['auc'],flush=True)
        return record
    jobs=[(name,kind,s) for kind in ['lr','svm'] for name in plan for s in SEEDS
          if not (kind=='svm' and name in ('background','all94'))]
    with ThreadPoolExecutor(max_workers=3) as pool:
        records=list(pool.map(evaluate,jobs))
    write_json(OUT/'search_val.json',records)
    scores=pd.DataFrame(records).groupby('name')[['accuracy','auc']].mean().sort_values(['accuracy','auc'],ascending=False)
    print(scores)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        search()
