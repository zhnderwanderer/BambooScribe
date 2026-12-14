"""Paired image-endpoint bootstrap on fixed test pairs with shared source-image weights."""
from pathlib import Path

import numpy as np
import pandas as pd

from .cohort import LOCK, load


def main():
    lock = load(LOCK)
    data = Path(lock['protocol'])
    fold = pd.read_csv(data/'images.csv',dtype=str).query("split=='test'").reset_index(drop=True)
    ids = pd.Index(fold.image_id)
    groups = list(fold.groupby('scribe_id').indices.values())
    metrics = []
    for evaluation in ('test_balanced','test_natural'):
        pairs = pd.read_csv(data/(evaluation+'.csv'),dtype={'image_a':str,'image_b':str,'pair_id':str})
        positive = pairs.label.to_numpy() == 1
        a,b = ids.get_indexer(pairs.image_a),ids.get_indexer(pairs.image_b)
        if min(a.min(),b.min())<0:
            raise ValueError('Unknown endpoint')
        correct = {}
        selected = lock['selected']
        contrast = [(selected['frozen'],selected['classic']),('E2_classic_kissme_svm','B3_classic_svm'),
                    ('hard25','E2_classic_kissme_svm'),('hard50','E2_classic_kissme_svm')]
        ordered = sorted({n for pair in contrast for n in pair} | {'B8_background_svm'})
        for name in ordered:
            entry = lock['candidates'][name]
            decisions = []
            for seed in lock['seeds']:
                path=Path(entry['directory'])/f'seed-{seed}'/evaluation/(entry['model']+'_predictions.parquet')
                out=pd.read_parquet(path).set_index('pair_id').loc[pairs.pair_id]
                if not np.array_equal(out.label.astype(int),pairs.label):
                    raise ValueError('Manifest labels disagree')
                decisions.append((out.prediction.to_numpy()==pairs.label.to_numpy()).astype(float))
            correct[name]=np.mean(decisions,axis=0)
        acc = {n:[] for n in ordered}
        rng=np.random.default_rng(34501)
        for i in range(1001):
            weights = np.ones(len(ids),dtype=int)
            if i:
                for g in groups:
                    weights[g]=np.bincount(rng.integers(len(g),size=len(g)),minlength=len(g))
            pair_w=weights[a]*weights[b]
            if not pair_w[positive].sum() or not pair_w[~positive].sum():
                continue
            for n in ordered:
                hit=correct[n]
                acc[n].append(.5*(np.average(hit[positive],weights=pair_w[positive])+
                                   np.average(hit[~positive],weights=pair_w[~positive])))
        def record(label, samples):
            lower,upper=np.quantile(samples[1:],[.025,.975])
            metrics.append(dict(evaluation=evaluation,comparison=label,metric='balanced_accuracy',
                                estimate=samples[0],low=lower,high=upper,draws=len(samples)-1))
        for n,values in acc.items():
            record(n,np.array(values))
        for n,base in contrast:
            record(n+' minus '+base,np.array(acc[n])-acc[base])
    target=Path('reports/tables/image_bootstrap.csv')
    target.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(metrics).to_csv(target,index=False)


if __name__=='__main__':
    main()
