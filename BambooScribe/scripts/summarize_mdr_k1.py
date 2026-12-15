"""Validate the returned MDR-Net K=1 archive and compare paired predictions to frozen runs."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from mdr4060.data import HERE, SEEDS, manifests, sha
from bambooscribe.model import measure, validation_threshold
from scripts.summarize_arc15k import compare, interval
from scripts.summarize_efe15k import weights

OUT=Path('reports/mdr_k1')
ARC=Path('results/arc15k')
SCORES={'cosine':('score','prediction'),'posterior':('posterior','posterior_prediction')}


def check_metrics(a,b):
    for k,v in a.items():
        if not np.isclose(v,b[k],rtol=0,atol=1e-12):
            raise ValueError((k,v,b[k]))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive',type=Path)
    ap.add_argument('--bundle',type=Path,default=Path('artifacts/gpu-test/bundle'))
    args=ap.parse_args()
    rows,_,parts,pairs,writers=manifests(args.bundle)
    images=pd.DataFrame(rows)
    pid,a,b,y=pairs['test']
    same=images.slip_id.values[a]==images.slip_id.values[b]
    work=images.article.values[a]==images.article.values[b]
    cross=(y==1)&~work
    masks={'same_slip':same,'same_work_other_slip':work&~same,'cross':cross,'negative':y==0}
    assert [m.sum() for m in masks.values()]==[529,357,314,1200]
    details=pd.read_csv(args.bundle/'test.csv')
    old=pd.read_csv('reports/mdr15k/decisions.csv')
    assert old[details.columns].equals(details)
    predictions={}
    per=[]
    def add(name,seed,pred,metrics,epoch=None,seconds=None):
        predictions.setdefault(name,[]).append(pred)
        details[f'{name}_{seed}']=pred.astype(int)
        assert np.isclose(metrics['accuracy'],(pred==y).mean())
        per.append(dict(model=name,seed=seed,epoch=epoch,seconds=seconds,**metrics,
                        correct=int((pred==y).sum()),fp=int((pred & (y==0)).sum()),fn=int((~pred & (y==1)).sum()),
                        **{k:float((pred[m]==y[m]).mean()) for k,m in masks.items()}))

    with ZipFile(args.archive) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())==22
        def read(name):
            return json.loads(z.read(name+'.json'))
        cfg=read('config')
        summary=read('summary')
        assert cfg['k']==summary['k']==1 and summary['primary']=='cosine'
        assert cfg['writers']==writers and cfg['seeds']==summary['seeds']==list(SEEDS)
        assert cfg['epochs']==100 and cfg['batch']==64
        assert read('checksums')==json.loads((HERE/'checksums.json').read_text())
        for f,h in cfg['code'].items():
            path=(HERE if f not in ('model.py','metric_learning.py') else Path('bambooscribe'))/f
            assert sha(path)==h, f
        for seed in SEEDS:
            info=read(f'{seed}/metrics')
            assert info['cfg']==dict(cfg,seed=seed)
            for f,digest in info['files'].items():
                assert hashlib.sha256(z.read(f'{seed}/{f}')).hexdigest()==digest
            history=read(f'{seed}/history')
            assert [r['epoch'] for r in history]==list(range(1,101))
            best=max(history,key=lambda row:(row['val']['balanced_accuracy'],row['val']['auc']))
            selection=read(f'{seed}/selection')
            assert best['epoch']==selection['epoch']==info['best_epoch']
            seconds=sum(r['seconds'] for r in history)
            for split,(ids,_,_,truth) in pairs.items():
                table=pd.read_csv(z.open(f'{seed}/{split}.csv'),converters={'score':float,'posterior':float})
                assert table.pair_id.tolist()==ids and np.array_equal(table.label,truth)
                for key,(sc,pr) in SCORES.items():
                    threshold=selection['thresholds'][key]
                    scores=table[sc].values
                    assert np.isfinite(scores).all()
                    if split=='val':
                        assert threshold==validation_threshold(truth,scores)
                    pred=scores>=threshold
                    assert np.array_equal(pred,table[pr])
                    result=measure(truth,scores,threshold)
                    check_metrics(result,info[split][key])
                    if split=='val' and key=='cosine':
                        check_metrics(result,best['val'])
                    if split=='test':
                        add(key,seed,pred,result,best['epoch'],seconds)
                        details[f'{key}_score_{seed}']=scores
        for key in SCORES:
            check_metrics(summary[key],pd.DataFrame(per).query('model==@key').mean(numeric_only=True))
        config={'archive_sha256':sha(args.archive),'config':cfg,'gpu':read('gpu'),'test_slips':int(images.iloc[parts['test']].slip_id.nunique())}

    hashes=json.loads((ARC/'test_files.json').read_text())
    for f in ['lock.json','scores.parquet','test.csv']:
        assert sha(ARC/f)==hashes[str(ARC/f)]
    winner=json.loads((ARC/'lock.json').read_text())['winner']
    ref=pd.read_parquet(ARC/'scores.parquet')
    assert ref.pair_id.tolist()==pid and np.array_equal(ref.label,y)
    results=pd.read_csv(ARC/'test.csv',converters={'threshold':float})
    old_rows=pd.read_csv('reports/mdr15k/by_seed.csv')
    for seed in SEEDS:
        r=results[(results.name==winner)&(results.seed==seed)].iloc[0]
        vals=ref[f'{winner}_{seed}'].values
        decision=vals>=r.threshold
        metrics=measure(y,vals,r.threshold)
        check_metrics(metrics,r)
        assert np.array_equal(decision,old[f'arc_efe_{seed}'])
        add('fusion',seed,decision,metrics)
        details[f'fusion_score_{seed}']=vals
        for method in ('full_cosine','full_posterior'):
            r=old_rows[(old_rows.name==method)&(old_rows.seed==seed)].iloc[0]
            add(method,seed,old[f'{method}_{seed}'].values.astype(bool),{k:r[k] for k in metrics})
    per=pd.DataFrame(per)
    means=per.groupby('model')[['accuracy','auc','f1','far','frr','eer','correct','fp','fn',*masks]].mean()
    pred={k:np.stack(v) for k,v in predictions.items()}
    w=weights(images,a,b)
    comparisons=[]
    for key,base in [('fusion','cosine'),('fusion','posterior'),('cosine','full_cosine'),('posterior','full_posterior')]:
        comp=compare(w,pred,y,cross,key,base)
        for sub,mask in [('far',y==0),('frr',y==1)]:
            err=(pred[key]!=y).mean(0)-(pred[base]!=y).mean(0)
            comp[sub+'_lo'],comp[sub+'_hi']=np.quantile(interval(w,err,mask),[.025,.975])
        comparisons.append(comp)
    paired=pd.DataFrame(comparisons)
    ranks=[]
    for method in ['cosine','posterior','fusion']:
        for seed in SEEDS:
            vals=details[f'{method}_score_{seed}'].to_numpy()
            top=np.argsort(-vals,kind='stable')[:500]
            ranks.append(dict(model=method,seed=seed,hits=int(y[top].sum()),precision=float(y[top].mean()),
                              cross_hits=int(cross[top].sum()),cross_recall=float(cross[top].mean()*500/cross.sum()),
                              tied_at_cutoff=bool((vals==vals[top[-1]]).sum()>1)))
    by_writer=[]
    for writer in sorted(set(images.scribe_id.values[a[cross]])):
        mask=(images.scribe_id.values[a]==writer)&cross
        by_writer.append(dict(writer=writer,n=int(mask.sum()),
                              **{k:pred[k][:,mask].mean() for k in ('cosine','posterior','fusion')}))
    OUT.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(by_writer).to_csv(OUT/'by_writer.csv',index=False)
    (OUT/'audit.json').write_text(json.dumps(config,indent=2)+'\n')
    means.to_csv(OUT/'summary.csv')
    for name,frame in [('by_seed',per),('paired',paired),('decisions',details),('top500',pd.DataFrame(ranks))]:
        frame.to_csv(OUT/(name+'.csv'),index=False)
    print(means.to_string(),paired.to_string(index=False),pd.DataFrame(ranks).to_string(index=False),sep='\n')
    print(per[['model','seed','epoch','seconds','accuracy','auc','fp','fn','cross']].to_string(index=False))
    print('Test slips',config['test_slips'])


if __name__=='__main__':
    main()
