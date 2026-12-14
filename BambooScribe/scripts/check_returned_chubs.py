"""Audit a returned CHUBS v1 zip without extracting or loading its checkpoints."""
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
import pandas as pd
from bambooscribe.efe15k_features import checked, load_images, read_pairs, CHECKS, DATA
from bambooscribe.model import validation_threshold, measure
from scripts.summarize_efe15k import weights, SEEDS

out=Path('reports/efe15k/returned')
out.mkdir(exist_ok=True)
path=Path(sys.argv[1])
def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def check_metrics(values,ref):
    for key,v in ref.items():
        if key in values:
            assert abs(v-values[key])<1e-10,(key,v,values[key])

df=load_images()
(a,b,y),ids=read_pairs(df,'test')
(_,_,vy),vid=read_pairs(df,'val')
assert len(y)==2400 and len(vy)==1200
details=[]
times=[]
predictions={}
test=pd.DataFrame(dict(pair_id=ids,image_a=df.image_id.values[a],image_b=df.image_id.values[b],label=y))
with ZipFile(path) as z:
    assert len(z.namelist())==len(set(z.namelist()))==26 and sum(i.file_size for i in z.infolist())<100_000_000
    assert z.testzip() is None and z.read('checksums.json')==CHECKS.read_bytes()
    for name in json.loads(CHECKS.read_bytes()):
        checked(name)
    summary=json.loads(z.read('summary.json'))
    assert summary['mode']=='full'
    for name in ['siamese','svm']:
        preds=[]
        for seed in SEEDS:
            base=f'{name}-{seed}/'
            m=json.loads(z.read(base+'metrics.json'))
            assert m['seed']==seed and m['model']==name
            sig=m['signature']
            for key,f in [('data','checksums.json'),('run','run.py'),('config','selected.json'),('profile','profile.py')]:
                assert sha((Path('gpu4060')/f).read_bytes())==sig[key]
            assert set(m['files'])==({'test.csv','val.csv','history.json','best.pt'} if name=='siamese' else {'test.csv','val.csv'})
            for f,h in m['files'].items():
                assert sha(z.read(base+f))==h
            for fold,keys,labels in [('val',vid,vy),('test',ids,y)]:
                t=pd.read_csv(io.BytesIO(z.read(base+fold+'.csv')),converters={'score':float})
                assert t.pair_id.is_unique and np.array_equal(t.pair_id,keys) and np.array_equal(t.label,labels)
                score=t.score.values
                assert np.isfinite(score).all()
                if fold=='val':
                    threshold=validation_threshold(labels,score)
                assert np.array_equal(t.prediction,score>=threshold)
                stats=measure(labels,score,threshold)
                check_metrics(stats,m[fold])
            preds.append(t.prediction.values)
            details.append(dict(model=name,seed=seed,correct=int((t.prediction.values==y).sum()),**stats))
            test[f'{name}_{seed}']=t.prediction.values
            if name=='siamese':
                history=json.loads(z.read(base+'history.json'))
                assert [r['epoch'] for r in history]==list(range(1,len(history)+1))
                best=max(history,key=lambda r:(r['val']['balanced_accuracy'],r['val']['auc']))
                check_metrics(best['val'],m['val'])
                times.append(dict(seed=seed,epochs=len(history),best_epoch=best['epoch'],val_ba=best['val']['balanced_accuracy'],
                                  seconds=sum(e['seconds'] for e in history),engine=sig['engine'],batch=sig['batch'],bf16=sig['bf16']))
        predictions[name]=np.stack(preds)
        check_metrics(pd.DataFrame(details)[lambda d:d.model==name].mean(numeric_only=True),summary['metrics'][name])

root=Path('results/efe15k')
local=pd.read_parquet(root/'search_scores.parquet')
assert np.array_equal(local.pair_id,ids) and np.array_equal(local.label,y)
locked=json.loads((root/'search_lock.json').read_text())
assert locked['winner']=='auto16_svm'
for f,h in locked['files'].items():
    if f.endswith('checksums.json'):assert h==sha(CHECKS.read_bytes())
for model in ('published_svm','auto16_svm'):
    preds=[]
    for seed in SEEDS:
        key=f'{model}_{seed}'
        scores=local[key].values
        saved=pd.read_csv(root/'search_test.csv',converters={'threshold':float})
        ref=saved[(saved.name==model)&(saved.seed==seed)].iloc[0]
        threshold=locked['thresholds'][key] if model=='auto16_svm' else ref.threshold
        stats=measure(y,scores,threshold)
        check_metrics(stats,ref)
        preds.append((scores>=threshold).astype(int))
        test[key]=preds[-1]
        details.append(dict(model=model,seed=seed,correct=int((preds[-1]==y).sum()),**stats))
    predictions[model]=np.stack(preds)
d=pd.DataFrame(details)
d.to_csv(out/'by_seed.csv',index=False)
avg=d.groupby('model')[['accuracy','auc','f1','far','frr','eer','correct']].mean()
avg.to_csv(out/'summary.csv')
times=pd.DataFrame(times)
times.to_csv(out/'timing.csv',index=False)
w=weights(df,a,b)
groups={'same_slip':df.slip_id.values[a]==df.slip_id.values[b],
        'same_article_other_slip':(df.slip_id.values[a]!=df.slip_id.values[b])&(df.article.values[a]==df.article.values[b]),
        'cross_article_positive':(df.article.values[a]!=df.article.values[b])&(y==1),'negative':y==0}
assert np.all(sum(t.astype(int) for t in groups.values())==1)
sub=pd.DataFrame([dict(group=g,count=int(t.sum()),**{k:float((v[:,t]==y[t]).mean()) for k,v in predictions.items()}) for g,t in groups.items()])
sub.to_csv(out/'groups.csv',index=False)
test.to_csv(out/'decisions.csv',index=False)
pairs=[]
for p,q in [('auto16_svm','siamese'),('svm','siamese'),('auto16_svm','svm'),('svm','published_svm')]:
    delta=(predictions[p]==y).astype(float)-(predictions[q]==y)
    z=np.mean([(w[:,y==l]@delta.mean(0)[y==l])/w[:,y==l].sum(1) for l in [0,1]],axis=0)
    low,high=np.quantile(z,[.025,.975])
    pairs.append(dict(model=p,reference=q,delta_ba=delta.mean(),lo=low,hi=high,
                      corrected=(delta>0).sum()/3,regressed=(delta<0).sum()/3,changed_total=(delta!=0).sum()))
pairs=pd.DataFrame(pairs)
pairs.to_csv(out/'paired.csv',index=False)
print(avg.to_string(),d[['model','seed','correct','accuracy','auc']].to_string(index=False),times.to_string(index=False),times.seconds.sum(),sub.to_string(index=False),pairs.to_string(index=False),sep='\n')
with path.open('rb') as f:
    (out/'archive.sha256').write_text(hashlib.file_digest(f,'sha256').hexdigest()+'\n')
