"""Verify seed 123 from saved vectors, val decisions, hashes, and pair order on CPU."""
from pathlib import Path
import os
import sys
import csv
import hashlib
import json

sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
HOME=Path(__file__).resolve().parent
ROOT=HOME.parent.parent
sys.path.insert(0,str(ROOT))
import numpy as np
from bambooscribe.model import measure, validation_threshold


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(name,seed=123):
    folder=ROOT/'wang'/name/str(seed)
    inputs=ROOT/'datasets'/name
    r=read(folder/'metrics.json')
    ref=read(ROOT/'wang'/name/'42'/'metrics.json')['signature']
    assert r['model']=='siamese' and r['dataset']==name and r['seed']==seed
    assert r['signature']==dict(ref,seed=seed) and r['signature']['batch']==32
    assert r['signature']['adapter']==sha(ROOT/'wang'/'train.py')
    assert r['signature']['run']==sha(ROOT/'gpu4060'/'run.py')
    assert r['signature']['manifest']==sha(inputs/'manifest.json')
    assert all(sha(inputs/f)==sig for f,sig in read(inputs/'manifest.json')['files'].items())
    assert all(sha(folder/f)==sig for f,sig in r['files'].items())
    hist=read(folder/'history.json')
    best=max(hist,key=lambda x:(x['val']['balanced_accuracy'],x['val']['auc']))
    assert best['epoch']==r['best_epoch'] and best['val']==r['val']
    assert (len(hist)==12 or (len(hist)>=5 and len(hist)-r['best_epoch']>=3))
    wanted=[item['image_id'] for item in rows(inputs/'images.csv') if item['split']=='test']
    with np.load(folder/'test_embeddings.npz',allow_pickle=False) as em:
        assert em['image_id'].tolist()==wanted
        vec=em['embedding']
    assert vec.shape==(r['test_images'],10) and np.isfinite(vec).all()
    lookup={k:i for i,k in enumerate(wanted)}
    threshold=r['val']['threshold']
    for part in ('val','test','shared_test'):
        pairs=rows(inputs/(part+'.csv'))
        pred=rows(folder/(part+'.csv'))
        assert all((a['pair_id'],a['label'])==(b['pair_id'],b['label'])
                   for a,b in zip(pairs,pred,strict=True))
        y=np.array([int(p['label']) for p in pairs])
        scores=np.array([float(p['score']) for p in pred])
        assert np.array_equal(scores>=threshold,[int(p['prediction']) for p in pred])
        if part=='val':
            assert len(y)==1200 and validation_threshold(y,scores)==threshold
        else:
            assert len(y)==2400 and y.sum()==1200
            left,right=[[lookup[p[k]] for p in pairs] for k in ('image_a','image_b')]
            assert np.array_equal(-np.linalg.norm(vec[left]-vec[right],axis=1),scores)
        assert measure(y,scores,threshold)==r[part]
    if seed==123:
        host=read(HOME/f'host_{name}.json')
        assert host['identical_float32_bits'] and host['identical_stride']
        assert host['n_images']==read(inputs/'manifest.json')['n_images']
        assert host['trainer']==r['signature']['adapter'] and host['engine']==r['signature']['run']
    print(name,'epochs',len(hist),'best',r['best_epoch'],'own',r['test'],'shared',r['shared_test'],flush=True)
    return dict(dataset=name,seed=seed,epochs=len(hist),best_epoch=r['best_epoch'],seconds=r['seconds'],
                val=r['val'],test=r['test'],shared_test=r['shared_test'],verified=True,
                metrics_sha256=sha(folder/'metrics.json'))


if __name__=='__main__':
    summary=[check(name) for name in ('mined','propagated','merged')
             if (ROOT/'wang'/name/'123'/'metrics.json').exists()]
    if not summary:
        raise SystemExit('No completed seed 123 runs yet')
    tmp=HOME/'metrics.tmp'
    tmp.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(HOME/'metrics.json')
