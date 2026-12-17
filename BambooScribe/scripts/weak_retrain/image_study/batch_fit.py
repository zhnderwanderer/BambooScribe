"""Combine verified caches and run all three writer splits concurrently."""
import subprocess,sys,time,os,datetime,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
R=D.parent;os.chdir(R)
L=D/'logs'
L.mkdir(exist_ok=True)
def log(*args): print(datetime.datetime.now().isoformat(timespec='seconds'),*args,flush=True)
def sha(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def combine(v):
    a,b=[D/z/(v+'.npz') for z in ['dino','classic']]
    dest=D/'features'/(v+'.npz');meta=dest.with_suffix('.json')
    while not (a.exists() and b.exists()):
        if any('Traceback (most recent call last)' in f.read_text(errors='replace') for pat in ['classic.err','render.err'] for f in L.glob(pat)):
            raise RuntimeError('Input generation error')
        time.sleep(3)
    ia,ib=[json.loads(p.with_suffix('.json').read_text(encoding='utf-8-sig')) for p in [a,b]]
    assert ia['output_sha256']==sha(a) and ib['sha256']==sha(b)
    assert ia['input_sha256']==ib['source']['npy']
    if dest.exists():
        h=json.loads(meta.read_text())
        assert h['dino']==sha(a) and h['classic']==sha(b) and h['output']==sha(dest)
        return
    data={}
    for p in [a,b]:
        with np.load(p,allow_pickle=False) as z:
            for k in z.files:
                if k in data:
                    assert k=='image_id' and np.array_equal(z[k],data[k])
                else:data[k]=z[k]
    assert len(data)==15 and all(len(x)==15000 for x in data.values())
    tmp=dest.with_suffix('.tmp.npz')
    np.savez(tmp,**data)
    meta.write_text(json.dumps({'dino':sha(a),'classic':sha(b),'output':sha(tmp)},indent=2),encoding='utf8')
    tmp.replace(dest)
    log('assembled',v)
def call(name,cmd):
    with (L/(name+'.log')).open('ab') as f,(L/(name+'.err')).open('ab') as e:
        p=subprocess.run([sys.executable,'-u','-B',*cmd],cwd=R,stdout=f,stderr=e)
    log('exit',name,p.returncode)
    if p.returncode:raise RuntimeError(name)
def train(v,k):
    call('train_'+v+k,['image_study/fit_fusion.py','--view',v,'--fold',k,'--threads','3'])
def main():
    with ThreadPoolExecutor(3) as pool:
        for v in 'AFBCDE':
            log('waiting for',v)
            combine(v)
            log('start',v)
            jobs=[pool.submit(train,v,k) for k in 'ABC']
            for t in jobs:t.result()
            if v!='E':call('metrics_'+v,['image_study/evaluate.py'])
            log('complete',v)
    call('final_metrics',['image_study/evaluate.py','--require-all','--replay'])
    log('ALL VERIFIED')
if __name__=='__main__':main()
