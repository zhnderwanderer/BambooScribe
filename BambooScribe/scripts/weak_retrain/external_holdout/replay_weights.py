"""Re-infer both external branches from the archived best weights and original images.
Run in a fresh process per model, from the experiment root. Does not alter model archives.
"""
import sys,csv,os,argparse,time
from pathlib import Path
from protocol import read,sha,load,D,H,SEEDS,FOLDS
for k in ('OMP','MKL','OPENBLAS','NUMEXPR'):os.environ[k+'_NUM_THREADS']='2'
import numpy as np
import torch

def go(model,seeds,device):
    start=time.monotonic()
    sys.path.insert(0,str(D/model))
    import train as t
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if device.type=='cuda':assert torch.cuda.is_available()
    dest=D/'eval'/('full' if len(seeds)==3 else 'common_'+'_'.join(map(str,seeds)))
    dest.mkdir(exist_ok=True,parents=True)
    records=[]
    for f in FOLDS:
        if model=='mdr':
            lock=t.validate_source()
            data=t.inputs(f,lock)
            images,_,_,pairs,names=data
            valtest={}
            for part in ('val','test'):
                valtest[part]=t.compact(images,np.unique(np.r_[pairs[part][1],pairs[part][2]]),pairs[part])
        else:
            images,pairs,manifests,inputs=t.inputs(f,seeds[0])
            ids=np.unique(np.concatenate([x for part in ('val','test') for x in pairs[part][:2]]))
            cache=t.pixels(images,device,ids)
        for s in seeds:
            d=D/model/f/str(s)
            meta=load(d/'summary.json')
            assert meta['seed']==s and meta['fold']==f
            for fn,key in meta['files'].items():assert sha(d/fn)==key
            if model=='mdr':
                t.audit(d,f,s,data,lock)
                net=t.core.MDRNet(classes=len(names))
            else:
                images,pairs,manifests,inputs=t.inputs(f,s)
                t.readback(d,images,pairs,manifests,inputs,meta)
                net=t.repo.network('cpu')
            state=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
            assert state['epoch']==meta['epoch']
            net.load_state_dict(state['model'],strict=True)
            net.to(device=device,memory_format=torch.channels_last)
            net.eval()
            threshold=meta['threshold']
            for part in ('val','test'):
                pred=read(d/(part+'.csv'));src=read(H/f/(part+'.csv'))
                assert len(src)==len(pred) and all(all(arch[k]==v for k,v in ref.items()) for ref,arch in zip(src,pred))
                orig=np.array([float(r['score']) for r in pred])
                expected=np.array([int(r['prediction']) for r in pred])
                assert np.array_equal(orig>=threshold,expected)
                if model=='mdr':
                    raw,local=valtest[part]
                    actual=t.m.scores(net,raw,local,t.MICRO,device)['cosine']
                else:
                    _,_,actual=t.extract(net,cache,pairs[part])
                delta=np.abs(actual-orig)
                assert np.isfinite(delta).all()
                changed=np.flatnonzero((actual>=threshold)!=expected)
                records.append(dict(model=model,fold=f,seed=s,epoch=meta['epoch'],split=part,n=len(pred),
                   max_abs=float(delta.max()),mean_abs=float(delta.mean()),changed=len(changed),device=str(device),
                   weight_sha256=meta['files']['best.pt'],score_sha256=meta['files'][part+'.csv'],
                   changed_pairs='|'.join(src[i]['pair_id'] for i in changed)))
                print(model,f,s,part,'max',delta.max(),'flips',len(changed),round(time.monotonic()-start,1),flush=True)
            del state,net
        if model=='mdr':del raw,valtest
        else:del cache
    path=dest/(model+'_weight_replay.csv')
    with path.open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    print('Total',sum(r['n'] for r in records),'max',max(r['max_abs'] for r in records),'decisions changed',sum(r['changed'] for r in records))
    if device.type=='cuda':
        assert max(r['max_abs'] for r in records)<1.e-4 and sum(r['changed'] for r in records if r['split']=='test')==0
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=['wang','mdr'])
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--first',action='store_true')
    args=parser.parse_args()
    go(args.model,SEEDS[:1] if args.first else SEEDS,torch.device(args.device))
