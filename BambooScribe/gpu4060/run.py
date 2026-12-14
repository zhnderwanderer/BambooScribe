"""Portable CHUBS pilot. One predeclared split, three paired seeds, no legacy data dependencies."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from PIL import Image, ImageOps
import torch
from bambooscribe.model import measure, validation_threshold
from bambooscribe.siamese_model import WangSiameseEncoder, contrastive_loss
from .profile import fit_scores

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/'bundle'
OUT=ROOT/'output'
SEEDS=(42,123,2026)
PILOT='CHUBS-15k v1 | manuscript-based candidate labels, NOT original Wang test set'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def read_csv(name):
    with (DATA/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def inputs():
    lock=json.loads((HERE/'checksums.json').read_text())
    for name,expected in lock.items():
        if sha(DATA/name)!=expected:
            raise ValueError(f'Damaged data: {name}. Download a fresh release.')
    rows=read_csv('images.csv')
    ids={r['image_id']:i for i,r in enumerate(rows)}
    split=np.array([r['split'] for r in rows])
    labels=np.array([r['scribe_id'] for r in rows])
    slips={}
    for r in rows:
        if slips.setdefault(r['slip_id'],r['split'])!=r['split']:
            raise ValueError('Slip shared across partitions')
    if len(ids)!=15000 or len(rows)!=len(ids) or len({r['sha256'] for r in rows})!=15000:
        raise ValueError('Bad image count or duplicate')
    parts={}
    for name,n in [('train',10528),('val',2236),('test',2236)]:
        parts[name]=np.flatnonzero(split==name)
        if len(parts[name])!=n or len(set(labels[parts[name]]))!=11:
            raise ValueError('Missing classes or wrong split')
    pairs={}
    for name in [f'train_{s}' for s in SEEDS]+['val','test']:
        key=name.split('_')[0]
        data=read_csv(name+'.csv')
        a,b,y=[np.asarray(q,dtype=np.int64) for q in zip(*[(ids[r['image_a']],ids[r['image_b']],int(r['label'])) for r in data])]
        if not (len(y)==dict(train=15000,val=1200,test=2400)[key] and y.sum()==len(y)//2 and
                np.all(split[a]==key) and np.all(split[b]==key) and np.all(a<b) and
                len(set(zip(a,b)))==len(a) and np.array_equal(labels[a]==labels[b],y)):
            raise ValueError('Invalid pairs: '+name)
        pairs[name]=(a,b,y)
    print(PILOT,'|',len(slips),'disjoint slip groups. Data checks passed.',flush=True)
    return rows,parts,pairs


def pixels(rows,indices,device):
    # Cache uint8 grayscale only (~718 MiB for the complete dataset).
    result=torch.empty((len(rows),224,224),dtype=torch.uint8,device=device)
    with ZipFile(DATA/'glyphs.zip') as z:
        for start in range(0,len(indices),256):
            chunk=indices[start:start+256]
            images=[]
            for i in chunk:
                r=rows[i]
                raw=z.read(r['image_id']+'.png')
                if hashlib.sha256(raw).hexdigest()!=r['sha256']:
                    raise ValueError('PNG mismatch for '+r['image_id'])
                with Image.open(io.BytesIO(raw)) as im:
                    g=im.convert('L')
                x=np.asarray(g)
                bg=int(np.median(np.r_[x[0],x[-1],x[:,0],x[:,-1]]))
                images.append(np.asarray(ImageOps.pad(g,(224,224),method=Image.Resampling.BICUBIC,color=bg)))
            result[torch.as_tensor(chunk,device=device)]=torch.from_numpy(np.stack(images)).to(device)
    return result


def batch(images,ids):
    x=images[torch.as_tensor(ids,device=images.device)].float().mul_(1/127.5).sub_(1)
    return x[:,None,:,:].expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)


def network(device):
    return WangSiameseEncoder().to(device=device,memory_format=torch.channels_last)


def step(net,opt,images,pairs,take,amp):
    a,b,y=pairs
    x=batch(images,np.r_[a[take],b[take]])
    target=torch.as_tensor(y[take],device=x.device,dtype=torch.float32)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=amp):
        output=net(x)
    left,right=output.float().chunk(2)
    loss=contrastive_loss(left,right,target,margin=.6)
    loss.backward()
    opt.step()
    return loss.detach()


@torch.inference_mode()
def scores(net,images,pairs,bs):
    net.eval()
    a,b,_=pairs
    ids,rev=np.unique(np.r_[a,b],return_inverse=True)
    z=np.concatenate([net(batch(images,ids[i:i+bs])).float().cpu().numpy() for i in range(0,len(ids),bs)])
    u,v=rev.reshape(2,-1)
    return -np.linalg.norm(z[u]-z[v],axis=1).astype('float64')


def save_model(path,content):
    tmp=path.with_suffix('.partial')
    torch.save(content,tmp)
    os.replace(tmp,path)


def train(dest,seed,images,pairs,bs,amp,signature):
    device=images.device
    torch.manual_seed(seed)
    net=network(device)
    opt=torch.optim.Adam(net.parameters(),lr=.001,foreach=False)
    resume=dest/'resume.pt'
    hist=[]
    best=None
    if resume.is_file():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        if signature!=state['signature']:
            raise ValueError('Use the same environment and batch size to resume.')
        hist,best=state['history'],state['best']
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        del state
        print('Resuming after epoch',len(hist),flush=True)
    train_pairs=pairs[f'train_{seed}']
    for epoch in range(len(hist)+1,13):
        if best and len(hist)>=5 and len(hist)-best['epoch']>=3:
            break
        net.train()
        t=time.monotonic()
        order=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(train_pairs[2]))
        loss_sum=torch.zeros((),device=device)
        for i in range(0,len(order),bs):
            take=order[i:i+bs]
            loss_sum+=step(net,opt,images,train_pairs,take,amp)*len(take)
            if i==0 or (i//bs+1)%100==0:
                print(f'Seed {seed} epoch {epoch}/12 step {i//bs+1}/{(len(order)+bs-1)//bs} loss {loss_sum.item()/(i+len(take)):.5f} elapsed {time.monotonic()-t:.1f}s',flush=True)
        loss=loss_sum.item()/len(order)
        if not np.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        val=scores(net,images,pairs['val'],bs*2)
        y=pairs['val'][2]
        threshold=validation_threshold(y,val)
        m=measure(y,val,threshold)
        hist.append(dict(epoch=epoch,loss=loss,val=m,seconds=time.monotonic()-t))
        key=[m['balanced_accuracy'],m['auc']]
        if best is None or key>best['key']:
            best=dict(epoch=epoch,key=key,threshold=threshold,weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
        save_model(resume,dict(model=net.state_dict(),optimizer=opt.state_dict(),best=best,history=hist,signature=signature))
        write(dest/'history.json',hist)
        print(f'Seed {seed} epoch {epoch} val BA={key[0]:.4f} best={best["epoch"]}',flush=True)
    net.load_state_dict(best['weights'])
    save_model(dest/'best.pt',dict(model=best['weights'],epoch=best['epoch']))
    val=scores(net,images,pairs['val'],bs*2)
    if validation_threshold(pairs['val'][2],val)!=best['threshold']:
        raise ValueError('Selected threshold changed during validation replay')
    return val,scores(net,images,pairs['test'],bs*2)


def report(dest,model,seed,values,pairs,signature):
    threshold=validation_threshold(pairs['val'][2],values[0])
    result=dict(model=model,seed=seed,signature=signature)
    for part,score in zip(('val','test'),values):
        truth=pairs[part][2]
        if not np.isfinite(score).all():
            raise ValueError('Nonfinite scores')
        result[part]=measure(truth,score,threshold)
        with (dest/(part+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f)
            w.writerow(['pair_id','label','score','prediction'])
            for r,s in zip(read_csv(part+'.csv'),score):
                w.writerow([r['pair_id'],r['label'],float(s),int(s>=threshold)])
    result['files']={p.name:sha(p) for p in dest.iterdir() if p.name in ('best.pt','history.json','test.csv','val.csv')}
    write(dest/'metrics.json',result)
    (dest/'resume.pt').unlink(missing_ok=True)
    return result


def features(rows):
    config,columns=json.loads((HERE/'selected.json').read_text())
    if (columns,config['bandwidth'],config['ridge'],config['exponent'])!=('01',0.,2.,1.):
        raise ValueError('Wrong style configuration')
    with np.load(DATA/'features.npz',allow_pickle=False) as data:
        if data['image_id'].tolist()!=[r['image_id'] for r in rows]:
            raise ValueError('Descriptor order differs from images')
        return [data[k] for k in config['names']]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['full','verify','smoke','svm','siamese'],default='full')
    ap.add_argument('--batch',type=int,choices=[8,16,32],default=32)
    args=ap.parse_args()
    torch.set_num_threads(3)
    rows,parts,pairs=inputs()
    if args.mode=='verify':
        pixels(rows,np.arange(len(rows)),'cpu')
        features(rows)
        print('All 15000 images and feature IDs verified.')
        return
    if args.mode=='smoke':
        ids=np.unique(np.r_[pairs['train_42'][0][:2],pairs['train_42'][1][:2],pairs['val'][0][:2],pairs['val'][1][:2]])
        imgs=pixels(rows,ids,'cpu')
        net=network('cpu')
        loss=step(net,torch.optim.Adam(net.parameters()),imgs,pairs['train_42'],np.arange(2),False)
        v=scores(net,imgs,tuple(x[:2] for x in pairs['val']),4)
        if not np.isfinite(v).all() or not torch.isfinite(loss):
            raise ValueError('Smoke test failed')
        print('CPU SMOKE ONLY. Training step and validation passed.')
        return
    methods=['siamese','svm'] if args.mode=='full' else [args.mode]
    if 'siamese' in methods and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check nvidia-smi, driver and CUDA-enabled torch. No CPU fallback.')
    results=[]
    for method in methods:
        neural=method=='siamese'
        amp=neural and torch.cuda.is_bf16_supported()
        signature=dict(data=sha(HERE/'checksums.json'),run=sha(Path(__file__)),seed_set=list(SEEDS),
                       config=sha(HERE/'selected.json'),profile=sha(HERE/'profile.py'),torch=str(torch.__version__),
                       engine=torch.cuda.get_device_name(0) if neural else 'CPU',bf16=amp,batch=args.batch if neural else None)
        print(method,signature['engine'],'BF16',amp,flush=True)
        imgs=blocks=None
        for seed in SEEDS:
            dest=OUT/f'{method}-{seed}'
            dest.mkdir(parents=True,exist_ok=True)
            record=dest/'metrics.json'
            if record.exists():
                r=json.loads(record.read_text())
                if r['signature']!=signature or any(sha(dest/k)!=v for k,v in r['files'].items()):
                    raise ValueError('Changed run or output. Restore the previous package or use a fresh folder.')
            else:
                print('Starting',method,seed,flush=True)
                if neural:
                    if imgs is None:
                        imgs=pixels(rows,np.arange(len(rows)),'cuda')
                    values=train(dest,seed,imgs,pairs,args.batch,amp,signature)
                else:
                    if blocks is None:
                        blocks=features(rows)
                    values=fit_scores(blocks,pairs[f'train_{seed}'],pairs['val'],pairs['test'],parts['train'])
                r=report(dest,method,seed,values,pairs,signature)
            results.append(r)
            print(method,seed,'test accuracy',r['test']['accuracy'],flush=True)
        del imgs,blocks
    summary={'dataset':PILOT,'mode':args.mode,'metrics':{}}
    for m in methods:
        summary['metrics'][m]={k:float(np.mean([r['test'][k] for r in results if r['model']==m])) for k in ('accuracy','balanced_accuracy','auc','f1','far','frr')}
    write(OUT/'summary.json',summary)
    name='BambooID-results.zip' if args.mode=='full' else f'BambooID-{args.mode}.zip'
    tmp=ROOT/(name+'.tmp')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=2) as z:
        z.write(OUT/'summary.json','summary.json')
        z.write(HERE/'checksums.json','checksums.json')
        for r in results:
            d=OUT/(r['model']+'-'+str(r['seed']))
            for filename in ['metrics.json',*r['files']]:
                z.write(d/filename,d.name+'/'+filename)
    tmp.replace(ROOT/name)
    print(json.dumps(summary,indent=2))
    print('DONE:',ROOT/name,flush=True)


if __name__=='__main__':
    main()
