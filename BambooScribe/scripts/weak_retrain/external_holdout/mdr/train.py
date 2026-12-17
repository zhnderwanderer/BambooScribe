"""MDR-Net K=1 on the original 15k group holdouts, using the existing trainer.

Run one job from the experiment root:
.venv/Scripts/python.exe -B -u external_holdout/mdr/train.py --fold A --seed 42
Repeat the command to resume. Use --mode audit for CPU result checks,
--mode replay --device cuda for replay, or --mode smoke for a CPU-only test.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
SOURCE=ROOT/'mdr'
FOLDS=ROOT/'legacy_holdout'
BUNDLE=ROOT/'assets'/'bundle'
sys.dont_write_bytecode=True
sys.path.insert(0,str(SOURCE))
os.environ['PYTHONDONTWRITEBYTECODE']='1'

import numpy as np
import torch
import torchvision
import retrain as core
from retrain import m,sha,csv_rows,pixels

PIN=HERE/'inputs.json'
MICRO=64
EPOCHS=100
HEADERS=('pair_id','image_a','image_b','label','score','prediction')
EXCLUDE={
    'A':{'Bao Xun','Bie Gua','Huang Men'},
    'B':{'Feng Xu Zhi Ming','Liang Chen','Ming Xun','Yin Zhi'},
    'C':{'Cheng Wu','Chu Ju','Guan Zhong','Shi Fa'},
}


def require(condition,description):
    if not condition:
        raise RuntimeError(description)


def validate_source():
    locked=m.read(PIN)
    files=[SOURCE/'retrain.py',*(SOURCE/'mdr4060'/f for f in ('run.py','network.py','data.py')),
           *(SOURCE/'bambooscribe'/f for f in ('model.py','metric_learning.py'))]
    require(locked['code']=={p.name:sha(p) for p in files},'Changed original trainer or model')
    require(locked['repo']==core.SOURCE and core.BATCH==MICRO and core.EPOCHS==EPOCHS,'Wrong training recipe')
    require(all(sha(BUNDLE/k)==v for k,v in locked['bundle'].items()),'Changed public CHUBS source')
    return locked


def training_pairs(path,groups):
    # These pairs are checked for protocol alignment only. The ArcFace optimizer
    # receives one shuffled traversal over the retained training images per epoch.
    table=csv_rows(path)
    pairs=set()
    pos=0
    for row in table:
        a,b=row['image_a'],row['image_b']
        label=int(row['label'])
        require(a<b and a in groups and b in groups and label==int(groups[a]==groups[b]),
                f'Invalid or held-out training pair in {path.name}')
        pairs.add((a,b))
        pos+=label
    require(len(table)==len(pairs)==len({r['pair_id'] for r in table})==15000 and pos==7500,
            f'Unbalanced or duplicated {path}')


def inputs(fold,locked):
    folder=FOLDS/fold
    hashes=locked['folds'][fold]
    require(all(sha(folder/k)==v for k,v in hashes.items()),f'{fold} input files changed')
    spec=m.read(folder/'config.json')
    excluded=EXCLUDE[fold]
    require(sorted(excluded)==spec['heldout'] and hashes['test.csv']==locked['bundle']['test.csv']
            and hashes['val.csv']==spec['sha256']['val.csv'],'Wrong test panel or excluded groups')
    rows,labels,parts,pairs,names=core.manifests(folder)
    original=csv_rows(BUNDLE/'images.csv')
    require(len(original)==15000 and rows==[r for r in original
            if r['split']=='test' or r['scribe_id'] not in excluded], 'Fold is not the requested subset')
    require((len(parts['train']),len(parts['val']),len(parts['test']),len(names))==
            (spec['n_train'],spec['n_validation'],2236,spec['n_train_groups']), 'Split size mismatch')
    groups={rows[i]['image_id']:rows[i]['scribe_id'] for i in parts['train']}
    require(set(names)==set(groups.values())=={rows[i]['scribe_id'] for i in parts['val']}
            and not excluded.intersection(names) and len(names)==11-len(excluded),
            'Train and validation candidate groups disagree')
    require(not {r['article'] for r in rows if r['scribe_id'] in excluded}.intersection(
        rows[i]['article'] for i in parts['train']), 'Held-out article in training')
    require(len(set(r['sha256'] for r in rows))==len(rows),'Repeated PNG')
    for seed in core.SEEDS:
        training_pairs(folder/f'train_{seed}.csv',groups)
    for split,n in [('val',1200),('test',2400)]:
        y=pairs[split][3]
        require(len(y)==n and y.sum()==n//2,f'{split} panel mismatch')
    # Drop every validation and test target, even if its group appears in training.
    y=torch.full_like(labels,-1)
    y[parts['train']]=labels[parts['train']]
    require(set(y[parts['train']].tolist())==set(range(len(names))),'Non-contiguous train targets')
    return rows,y,parts,pairs,names


def compact(rows,index,pair):
    """Keep the original row order and remap pair endpoints into the selected rows."""
    require(np.all(np.diff(index)>0),'Expected increasing source order')
    back=np.full(len(rows),-1,dtype=np.int64)
    back[index]=np.arange(len(index))
    pid,a,b,y=pair
    left,right=back[a],back[b]
    require(left.min()>=0 and right.min()>=0,'Missing evaluation endpoints')
    return pixels(BUNDLE,rows,index),(pid,left,right,y)


def fit_bank(data):
    rows,y,parts,pairs,names=data
    index=np.sort(np.r_[parts['train'],parts['val']])
    require(not np.intersect1d(index,parts['test']).size,'Test image requested for training')
    raw,val=compact(rows,index,pairs['val'])
    targets=y[index]
    tr=np.flatnonzero(targets.numpy()>=0)
    require(np.array_equal(index[tr],parts['train']) and torch.all(targets[val[1]]==-1)
            and torch.all(targets[val[2]]==-1),'Training or validation indices inconsistent')
    return raw,targets,tr,val


def plan(fold,seed,data,locked):
    rows,_,parts,_,names=data
    return dict(dataset='legacy_holdout_'+fold,fold=fold,seed=seed,writers=names,
                k=1,batch=64,micro=64,epochs=100,schedule_epochs=100,
                margin=core.MARGIN,scale=core.SCALE,primary='cosine',precision=str(torch.bfloat16),
                torch=str(torch.__version__),torchvision=str(torchvision.__version__),cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0),cudnn=torch.backends.cudnn.version(),
                split_sizes={s:len(v) for s,v in parts.items()},repo=locked['repo'],
                source_sha256=sha(Path(__file__)),inputs_sha256=sha(PIN),manifests=locked['folds'][fold],
                code=locked['code'],bundle=locked['bundle'],
                training_unit='one traversal over train images per epoch, no training pairs',
                validation_threshold='bambooscribe.model.validation_threshold with score >= threshold')


def predictions(path,table,scores,threshold):
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(HEADERS)
        for row,s in zip(table,scores,strict=True):
            w.writerow([*(row[k] for k in HEADERS[:4]),repr(float(s)),int(s>=threshold)])
    tmp.replace(path)


def read_predictions(path,expected,threshold):
    rows=csv_rows(path)
    require(len(rows)==len(expected) and tuple(rows[0])==HEADERS
            and all(r[k]==ref[k] for r,ref in zip(rows,expected) for k in HEADERS[:4]),
            f'Misaligned {path}')
    scores=np.array([float(r['score']) for r in rows])
    pred=np.array([int(r['prediction']) for r in rows])
    require(np.all(np.isfinite(scores)) and np.max(np.abs(scores))<=1.00001
            and np.array_equal(scores>=threshold,pred),f'Invalid predictions in {path}')
    return scores,pred


def score(model,rows,pair,device):
    used=np.unique(np.r_[pair[1],pair[2]])
    raw,local=compact(rows,used,pair)
    return m.scores(model,raw,local,MICRO,device)['cosine']


def epoch_winner(history):
    return max(history,key=lambda h:(h['val']['balanced_accuracy'],h['val']['auc']))


def tie_note(y,s):
    # Diagnostic only. The stored decision threshold always comes from the repository.
    order=np.argsort(-s,kind='stable')
    ends=np.r_[s[order][1:]!=s[order][:-1],True]
    tp=np.cumsum(y[order])[ends]
    fp=np.cumsum(1-y[order])[ends]
    num=np.r_[0,tp*(len(y)-int(y.sum()))-fp*int(y.sum())]
    cuts=np.r_[np.nextafter(s.max(),np.inf),s[order][ends]]
    return dict(integer_tie_count=int((num==num.max()).sum()),
                integer_highest_cutoff=float(cuts[num.argmax()]),applied='repository float64 Youden J')


def audit(out,fold,seed,data,locked):
    rows,_,parts,pairs,names=data
    info=m.read(out/'summary.json')
    cfg=m.read(out/'plan.json')
    th=info['threshold']
    require(cfg['fold']==info['fold']==fold and cfg['seed']==info['seed']==seed
            and cfg['writers']==names and cfg['micro']==64 and cfg['k']==1 and cfg['epochs']==100
            and cfg['source_sha256']==sha(Path(__file__)) and cfg['inputs_sha256']==sha(PIN)
            and cfg['manifests']==locked['folds'][fold] and cfg['code']==locked['code'],
            'Training plan changed')
    require(set(info['files'])=={'best.pt','plan.json','history.json','selection.json','val.csv','test.csv'}
            and all(sha(out/k)==v for k,v in info['files'].items()),'Output fingerprints differ')
    hist=m.read(out/'history.json')
    best=epoch_winner(hist)
    require([row['epoch'] for row in hist]==list(range(1,EPOCHS+1)) and best['epoch']==info['epoch']
            and best['val']['threshold']==th,'Wrong epoch or threshold')
    require(m.read(out/'selection.json')==dict(epoch=best['epoch'],threshold=th,score='cosine'),
            'Wrong selection file')
    for split in ('val','test'):
        t=csv_rows(FOLDS/fold/(split+'.csv'))
        s,_=read_predictions(out/(split+'.csv'),t,th)
        labels=pairs[split][3]
        require(m.measure(labels,s,th)==info[split],f'Wrong {split} metrics')
        if split=='val':
            require(m.validation_threshold(labels,s)==th and info[split]==best['val'],
                    'Validation score replay mismatch')
    print('AUDIT OK',fold,seed,'epoch',best['epoch'],'threshold',th,'test',info['test'],flush=True)
    return info


def replay(out,fold,seed,data,locked,device):
    info=audit(out,fold,seed,data,locked)
    rows,_,_,pairs,names=data
    saved=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    require(saved['cfg']==m.read(out/'plan.json') and saved['epoch']==info['epoch'],'Checkpoint mismatch')
    model=core.MDRNet(classes=len(names))
    model.load_state_dict(saved['model'],strict=True)
    model.to(device=device,memory_format=torch.channels_last)
    report=dict(fold=fold,seed=seed,device=str(device),threshold=info['threshold'],
                summary_sha256=sha(out/'summary.json'),splits={})
    for split in ('val','test'):
        original=csv_rows(FOLDS/fold/(split+'.csv'))
        prior,answers=read_predictions(out/(split+'.csv'),original,info['threshold'])
        fresh=score(model,rows,pairs[split],device)
        change=np.flatnonzero((fresh>=info['threshold'])!=answers)
        err=np.abs(fresh-prior)
        report['splits'][split]=dict(max_abs=float(err.max()),mean_abs=float(err.mean()),
                                     changed=len(change),pair_ids=[original[i]['pair_id'] for i in change])
    report['passed']=all(x['max_abs']<=(1e-4 if device.type=='cuda' else .01)
                         and x['mean_abs']<=(1e-4 if device.type=='cuda' else .002)
                         for x in report['splits'].values())
    m.write(out/('replay_'+device.type+'.json'),report)
    print('REPLAY',report,flush=True)
    require(report['passed'],'Replay outside numerical tolerance')


def train(out,fold,seed,data,locked,every):
    if (out/'summary.json').exists():
        audit(out,fold,seed,data,locked)
        return
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA with BF16 required')
    dev=torch.device('cuda:0')
    cfg=plan(fold,seed,data,locked)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'plan.json').exists():
        require(cfg==m.read(out/'plan.json'),'Configuration changed, refusing to resume')
    else:
        m.write(out/'plan.json',cfg)
    print('Training',fold,seed,cfg['gpu'],cfg['precision'],'micro',MICRO,'resume',(out/'resume.pt').exists(),flush=True)
    start=time.monotonic()
    rows,_,_,pairs,names=data
    raw,y,tr,val=fit_bank(data)
    torch.cuda.reset_peak_memory_stats()
    net,best,hist=core.train(out,cfg,raw,y,tr,val,dev,torch.bfloat16,EPOCHS,every)
    require(len(hist)==100 and best['epoch']==epoch_winner(hist)['epoch'],'Bad epoch selection')
    m.write(out/'history.json',hist)
    m.save(out/'best.pt',dict(model=best['model'],epoch=best['epoch'],cfg=cfg))
    vs=m.scores(net,raw,val,MICRO,dev)['cosine']
    th=m.validation_threshold(val[3],vs)
    val_metrics=m.measure(val[3],vs,th)
    require(val_metrics==epoch_winner(hist)['val'],'Best validation replay changed')
    m.write(out/'selection.json',dict(epoch=best['epoch'],threshold=th,score='cosine'))
    del raw,y,tr,val
    # First access to any test pixels is after epoch and threshold are locked.
    ts=score(net,rows,pairs['test'],dev)
    for split,s in [('val',vs),('test',ts)]:
        predictions(out/(split+'.csv'),csv_rows(FOLDS/fold/(split+'.csv')),s,th)
    files={f:sha(out/f) for f in ('best.pt','plan.json','history.json','selection.json','val.csv','test.csv')}
    info=dict(model='MDR-Net K=1',fold=fold,seed=seed,epoch=best['epoch'],epochs=len(hist),threshold=th,
              score='cosine',rule='score >= threshold',train_groups=names,excluded=sorted(EXCLUDE[fold]),
              val=val_metrics,test=m.measure(pairs['test'][3],ts,th),files=files,
              threshold_diagnostic=tie_note(pairs['val'][3],vs),
              epoch_seconds=sum(h['seconds'] for h in hist),invocation_seconds=time.monotonic()-start,
              peak_allocated_bytes=torch.cuda.max_memory_allocated())
    m.write(out/'summary.json',info)
    audit(out,fold,seed,data,locked)


def smoke(fold,seed,data):
    rows,y,parts,pairs,names=data
    for epoch in range(1,101):
        order=core.order_for(parts['train'],seed,epoch,MICRO)
        require(np.array_equal(np.sort(np.concatenate(order)),parts['train'])
                and all(1<len(v)<=MICRO for v in order),'Bad K=1 train order')
    device=torch.device('cpu')
    net,opt,scaler=core.make_model(seed,len(names),device,None)
    batch=order[0][:4]
    x=pixels(BUNDLE,rows,batch)
    loss=m.update(net,opt,scaler,x,y[batch],MICRO,device,None)
    require(torch.isfinite(loss).item() and net.centers.shape==(len(names),512),'Bad loss or centers')
    pid,a,b,target=pairs['val']
    take=np.array([np.flatnonzero(target==v)[0] for v in (0,1)])
    mini=([pid[i] for i in take],a[take],b[take],target[take])
    s=score(net,rows,mini,device)
    th=m.validation_threshold(mini[3],s)
    require(np.isfinite(th) and np.isfinite(s).all(),'Nonfinite validation scores')
    print('CPU SMOKE OK',fold,seed,'loss',loss.item(),'mini val threshold',th,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fold',choices=list(EXCLUDE),required=True)
    p.add_argument('--seed',type=int,choices=core.SEEDS,required=True)
    p.add_argument('--mode',choices=['train','smoke','verify','audit','replay'],default='train')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda',help='Replay only')
    p.add_argument('--checkpoint-every',type=int,default=5)
    args=p.parse_args()
    require(1<=args.checkpoint_every<=100,'Bad checkpoint interval')
    torch.set_num_threads(4 if args.mode=='train' else 2)
    locked=validate_source()
    data=inputs(args.fold,locked)
    dest=HERE/args.fold/str(args.seed)
    if args.mode=='verify':
        raw,targets,tr,val=fit_bank(data)
        require(np.array_equal(np.sort(np.unique(targets[tr].numpy())),np.arange(len(data[-1]))),
                'Bad training labels')
        print('VERIFIED',args.fold,args.seed,len(raw),'train and validation PNGs',flush=True)
    elif args.mode=='smoke':
        smoke(args.fold,args.seed,data)
    elif args.mode=='replay':
        replay(dest,args.fold,args.seed,data,locked,torch.device(args.device))
    elif args.mode=='audit':
        audit(dest,args.fold,args.seed,data,locked)
    else:
        train(dest,args.fold,args.seed,data,locked,args.checkpoint_every)


if __name__=='__main__':
    main()
