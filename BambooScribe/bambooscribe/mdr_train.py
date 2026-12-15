"""Train on the released train image labels, choose only on the released validation pairs."""
import argparse, json, time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from gpu4060.build import prepare
from .efe15k_features import load_images, read_pairs, CHECKS, SEEDS, checked
from .experiment import digest,write_json
from .efe_design import write_once
from .mdr_model import MDRApprox,angular_loss
from .model import validation_threshold,measure

CACHE=Path('artifacts/mdr15k')
OUT=Path('results/mdr15k')
SIZE=96
BATCH=192
EPOCHS=18
ARMS={'full':(True,True),'plain':(False,False)}

def load_pixels(df,indices):
    with ZipFile(checked('glyphs.zip')) as z:
        pixels=np.stack([np.asarray(Image.fromarray(prepare(z.read(uid+'.png'))).resize((SIZE,SIZE),Image.Resampling.BICUBIC))
                         for uid in df.image_id.iloc[indices]])
    return torch.from_numpy(pixels)

def as_input(pixels):
    return ((pixels.to(torch.float32)-170)/70)[:,None,:,:].contiguous(memory_format=torch.channels_last)

def augment(pixels,rng):
    # Random translations with replicated borders and light random erasing on 20% of images.
    x=as_input(pixels)
    dy,dx=rng.integers(0,9,size=2)
    x=F.pad(x,(4,4,4,4),mode='replicate')[:,:,dy:dy+SIZE,dx:dx+SIZE].contiguous(memory_format=torch.channels_last)
    top,left=rng.integers(0,SIZE-15,size=2)
    x[:len(x)//5,:,top:top+12,left:left+12]=.65
    return x

def pair_indices(ids,pairs):
    idx=np.full(max(ids)+1,-1)
    idx[ids]=np.arange(len(ids))
    a,b,y=pairs
    assert (idx[a]>=0).all() and (idx[b]>=0).all()
    return idx[a],idx[b],y

@torch.inference_mode()
def infer(net,pixels,flags):
    net.eval()
    reps=[]
    for batch in pixels.split(BATCH):
        z,cos,alpha,gates=net(as_input(batch),*flags)
        reps.append(torch.cat([z,F.softmax(cos*20,dim=1),alpha],dim=1).cpu().numpy())
    r=np.concatenate(reps)
    assert np.isfinite(r).all()
    return r[:,:128],r[:,128:-3],r[:,-3:]

def score(reps,pairs):
    a,b,_=pairs
    return {key:np.einsum('ij,ij->i',x[a].astype(float),x[b].astype(float))
            for x,key in zip(reps[:2],('cosine','posterior'))}

def train(arm,seed,device,train_images,train_y,valid_images,val_pairs):
    name=f'{arm}_{seed}'
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=MDRApprox().to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,foreach=False)
    balance=torch.tensor(np.bincount(train_y)**(-.5),dtype=torch.float32,device=device)
    labels=torch.tensor(train_y,dtype=torch.long,device=device)
    history=[];selected={}
    for epoch in range(1,EPOCHS+1):
        net.train()
        start=time.monotonic()
        lr=.002*(.05+.95*(1+np.cos(np.pi*(epoch-1)/EPOCHS))/2)
        opt.param_groups[0]['lr']=float(lr)
        order=rng.permutation(len(train_y))
        total=torch.zeros((),device=device)
        for ids in np.array_split(order,int(np.ceil(len(order)/BATCH))):
            ids=torch.as_tensor(ids,device=device)
            x=augment(train_images[ids],rng)
            opt.zero_grad(set_to_none=True)
            _,cos,_,_=net(x,*ARMS[arm])
            loss=angular_loss(cos,labels[ids],balance)
            loss.backward()
            opt.step()
            total+=loss.detach()*len(ids)
        values=score(infer(net,valid_images,ARMS[arm]),val_pairs)
        loss=total.item()/len(order)
        if not np.isfinite(loss):raise ValueError('nonfinite loss')
        val={}
        for method,s in values.items():
            y=val_pairs[2]
            val[method]=m=measure(y,s,validation_threshold(y,s))
            key=[m['accuracy'],m['auc']]
            if method not in selected or key>selected[method]['key']:
                path=CACHE/f'{name}_{method}.pt'
                torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},path)
                selected[method]=dict(epoch=epoch,key=key,threshold=m['threshold'],file=str(path),sha256=digest(path))
        history.append(dict(epoch=epoch,seconds=time.monotonic()-start,loss=loss,lr=lr,val=val))
        write_json(CACHE/f'{name}.json',history)
        print(name,epoch,'loss %.3f'%loss,'val',[(k,round(v['accuracy'],4),selected[k]['epoch']) for k,v in val.items()],
              '%.1fs'%history[-1]['seconds'],flush=True)
    write_once(OUT/f'{name}.json',dict(arm=arm,seed=seed,history=history,selected=selected,
              sources={str(p):digest(p) for p in [Path('bambooscribe/mdr_model.py'),Path('bambooscribe/mdr_train.py'),CHECKS]}))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='mps')
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    args=parser.parse_args()
    torch.set_num_threads(3)
    CACHE.mkdir(exist_ok=True,parents=True);OUT.mkdir(exist_ok=True,parents=True)
    df=load_images()
    tr,va=[np.flatnonzero(df.split==s) for s in ('train','val')]
    assert len(tr)==10528 and len(va)==2236
    _,labels=np.unique(df.scribe_id.to_numpy()[tr],return_inverse=True)
    assert labels.max()==10
    yv=pair_indices(va,read_pairs(df,'val')[0])
    write_once(OUT/'plan.json',dict(description='Cui et al. abstract-based approximation, not official MDR-Net',
            primary='cosine',secondary='posterior',seeds=SEEDS,epochs=EPOCHS,batch=BATCH,size=SIZE,
            validation='for each method and each seed maximize validation BA then AUC; first tie wins',
            arms=ARMS,torch=str(torch.__version__),device=args.device))
    print('Loading train and validation images',flush=True)
    train_images=load_pixels(df,tr).to(args.device)
    valid_images=load_pixels(df,va).to(args.device)
    for arm in args.arms:
        for seed in SEEDS:
            if not (OUT/f'{arm}_{seed}.json').exists():
                train(arm,seed,args.device,train_images,labels,valid_images,yv)

if __name__=='__main__':main()
