"""Lock validation-only choices for all seeds, replay weights, then evaluate fixed pairs."""
from pathlib import Path
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
import torch

from gpu4060.build import prepare, binary
from .arc_intervene import modify
from .efe15k_features import checked, load_images, read_pairs, SEEDS
from .efe_design import write_once
from .experiment import digest
from .mdr_model import MDRApprox
from .mdr_train import (OUT, SIZE, ARMS, BATCH, EPOCHS, load_pixels, pair_indices,
                        score, infer, as_input)
from .model import measure, validation_threshold

METHODS=('cosine','posterior')
VIEWS=('original','smooth','median','flat')

def lock():
    plan=OUT/'plan.json'
    conf=json.loads(plan.read_text())
    assert conf['seeds']==list(SEEDS) and conf['epochs']==EPOCHS
    selections={}
    files={str(p):digest(p) for p in (plan,Path(__file__).relative_to(Path.cwd()))}
    for arm in ARMS:
        for seed in SEEDS:
            file=OUT/f'{arm}_{seed}.json'
            meta=json.loads(file.read_text())
            files[str(file)]=digest(file)
            assert meta['arm']==arm and meta['seed']==seed
            assert len(meta['history'])==EPOCHS
            for name,h in meta['sources'].items():
                assert digest(name)==h
                files[name]=h
            for method in METHODS:
                sel=meta['selected'][method]
                best=max(meta['history'],key=lambda row:(row['val'][method]['accuracy'],row['val'][method]['auc']))
                assert sel['epoch']==best['epoch']
                assert sel['threshold']==best['val'][method]['threshold']
                assert digest(sel['file'])==sel['sha256']
                selections[f'{arm}_{method}_{seed}']=sel
    write_once(OUT/'lock.json',dict(plan=conf,files=files,selections=selections,views=VIEWS))
    print('locked',len(selections),'checkpoints',flush=True)

def views(df,ids):
    sets={v:[] for v in VIEWS}
    with ZipFile(checked('glyphs.zip')) as z:
        for uid in df.image_id.iloc[ids]:
            img=prepare(z.read(uid+'.png'))
            mask=binary(img)
            variants={'original':img,'smooth':modify(img,'smooth'),'median':modify(img,'median'),
                      'flat':np.where(mask,img,np.uint8(224))}
            for name,x in variants.items():
                assert np.array_equal(x[mask],img[mask])
                sets[name].append(np.asarray(Image.fromarray(x).resize((SIZE,SIZE),Image.Resampling.BICUBIC)))
    return {key:torch.from_numpy(np.stack(v)) for key,v in sets.items()}

def restore(sel,device):
    assert digest(sel['file'])==sel['sha256']
    model=MDRApprox().to(device,memory_format=torch.channels_last)
    model.load_state_dict(torch.load(sel['file'],map_location='cpu',weights_only=True))
    return model.eval()

@torch.inference_mode()
def gate_activity(model,pixels):
    count=[]
    for part in pixels.split(BATCH):
        gates=model(as_input(part))[3]
        count.append(torch.stack([(g==0).float().mean(1) for g in gates],dim=1).cpu().numpy())
    return np.concatenate(count)

def run():
    meta=json.loads((OUT/'lock.json').read_text())
    assert all(digest(f)==h for f,h in meta['files'].items())
    device=meta['plan']['device']
    d=load_images()
    va=np.flatnonzero(d.split=='val')
    pixels=load_pixels(d,va).to(device)
    valid,vid=read_pairs(d,'val')
    pairs=pair_indices(va,valid)
    validation={'pair_id':vid,'label':pairs[2]}
    for name,sel in meta['selections'].items():
        arm,method,_=name.split('_')
        net=restore(sel,device)
        scores=score(infer(net,pixels,ARMS[arm]),pairs)[method]
        assert abs(validation_threshold(pairs[2],scores)-sel['threshold'])<1e-6
        check=measure(pairs[2],scores,sel['threshold'])
        assert np.allclose([check['accuracy'],check['auc']],sel['key'])
        validation[name]=scores
    pd.DataFrame(validation).to_parquet(OUT/'validation.parquet',index=False)
    print('validation reproduced',flush=True)
    del pixels
    te=np.flatnonzero(d.split=='test')
    test,pid=read_pairs(d,'test')
    t=pair_indices(te,test)
    y=t[2]
    images={k:v.to(device) for k,v in views(d,te).items()}
    data=dict(pair_id=pid,label=y,image_a=d.image_id.values[test[0]],image_b=d.image_id.values[test[1]])
    route_rows=[];metrics=[]
    for name,sel in meta['selections'].items():
        arm,method,s=name.split('_')
        model=restore(sel,device)
        cache={}
        for view in VIEWS:
            emb=infer(model,images[view],ARMS[arm])
            values=score(emb,t)[method]
            if view=='original':cache['original']=values
            th=sel['threshold']
            data[name+'_'+view]=values
            metrics.append(dict(arm=arm,method=method,seed=int(s),epoch=sel['epoch'],view=view,
                                validation=sel['key'][0],changed=int(np.sum((values>=th)!=(cache['original']>=th))),
                                **measure(y,values,th)))
            if arm=='full' and method=='cosine':
                alpha=emb[2]
                assert np.allclose(alpha.sum(1),1)
                stats=pd.DataFrame(alpha,columns=['fine','middle','coarse'])
                stats['view']=view
                stats['seed']=int(s)
                stats['image_id']=d.image_id.values[te]
                if view=='original':
                    stats[['fine_zero','middle_zero','coarse_zero']]=gate_activity(model,images[view])
                route_rows.append(stats)
        print('scored',name,flush=True)
    pd.DataFrame(data).to_parquet(OUT/'scores.parquet',index=False)
    pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
    pd.concat(route_rows,ignore_index=True).to_parquet(OUT/'routes.parquet',index=False)
    write_once(OUT/'hashes.json',{f:digest(OUT/f) for f in
                ('validation.parquet','scores.parquet','routes.parquet','metrics.csv','lock.json')})

if __name__=='__main__':
    torch.set_num_threads(3)
    lock()
    run()
