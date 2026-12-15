"""Independent CPU replay of saved image-to-pair models on both fixed lists, no refits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bambooscribe.efe15k_features import load_images,read_pairs
from bambooscribe.experiment import digest
from bambooscribe.mdr_score import OUT, restore, ARMS, load_pixels, infer, pair_indices, score
from bambooscribe.model import measure

def replay(device='cpu'):
    meta=json.loads((OUT/'lock.json').read_text())
    for name,h in json.loads((OUT/'hashes.json').read_text()).items():
        assert digest(OUT/name)==h
    d=load_images()
    rows=[]
    for split,filename in [('val','validation'),('test','scores')]:
        use=np.flatnonzero(d.split==split)
        imgs=load_pixels(d,use).to(device)
        data=pd.read_parquet(OUT/(filename+'.parquet'))
        pairs,ids=read_pairs(d,split)
        assert np.array_equal(data.pair_id,ids) and np.array_equal(data.label,pairs[2])
        sub=pair_indices(use,pairs)
        for name,sel in meta['selections'].items():
            arm,method,seed=name.split('_')
            ref=data[name+('_original' if split=='test' else '')].values
            net=restore(sel,device)
            s=score(infer(net,imgs,ARMS[arm]),sub)[method]
            th=sel['threshold']
            diff=int(np.sum((ref>=th)!=(s>=th)))
            rows.append(dict(name=name,arm=arm,method=method,seed=int(seed),split=split,
                             device=device,max_error=float(abs(ref-s).max()),changed=diff,
                             **measure(sub[2],s,th)))
    tab=pd.DataFrame(rows)
    print(tab.groupby(['split','arm','method'])[['n','changed']].sum())
    dest=Path('reports/mdr15k')
    dest.mkdir(parents=True,exist_ok=True)
    tab.to_csv(dest/f'replay_{device}.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cpu',choices=['cpu','mps','cuda'])
    torch.set_num_threads(4)
    replay(p.parse_args().device)
