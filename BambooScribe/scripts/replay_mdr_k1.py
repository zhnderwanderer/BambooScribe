"""Replay returned K=1 weights with original validation thresholds. Run from BambooScribe."""
import argparse, hashlib, io, json, time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from mdr4060.data import SEEDS, manifests, pixels
from mdr4060.run import scores, MDRNet


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive')
    ap.add_argument('--bundle',type=Path, default=Path('artifacts/gpu-test/bundle'))
    ap.add_argument('--device',default='cpu')
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    rows, _, parts, pairs, _ = manifests(args.bundle)
    ids = np.r_[parts['val'],parts['test']]
    images = pixels(args.bundle,rows,ids)
    loc = np.full(len(rows), -1)
    loc[ids] = np.arange(len(ids))
    output = []
    with ZipFile(args.archive) as z:
        for seed in SEEDS:
            t = time.monotonic()
            info = json.loads(z.read(f'{seed}/metrics.json'))
            raw = z.read(f'{seed}/best.pt')
            assert hashlib.sha256(raw).hexdigest() == info['files']['best.pt']
            state = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            assert state['epoch']==info['best_epoch'] and state['cfg']==info['cfg']
            model = MDRNet()
            model.load_state_dict(state['model'],strict=True)
            model.to(device=device,memory_format=torch.channels_last)
            for split,(pid,a,b,y) in pairs.items():
                assert min(loc[a].min(),loc[b].min())>=0
                orig=pd.read_csv(z.open(f'{seed}/{split}.csv'),converters={'score':float,'posterior':float})
                assert orig.pair_id.tolist()==pid and np.array_equal(y,orig.label)
                res=scores(model,images,(pid,loc[a],loc[b],y),32,device)
                for key,col,pred in [('cosine','score','prediction'),('posterior','posterior','posterior_prediction')]:
                    threshold=info['val'][key]['threshold']
                    decision=res[key]>=threshold
                    row=dict(seed=seed,split=split,score=key,device=str(device),n=len(pid),
                             max_abs_error=float(np.max(np.abs(orig[col].values-res[key]))),
                             changed=int((decision!=orig[pred].values).sum()),accuracy=float((decision==y).mean()))
                    print(row,round(time.monotonic()-t,1),flush=True)
                    output.append(row)
            del model,raw,state
    pd.DataFrame(output).to_csv('reports/mdr_k1/replay.csv',index=False)


if __name__=='__main__':
    main()
