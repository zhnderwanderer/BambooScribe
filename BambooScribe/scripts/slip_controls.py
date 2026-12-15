"""Generate extra CHUBS controls without training on any scribe labels."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from bambooscribe.frozen import MEAN, STD, encoder
from bambooscribe.arc_views import view
from gpu4060.build import prepare

STORE = Path('artifacts/slip_study')
ARCHIVE = Path('data/raw/chubs_pilot/glyphs.zip')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='mps')
    ap.add_argument('--codes',nargs='+',default=['08D','09A','02A'])
    args = ap.parse_args()
    device = args.device
    STORE.mkdir(exist_ok=True, parents=True)
    with ARCHIVE.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='2933e7e61f0fd0710acecb7e38388cedced21135b53b5b0ccf917ec6157e0a0b'
    torch.set_num_threads(3)
    net = encoder('dinov2', Path('artifacts/checkpoints')).to(device).eval()
    with ZipFile(ARCHIVE) as z, torch.inference_mode():
        for code in args.codes:
            paths = sorted([p for p in z.namelist() if p.split('/')[-1].startswith('清華簡_'+code+'-')
                            and p.split('_')[-2].isdigit()])
            df = pd.DataFrame(dict(original_path=paths, article=code,
                                   image_id=[Path(p).stem.split('_')[-1] for p in paths],
                                   slip_id=[code+'-'+p.split('_')[-2] for p in paths]))
            print(code,len(df),df.image_id.nunique(),flush=True)
            df.to_csv(STORE/f'{code}.csv',index=False)
            for mode in ['binary','paper','flat']:
                dest=STORE/f'{code}_{mode}.npz'
                if dest.exists(): continue
                blocks=[]
                for i in range(0,len(df),48):
                    x=np.stack([view(prepare(z.read(p)),mode,i+j) for j,p in enumerate(paths[i:i+48])])
                    x=((x.astype('f')[:,:,:,None]/255-MEAN)/STD).transpose(0,3,1,2)
                    states=net(torch.from_numpy(x).to(device),output_hidden_states=True).hidden_states
                    blocks.append(torch.stack([torch.nn.functional.layer_norm(states[k],(384,))[:,1:].mean(1)
                                               for k in (6,9)],dim=1).cpu().numpy())
                np.savez(dest,x=np.concatenate(blocks),image_id=df.image_id.to_numpy(str))
                print(dest,flush=True)


if __name__=='__main__':
    main()
