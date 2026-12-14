"""Maintainer-only checks for reference parity, checkpoint round trip and CPU smoke."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import torch
from bambooscribe.style_model import StyleProfile
from gpu4060.profile import profiles, compare
from gpu4060.run import train


def main():
    cfg,_=json.loads(Path('gpu4060/selected.json').read_text())
    rng=np.random.default_rng(79)
    for d in (1,8):
        x={k:rng.normal(size=(50,d)).astype('f') for k in cfg['names']}
        a,b,y=np.arange(0,40,2),np.arange(1,41,2),np.ones(20,int)
        expected=StyleProfile(cfg).fit({k:v[:40] for k,v in x.items()},(a,b,y)).features(x,a,b)[:,:2]
        z=profiles(list(x.values()),np.arange(50)<40,(a,b,y),np.arange(50))
        np.testing.assert_allclose(expected,compare(z,a,b),atol=1e-5)
    torch.set_num_threads(3)
    torch.manual_seed(42)
    with TemporaryDirectory() as tmp:
        images=torch.randint(0,256,(12,224,224),dtype=torch.uint8)
        pairs={k:(np.array([0,2])+i,np.array([1,3])+i,np.array([1,0]))
               for k,i in [('train_42',0),('val',4),('test',8)]}
        first=train(Path(tmp),42,images,pairs,2,False,{'check':True})
        second=train(Path(tmp),42,images,pairs,2,False,{'check':True})
        np.testing.assert_array_equal(first,second)
    print('Reference parity and checkpoint reload passed.')


if __name__=='__main__':
    main()
