"""Generate label-blind test-only interventions in the grayscale branch. Fit nothing."""
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
from scipy.ndimage import gaussian_filter
from gpu4060.build import binary,prepare
from .arc_views import KEYS,ROOT
from .efe15k_features import checked,load_images

def modify(x,kind):
    mask=binary(x)
    if kind=='median':
        paper=np.median(x[~mask])
    elif kind=='smooth':
        # Normalized convolution excludes ink. Blur paper at 5 px sigma on 224 px canvas.
        w=(~mask).astype('f')
        paper=gaussian_filter(w*x,5)/np.maximum(gaussian_filter(w,5),1e-6)
    else:raise ValueError(kind)
    return np.where(mask,x,paper).round().clip(0,255).astype('uint8')

def generate(device):
    import torch
    from .frozen import MEAN,STD,encoder
    torch.set_num_threads(2)
    df=load_images()
    ids=df.image_id[df.split=='test'].to_numpy(str)
    net=encoder('dinov2',Path('artifacts/checkpoints')).to(device)
    with ZipFile(checked('glyphs.zip')) as z,torch.inference_mode():
        for kind in ('smooth','median'):
            blocks={k:[] for k in KEYS}
            for i in range(0,len(ids),32):
                pixels=np.stack([modify(prepare(z.read(uid+'.png')),kind) for uid in ids[i:i+32]])
                batch=np.ascontiguousarray(((pixels.astype('f')[:,:,:,None]/255-MEAN)/STD).transpose(0,3,1,2))
                states=net(torch.from_numpy(batch).to(device),output_hidden_states=True).hidden_states
                for depth in (3,6,9):
                    t=torch.nn.functional.layer_norm(states[depth],(384,))
                    patch=t[:,1:];avg=patch.mean(1)
                    for key,x in [('avg',avg),('std',((patch-avg[:,None]).square().mean(1)+1e-8).sqrt()),('cls',t[:,0])]:
                        k=key+str(depth)
                        if k in blocks:blocks[k].append(x.cpu().numpy())
                if i%640==0:print(kind,i,flush=True)
            arrays={k:np.concatenate(v) for k,v in blocks.items()}
            assert all(v.shape==(len(ids),384) and np.isfinite(v).all() for v in arrays.values())
            np.savez(ROOT/(kind+'.npz'),image_id=ids,**arrays)
if __name__=='__main__':generate(sys.argv[1] if len(sys.argv)>1 else 'mps')
