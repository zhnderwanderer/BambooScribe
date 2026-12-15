"""Generate label-free matched DINOv2 views for CHUBS-15k. No model fitting here."""
import argparse
from pathlib import Path
from time import monotonic
from zipfile import ZipFile
import numpy as np
from scipy.ndimage import maximum_filter
from gpu4060.build import prepare, binary
from .efe15k_features import checked,load_images

ROOT=Path('artifacts/arc15k')
KEYS=('avg3','avg6','avg9','std3','std6','cls6','cls9')

def view(x,kind,idx):
    mask=binary(x)
    if kind=='flat':
        # Preserve segmented strokes exactly, replace all other pixels with constant gray.
        return np.where(mask,x,np.uint8(224))
    if kind=='binary':
        return (~mask).astype('uint8')*255
    if kind=='paper':
        # Sample small background tiles with replacement. Never show the ink silhouette.
        # Exclude uniform padding by rejecting constant patches where possible.
        rng=np.random.default_rng(2001+idx)
        safe=~maximum_filter(mask,size=5)
        for size in (16,8,4,2,1):
            patches=x.reshape(224//size,size,224//size,size).transpose(0,2,1,3)
            valid=safe.reshape(224//size,size,224//size,size).all(axis=(1,3))
            if size>1:valid &= np.ptp(patches,axis=(2,3))>0
            if valid.sum()>=16:
                tiles=patches[valid]
                n=224//size
                return tiles[rng.integers(len(tiles),size=(n,n))].transpose(0,2,1,3).reshape(224,224)
        return np.full_like(x,224)
    raise ValueError(kind)

def compute(kinds,device):
    import torch
    from .frozen import encoder, MEAN, STD
    torch.set_num_threads(2)
    net=encoder('dinov2',Path('artifacts/checkpoints')).to(device)
    ids=load_images().image_id.to_numpy(str)
    ROOT.mkdir(exist_ok=True,parents=True)
    with ZipFile(checked('glyphs.zip')) as z,torch.inference_mode():
        for kind in kinds:
            path=ROOT/(kind+'.npz')
            if path.exists():continue
            start=monotonic()
            blocks={k:[] for k in KEYS}
            for i in range(0,len(ids),32):
                pix=np.stack([view(prepare(z.read(uid+'.png')),kind,i+j) for j,uid in enumerate(ids[i:i+32])])
                batch=np.ascontiguousarray(((pix.astype('f')[:,:,:,None]/255-MEAN)/STD).transpose(0,3,1,2))
                states=net(torch.from_numpy(batch).to(device),output_hidden_states=True).hidden_states
                for depth in (3,6,9):
                    t=torch.nn.functional.layer_norm(states[depth],(384,))
                    patch=t[:,1:]; avg=patch.mean(1)
                    for key,x in [('avg',avg),('std',((patch-avg[:,None]).square().mean(1)+1e-8).sqrt()),('cls',t[:,0])]:
                        k=key+str(depth)
                        if k in blocks:blocks[k].append(x.cpu().numpy())
                if i%1024==0: print(kind,i,round(monotonic()-start,1),flush=True)
            arrays={k:np.concatenate(v) for k,v in blocks.items()}
            assert all(v.shape==(len(ids),384) and np.isfinite(v).all() for v in arrays.values())
            np.savez(ROOT/'tmp.npz',image_id=ids,**arrays)
            (ROOT/'tmp.npz').replace(path)
            print(kind,'done',round(monotonic()-start,1),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='mps')
    parser.add_argument('views',nargs='*',default=['flat','paper','binary'])
    args=parser.parse_args()
    compute(args.views,args.device)
