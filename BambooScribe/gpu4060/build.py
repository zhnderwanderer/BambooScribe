"""Publisher side only. Run from BambooScribe after downloading the pinned CHUBS glyphs.zip."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo
import hashlib, io, json, random, sys
from collections import Counter
from PIL import Image, ImageOps
import numpy as np
import pandas as pd
from bambooscribe.split import controlled_pairs
from bambooscribe.experiment import digest
from bambooscribe.ink_style import contour_features
from skimage.filters import threshold_otsu

HERE = Path(__file__).parent
SEEDS = [42, 123, 2026]
TARGET = Path('bundle')
def prepare(raw):
    with Image.open(io.BytesIO(raw)) as im:
        g = im.convert("L")
    x = np.asarray(g)
    paper = int(np.median(np.r_[x[0], x[-1], x[:,0], x[:,-1]]))
    return np.array(ImageOps.pad(g,(224,224),method=Image.Resampling.BICUBIC,color=paper))

def binary(x):
    cutoff = threshold_otsu(x)
    return x <= cutoff if np.median(np.r_[x[0],x[-1],x[:,0],x[:,-1]])>cutoff else x>cutoff

def build(folder, dest):
    dest.mkdir(parents=True, exist_ok=True)
    assert digest(folder/'glyphs.zip') == '2933e7e61f0fd0710acecb7e38388cedced21135b53b5b0ccf917ec6157e0a0b'
    df=pd.read_csv(HERE/'pool.csv',keep_default_na=False)
    quotas=pd.read_csv(HERE/'plan_15000.csv').set_index('group').quota_15000
    pool=df[df.stress_ok & df.slip.str.fullmatch(r'[0-9]+')].sort_values('locator')
    rng=random.Random(4060)
    entries=[]
    seen=set()
    with ZipFile(folder/'glyphs.zip') as orig, ZipFile(dest/'glyphs.zip','w') as pack:
        for name,count in quotas.items():
            rows=pool[pool.proposed_group==name].to_dict('records')
            rng.shuffle(rows)
            chosen=[]
            for r in rows:
                buf=orig.read(r['zip_path'])
                g=prepare(buf)
                key=hashlib.sha256(g.tobytes()).digest()
                if key in seen: continue
                seen.add(key)
                uid=r['locator']
                pack.writestr(ZipInfo(uid+'.png'),buf)
                chosen.append(dict(image_id=uid,scribe_id=name,article=r['code'],slip_id=r['code']+'-'+r['slip'],
                                   original_path=r['zip_path'],sha256=hashlib.sha256(buf).hexdigest()))
                if len(chosen)==count: break
            assert len(chosen)==count
            slips=sorted(set(r['slip_id'] for r in chosen))
            rng.shuffle(slips)
            size=max(1,round(len(slips)*0.15))
            assert len(slips)>size*2
            # Select by counts only, never by model performance. Keep glyph and slip shares close.
            levels=Counter(x['slip_id'] for x in chosen)
            def imbalance(order):
                return sum((sum(levels[k] for k in order[i:i+size])-count*.15)**2 for i in [0,size])
            local=random.Random(811+int(count))
            slips=min((local.sample(slips,len(slips)) for _ in range(256)),key=imbalance)
            for r in chosen:
                i=slips.index(r['slip_id'])
                r['split']='test' if i<size else 'val' if i<2*size else 'train'
            entries.extend(chosen)
    table=pd.DataFrame(entries).sort_values('image_id')
    assert table.image_id.is_unique and table.sha256.is_unique and len(table)==15000
    table.to_csv(dest/'images.csv',index=False)
    print(pd.crosstab(table.scribe_id,table.split),flush=True)
    specs=[('train_'+str(s),'train',15000,s) for s in SEEDS]+[('val','val',1200,271),('test','test',2400,811)]
    for key,split,n,seed in specs:
        pairs=controlled_pairs(table[table.split==split],n,seed)
        assert len(pairs)==n
        pairs.to_csv(dest/(key+'.csv'),index=False)

def features(dest,device):
    import torch
    from bambooscribe.frozen import encoder, MEAN, STD
    net=encoder("dinov2",Path("artifacts/checkpoints")).to(device)
    ids=pd.read_csv(dest/'images.csv').image_id.tolist()
    names=json.loads(Path("results/style_search/protocol.json").read_text())["models"]["selected_svm"][0]["names"]
    blocks={k:[] for k in names}
    torch.set_num_threads(3)
    with ZipFile(dest/'glyphs.zip') as z,torch.inference_mode():
        for i in range(0,len(ids),32):
            if i%640==0:print('Frozen features',i,flush=True)
            original=np.stack([prepare(z.read(uid+'.png')) for uid in ids[i:i+32]])
            masks=np.stack([binary(g) for g in original])
            blocks['i_hinge'].append(np.array([contour_features(x) for x in masks],dtype='f'))
            for prefix,pixels in [('o',original.astype('f')/255),('b',(~masks).astype('f'))]:
                batch=np.ascontiguousarray(((pixels[:,:,:,None]-MEAN)/STD).transpose(0,3,1,2))
                states=net(torch.from_numpy(batch).to(device),output_hidden_states=True).hidden_states
                for depth in (3,6,9):
                    t=torch.nn.functional.layer_norm(states[depth],(384,))
                    patch=t[:,1:]
                    avg=patch.mean(1)
                    for key,x in [('avg',avg),('std',((patch-avg[:,None]).square().mean(1)+1e-8).sqrt()),('cls',t[:,0])]:
                        k=f'{prefix}_{key}{depth}'
                        if k in blocks: blocks[k].append(x.cpu().numpy())
    arrays={k:np.concatenate(v) for k,v in blocks.items()}
    assert all(np.isfinite(a).all() and len(a)==len(ids) for a in arrays.values())
    np.savez(dest/'features.npz',image_id=np.asarray(ids),**arrays)

if __name__=='__main__':
    build(Path('data/raw/chubs_pilot'), TARGET)
    features(TARGET,sys.argv[1] if len(sys.argv)>1 else 'mps')
