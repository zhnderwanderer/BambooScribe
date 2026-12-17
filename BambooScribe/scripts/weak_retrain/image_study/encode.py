"""Extract the nine published DINOv2 features on supplied uint8 glyph views.

From the experiment root run .venv/Scripts/python.exe -B -u image_study/encode.py
Inputs live in views/. Wait for a matching SHA256 in the .ready sidecar.
"""
import argparse
import concurrent.futures
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
import zipfile
from importlib.metadata import version

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BUNDLE=ROOT/'assets'/'bundle'
OUTPUT=HERE/'dino'
VIEWS='AFBCDE'
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='2'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                  HF_HOME=str(HERE/'download'/'hf_cache'),PYTHONDONTWRITEBYTECODE='1')
import numpy as np
import torch
from torch.nn.functional import layer_norm
from gpu4060 import build
from bambooscribe import frozen


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def save(path,obj):
    temp=path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def log(*args):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),*args,flush=True)


def data():
    checks=read(ROOT/'gpu4060'/'checksums.json')
    sources={k:sha(BUNDLE/k) for k in ('images.csv','glyphs.zip','features.npz')}
    if any(v!=checks[k] for k,v in sources.items()):
        raise ValueError('Original publication checksum mismatch')
    with (BUNDLE/'images.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    ids=np.array([r['image_id'] for r in rows])
    names=read(ROOT/'gpu4060'/'selected.json')[0]['names']
    keys=[k for k in names if k!='i_hinge']
    if len(rows)!=15000 or len(set(ids))!=15000 or set(keys)!={
            'o_avg3','o_std3','o_avg6','o_std6','o_cls6','o_cls9','o_avg9','b_avg6','b_avg9'}:
        raise ValueError('Unexpected published sample count or keys')
    indices=np.linspace(0,len(ids)-1,32,dtype=np.int64)
    with np.load(BUNDLE/'features.npz',allow_pickle=False) as pack:
        if not np.array_equal(pack['image_id'],ids) or list(pack.files)!=['image_id',*names]:
            raise ValueError('Publication ordering or schema changed')
        reference={k:pack[k][indices] for k in keys}
    raw=[]
    with zipfile.ZipFile(BUNDLE/'glyphs.zip') as archive:
        for i in indices:
            png=archive.read(ids[i]+'.png')
            if hashlib.sha256(png).hexdigest()!=rows[i]['sha256']:
                raise ValueError(f'Changed glyph {ids[i]}')
            raw.append(build.prepare(png))
    return ids,keys,indices,np.stack(raw),reference,sources


def masks(images):
    return np.stack([build.binary(x) for x in images])


def reference_features(model,gray,ink,keys):
    """Original publisher computation, including all twelve transformer layers."""
    out={}
    for prefix,pixels in [('o',gray.astype('f')/255),('b',(~ink).astype('f'))]:
        array=np.ascontiguousarray(((pixels[:,:,:,None]-frozen.MEAN)/frozen.STD).transpose(0,3,1,2))
        states=model(torch.from_numpy(array).cuda(),output_hidden_states=True).hidden_states
        if len(states)!=13:
            raise ValueError('Unexpected number of hidden states')
        for depth in (3,6,9):
            t=layer_norm(states[depth],(384,))
            patch=t[:,1:]
            avg=patch.mean(1)
            for key,v in [('avg',avg),('std',((patch-avg[:,None]).square().mean(1)+1e-8).sqrt()),('cls',t[:,0])]:
                k=f'{prefix}_{key}{depth}'
                if k in keys:
                    out[k]=v.cpu().numpy()
        del states
    return out


def first_nine(model,gray,ink,keys,lut):
    """Keep the pretrained positional interpolation and blocks 1..9 unchanged."""
    out={}
    for prefix,pixels in [('o',gray),('b',np.where(ink,np.uint8(0),np.uint8(255)))]:
        x=lut[torch.from_numpy(pixels).cuda().long()].permute(0,3,1,2).contiguous()
        t=model.embeddings(x)
        for i,layer in enumerate(model.encoder.layer,1):
            t=layer(t)
            if i in (3,6,9) and (prefix=='o' or i>=6):
                u=layer_norm(t,(384,))
                patch=u[:,1:]
                avg=patch.mean(1)
                out[f'{prefix}_avg{i}']=avg
                if prefix=='o' and i in (3,6):
                    out[f'o_std{i}']=((patch-avg[:,None]).square().mean(1)+1e-8).sqrt()
                if prefix=='o' and i in (6,9):
                    out[f'o_cls{i}']=u[:,0]
            if i==9:
                break
    if set(out)!=set(keys):
        raise RuntimeError('Feature schema mismatch')
    blocks=torch.stack([out[k] for k in keys]).cpu().numpy()
    return dict(zip(keys,blocks,strict=True))


def compare(current,reference):
    report={}
    for k,x in current.items():
        a=x.astype(np.float64)
        b=reference[k].astype(np.float64)
        delta=np.abs(a-b)
        cosine=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
        report[k]=dict(max_abs=float(delta.max()),mean_abs=float(delta.mean()),
                       mean_cosine=float(cosine.mean()),min_cosine=float(cosine.min()))
    return report


def calibration(model,lut,sample,reference,keys,ids,indices,signature):
    ink=masks(sample)
    direct=reference_features(model,sample,ink,keys)
    quick=first_nine(model,sample,ink,keys,lut)
    pub=compare(quick,reference)
    full=compare(quick,direct)
    report=dict(signature=signature,ids=ids[indices].tolist(),published=pub,full_model=full,
                pixels_sha256=hashlib.sha256(sample.tobytes()).hexdigest(),
                mask_sha256=hashlib.sha256(ink.tobytes()).hexdigest())
    for name,table in [('published',pub),('full12',full)]:
        for k,r in table.items():
            log(name,k,*(f'{key}={val:.10g}' for key,val in r.items()))
    report['passed']=(all(s['max_abs']<.01 and s['mean_abs']<2e-4 and s['min_cosine']>.99999 for s in pub.values())
                      and all(s['max_abs']<1e-5 for s in full.values()))
    save(OUTPUT/'calibration.json',report)
    if not report['passed']:
        raise RuntimeError('Reference mismatch: see dino/calibration.json before processing data')
    log('Calibration passed',len(sample),'glyphs',len(keys),'features')


def wait(view):
    items=HERE/'views'
    src=items/(view+'.npy')
    ready=items/(view+'.ready')
    if not ready.exists():
        log('Waiting for',ready)
    while not ready.exists() or not re.fullmatch('[0-9a-f]{64}',ready.read_text('utf-8-sig').strip().lower()):
        time.sleep(2)
    expected=ready.read_text('utf-8-sig').strip().lower()
    if not src.is_file() or sha(src)!=expected:
        raise ValueError(f'{view}: image data do not match readiness marker')
    return src,expected


def verify(file,ids,keys):
    with np.load(file,allow_pickle=False) as z:
        if z.files!=['image_id',*keys] or not np.array_equal(z['image_id'],ids):
            raise ValueError(f'{file}: bad keys or IDs')
        for k in keys:
            x=z[k]
            if x.shape!=(len(ids),384) or x.dtype!=np.float32 or not np.isfinite(x).all():
                raise ValueError(f'{file}: invalid {k}')


def run_view(view,ids,keys,model,lut,signature):
    src,expected=wait(view)
    target=OUTPUT/(view+'.npz')
    side=OUTPUT/(view+'.json')
    if target.exists():
        info=read(side)
        if (info['signature']!=signature or info['input_sha256']!=expected
                or info['output_sha256']!=sha(target)):
            raise RuntimeError(f'{view} existing output incompatible')
        verify(target,ids,keys)
        log('Verified existing',target)
        return
    images=np.load(src,allow_pickle=False,mmap_mode='r')
    if images.shape!=(len(ids),224,224) or images.dtype!=np.uint8:
        raise ValueError('Expected [15000,224,224] uint8')
    batch=signature['batch']
    blocks={k:np.empty((len(ids),384),np.float32) for k in keys}
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    log(view,'start',expected)
    def load(start):
        x=images[start:start+batch].copy()
        return x,masks(x)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pending=pool.submit(load,0)
        for i in range(0,len(ids),batch):
            gray,ink=pending.result()
            end=i+len(gray)
            if end<len(ids):
                pending=pool.submit(load,end)
            result=first_nine(model,gray,ink,keys,lut)
            for k,values in result.items():
                blocks[k][i:end]=values
            if i==0 or (i//batch+1)%12==0 or end==len(ids):
                used=time.perf_counter()-start
                log(view,f'{end}/{len(ids)}',f'{end/used:.1f} glyphs/s',f'ETA {(len(ids)-end)*used/end:.1f}s',
                    f'peak CUDA {torch.cuda.max_memory_allocated()//2**20} MiB')
    if sha(src)!=expected:
        raise RuntimeError('View changed during feature computation')
    tmp=target.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:
        np.savez(f,image_id=ids,**blocks)
    verify(tmp,ids,keys)
    info=dict(view=view,signature=signature,input_sha256=expected,output_sha256=sha(tmp),
              calibration_sha256=sha(OUTPUT/'calibration.json'),seconds=time.perf_counter()-start,
              shape=[len(ids),384],torch_peak_bytes=torch.cuda.max_memory_allocated())
    save(side,info)
    tmp.replace(target)
    log('Complete',view,'sha256',info['output_sha256'],'seconds',round(info['seconds'],2))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--views',nargs='+',default=list(VIEWS),choices=list(VIEWS))
    p.add_argument('--batch',type=int,default=96)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    if args.batch<1 or not torch.cuda.is_available():
        raise RuntimeError('Positive batch and CUDA required')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUTPUT.mkdir(exist_ok=True)
    ids,keys,indices,sample,ref,sources=data()
    for rel,_,digest in frozen.WEIGHTS['dinov2']:
        if sha(ROOT/'prep'/rel)!=digest:
            raise ValueError('Missing or invalid checkpoint')
        sources[rel]=digest
    model=frozen.encoder('dinov2',ROOT/'prep').float().cuda().eval()
    lut=torch.from_numpy((np.arange(256,dtype='f')[:,None]/255-frozen.MEAN)/frozen.STD).cuda()
    sig=dict(revision=frozen.HUB_REVISION,weights_and_data=sources,keys=keys,batch=args.batch,
             dtypes='float32, no autocast or TF32',gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
             cudnn=torch.backends.cudnn.version(),python=platform.python_version(),
             attn=str(model.config._attn_implementation),
             packages={k:version(k) for k in ('torch','torchvision','transformers','safetensors',
                                               'Pillow','scikit-image','numpy')},
             sources={k:sha(Path(file)) for k,file in {'script':__file__,'build':build.__file__,
                        'frozen':frozen.__file__,'dinov2':inspect.getfile(model.__class__)}.items()})
    log('Starting',sig)
    calibration(model,lut,sample,ref,keys,ids,indices,sig)
    if not args.check_only:
        for view in args.views:
            run_view(view,ids,keys,model,lut,sig)
    log('DONE',args.views,'check_only',args.check_only)


if __name__=='__main__':
    main()
