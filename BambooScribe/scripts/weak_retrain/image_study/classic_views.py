"""Apply the repository classic descriptors to native PNGs, and hinge to exact 224-px masks."""
from pathlib import Path
import os,sys,io,csv,time,json,hashlib,types,zipfile,argparse
from concurrent.futures import ProcessPoolExecutor
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[var]='1'
D=Path(__file__).resolve().parent
ROOT=D.parent
sys.path.insert(0,str(ROOT))
import numpy as np
from bambooscribe.features import classic_features
from bambooscribe.ink_style import contour_features
from gpu4060.build import binary
from render_views import sha,V,B,ORDER
# The sole adapter is Path -> identity so Image.open can consume an in-memory PNG file.
classic=types.FunctionType(classic_features.__code__,{**classic_features.__globals__,'Path':lambda x:x})
C=D/'classic'
def setup():
    global maps,archives
    maps={};archives={}
def process(t):
    v,i,uid=t
    if v not in maps:
        maps[v]=np.load(V/(v+'.npy'),mmap_mode='r')
        archives[v]=zipfile.ZipFile(V/(v+'.zip'))
    raw=archives[v].read(uid+'.png')
    desc=classic(io.BytesIO(raw))
    mask=binary(maps[v][i])
    assert 0<mask.sum()<mask.size
    desc['i_hinge']=contour_features(mask).astype('float32')
    bound=int(mask[0].sum()+mask[-1].sum()+mask[:,0].sum()+mask[:,-1].sum())
    yy,xx=np.where(mask)
    return desc,(uid,int(mask.sum()),bound,int(yy.min()),int(yy.max()),int(xx.min()),int(xx.max()))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--views',default=ORDER);ap.add_argument('--workers',type=int,default=5)
    args=ap.parse_args()
    C.mkdir(exist_ok=True,parents=True)
    names=[row['image_id'] for row in csv.DictReader(open(B/'images.csv',encoding='utf-8-sig'))]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup) as ex:
        for v in args.views:
            while not (V/(v+'.ready')).is_file():time.sleep(2)
            cfg=json.loads((V/(v+'.json')).read_text())
            assert sha(V/(v+'.zip'))==cfg['native_zip'] and sha(V/(v+'.npy'))==cfg['npy']
            dest=C/(v+'.npz')
            if dest.exists():
                meta=json.loads((C/(v+'.json')).read_text())
                assert meta['sha256']==sha(dest) and meta['source']==cfg and meta['program']==sha(Path(__file__))
                continue
            start=time.monotonic()
            out={};stats=[]
            for i,(desc,info) in enumerate(ex.map(process,((v,i,uid) for i,uid in enumerate(names)),chunksize=24)):
                if not out:out={k:np.empty((len(names),len(x)),dtype='float32') for k,x in desc.items()}
                for k,x in desc.items():out[k][i]=x
                stats.append(info)
                if (i+1)%2500==0:print(v,i+1,round(time.monotonic()-start,1),flush=True)
            assert len(stats)==15000 and all(np.isfinite(x).all() for x in out.values())
            if v=='A':
                with np.load(ROOT/'legacy_holdout/classic.npz') as z:
                    assert z['image_id'].tolist()==names
                    for k in ['shape','hog','lbp','background']:assert np.array_equal(out[k],z[k]),k
                with np.load(ROOT/'prep/hinge.npz') as z:
                    table={name:i for i,name in enumerate(names)}
                    loc=[table[x] for x in z['image_id']]
                    assert np.array_equal(out['i_hinge'][loc],z['i_hinge'])
                print('A identical to local classic/hinge reference',flush=True)
            with (C/(v+'.csv')).open('w',encoding='utf8',newline='') as f:
                w=csv.writer(f);w.writerow('image_id ink border_ink y0 y1 x0 x1'.split());w.writerows(stats)
            p=C/(v+'.tmp.npz')
            np.savez(p,image_id=np.asarray(names),**out)
            (C/(v+'.json')).write_text(json.dumps({'source':cfg,'sha256':sha(p),'program':sha(Path(__file__))},indent=2),encoding='utf8')
            p.replace(dest)
            print('DONE',v,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
