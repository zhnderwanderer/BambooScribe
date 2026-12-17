"""Deterministic, single-glyph preprocessing. No label, title or split enters the transform."""
import os,sys,csv,hashlib,io,json,time,zipfile,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
D=Path(__file__).resolve().parent
ROOT=D.parent
sys.path.insert(0,str(ROOT))
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,binary_dilation
from skimage.filters import threshold_otsu
from gpu4060.build import prepare
V=D/'views'
B=ROOT/'assets'/'bundle'
ORDER='AFBCDE'
PAPER=224
def sha(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def byte(x):return np.clip(np.rint(x),0,255).astype(np.uint8)
def light(x,m):
    # Mask-aware local additive background correction. Avoid halo pixels and padding.
    bg=(~binary_dilation(m,iterations=1)).astype('float32')
    den=gaussian_filter(bg,sigma=8.,mode='reflect')
    num=gaussian_filter(bg*x,sigma=8.,mode='reflect')
    local=np.divide(num,den,out=np.full_like(num,PAPER),where=den>1.e-3)
    return byte(x.astype('float32')-local+PAPER)
def box(x,m,fill):
    yy,xx=np.where(m)
    top,left,bottom,right=yy.min(),xx.min(),yy.max()+1,xx.max()+1
    side=int(np.ceil(max(bottom-top,right-left)/.80))
    r0=(top+bottom-side)//2;c0=(left+right-side)//2
    r1=r0+side;c1=c0+side
    assert r0<=top and c0<=left and r1>=bottom and c1>=right
    frame=np.full((side,side),fill,dtype='uint8')
    y0=max(0,r0);x0=max(0,c0)
    y1=min(x.shape[0],r1);x1=min(x.shape[1],c1)
    frame[y0-r0:y1-r0,x0-c0:x1-c0]=x[y0:y1,x0:x1]
    # Every original foreground sample must be copied, with exactly the chosen tone.
    assert np.array_equal(frame[yy-r0,xx-c0],x[yy,xx])
    return frame
def transform(x,arm):
    edge=np.r_[x[0],x[-1],x[:,0],x[:,-1]]
    bg=int(np.median(edge)); t=int(threshold_otsu(x))
    m=x<=t
    if not bg>t or not m.any() or m.all():raise ValueError((x.shape,bg,t))
    y=x
    if arm in ('C','F'):y=light(x,m)
    if arm in ('B','F'):
        y=np.where(m,y,np.uint8(PAPER))
        if arm=='B':assert np.array_equal(y[m],x[m])
        assert np.all(y[~m]==PAPER)
    if arm in ('D','F'):y=box(y,m,bg if arm=='D' else PAPER)
    if arm=='E':
        lo,hi=np.percentile(x[m],[5.,95.]); y=x.copy()
        if hi>lo:
            y[m]=byte(np.minimum(t,40.+(x[m].astype('float32')-lo)*(92./(hi-lo))))
        assert np.array_equal(y<=t,m) and np.array_equal(y[~m],x[~m])
    return y,t,m,bg
def one(task):
    name,raw,hash_,view=task
    assert hashlib.sha256(raw).hexdigest()==hash_
    with Image.open(io.BytesIO(raw)) as im:x=np.asarray(im.convert('L'))
    y,t,m,bg=transform(x,view)
    if view=='A':png=raw
    else:
        f=io.BytesIO()
        Image.fromarray(y).save(f,format='PNG',compress_level=1)
        png=f.getvalue()
    arr=prepare(png)
    assert arr.shape==(224,224) and arr.dtype==np.uint8 and np.ptp(arr)>0
    return name,png,arr,[name,x.shape[1],x.shape[0],y.shape[1],y.shape[0],bg,t,int(m.sum()),int(np.any(m[0]) or np.any(m[-1]) or np.any(m[:,0]) or np.any(m[:,-1]))]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--views',default=ORDER);ap.add_argument('--workers',type=int,default=5)
    args=ap.parse_args()
    V.mkdir(exist_ok=True,parents=True)
    lock=json.loads((ROOT/'gpu4060/checksums.json').read_text())
    for n in ['images.csv','glyphs.zip']:assert sha(B/n)==lock[n]
    rows=list(csv.DictReader(open(B/'images.csv',encoding='utf-8-sig')))
    assert len(rows)==15000 and len({r['image_id'] for r in rows})==len(rows)
    inputs=[]
    with zipfile.ZipFile(B/'glyphs.zip') as z:
        for r in rows:inputs.append((r['image_id'],z.read(r['image_id']+'.png'),r['sha256']))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for v in args.views:
            assert v in ORDER
            start=time.monotonic()
            target=V/(v+'.npy');mark=V/(v+'.ready')
            if mark.exists():
                assert mark.read_text().strip()==sha(target)
                meta=json.loads((V/(v+'.json')).read_text())
                assert meta['script']==sha(Path(__file__)) and sha(V/(v+'.zip'))==meta['native_zip']
                continue
            tmp=V/(v+'.tmp.npy')
            buf=np.lib.format.open_memmap(tmp,dtype=np.uint8,mode='w+',shape=(len(rows),224,224))
            audit=[]
            with zipfile.ZipFile(V/(v+'.tmp.zip'),'w',compression=zipfile.ZIP_STORED) as z:
                for i,(uid,png,arr,stats) in enumerate(ex.map(one,((u,r,h,v) for u,r,h in inputs),chunksize=40)):
                    assert uid==rows[i]['image_id']
                    z.writestr(zipfile.ZipInfo(uid+'.png'),png)
                    buf[i]=arr;audit.append(stats)
                    if (i+1)%3000==0:print(v,i+1,round(time.monotonic()-start,1),flush=True)
            assert len(audit)==15000
            buf.flush();del buf
            tmp.replace(target);(V/(v+'.tmp.zip')).replace(V/(v+'.zip'))
            with (V/(v+'.csv')).open('w',encoding='utf8',newline='') as f:
                w=csv.writer(f);w.writerow('image_id width height new_width new_height border otsu ink_pixels edge_touch'.split());w.writerows(audit)
            meta={'script':sha(Path(__file__)),'source':lock['glyphs.zip'],'npy':sha(target),'native_zip':sha(V/(v+'.zip')),'images':len(audit),'view':v}
            (V/(v+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
            temp=mark.with_suffix('.tmp.ready')
            temp.write_text(meta['npy'],encoding='ascii');temp.replace(mark)
            print('READY',v,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
