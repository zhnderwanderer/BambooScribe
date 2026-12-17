"""Exploratory G arm. Keep native ink + adjacent pixels unchanged. Attenuate distant background."""
from pathlib import Path
import os,sys,hashlib,zipfile,csv,io,json,time,shutil
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
for n in ('OMP','OPENBLAS','MKL','NUMEXPR'):os.environ[n+'_NUM_THREADS']='1'
D=Path(__file__).resolve().parent
os.chdir(D.parent)
sys.path.insert(0,str(D.parent))
from render_views import B,V,sha,transform,byte,prepare,Image,np
from scipy.ndimage import distance_transform_edt
def process(item):
    uid,raw,h=item
    assert hashlib.sha256(raw).hexdigest()==h
    with Image.open(io.BytesIO(raw)) as im:x=np.asarray(im.convert('L'))
    _,t,m,bg=transform(x,'A')
    dist=distance_transform_edt(~m)
    z=np.clip((dist-1.5)/3.5,0,1)
    alpha=.85*z*z*(3-2*z)
    y=byte(x*(1-alpha)+224.*alpha)
    assert np.array_equal(y[dist<=1.5],x[dist<=1.5])
    assert np.array_equal(y<=t,m)
    f=io.BytesIO()
    Image.fromarray(y).save(f,format='PNG',compress_level=1)
    png=f.getvalue()
    a=prepare(png)
    return uid,png,a,[uid,x.shape[1],x.shape[0],x.shape[1],x.shape[0],bg,t,int(m.sum()),int(np.any(m[0]) or np.any(m[-1]) or np.any(m[:,0]) or np.any(m[:,-1]))]
def render():
    V.mkdir(exist_ok=True)
    target=V/'G.npy'
    mark=V/'G.ready'
    lock=json.loads((D.parent/'gpu4060/checksums.json').read_text())
    for n in ['images.csv','glyphs.zip']:assert sha(B/n)==lock[n]
    if mark.exists():
        m=json.loads((V/'G.json').read_text())
        assert mark.read_text()==m['npy']==sha(target) and m['script']==sha(Path(__file__)) and m['native_zip']==sha(V/'G.zip')
        return
    rows=list(csv.DictReader(open(B/'images.csv',encoding='utf-8-sig')))
    with zipfile.ZipFile(B/'glyphs.zip') as z:
        tasks=[(r['image_id'],z.read(r['image_id']+'.png'),r['sha256']) for r in rows]
    tmp=V/'G.tmp.npy'
    a=np.lib.format.open_memmap(tmp,dtype=np.uint8,mode='w+',shape=(len(rows),224,224))
    audit=[]
    with ProcessPoolExecutor(4) as pool,zipfile.ZipFile(V/'G.tmp.zip','w',compression=zipfile.ZIP_STORED) as arc:
        for i,(uid,png,g,stats) in enumerate(pool.map(process,tasks,chunksize=24)):
            assert uid==rows[i]['image_id'] and g.shape==(224,224) and np.ptp(g)>0
            arc.writestr(zipfile.ZipInfo(uid+'.png'),png)
            a[i]=g;audit.append(stats)
            if (i+1)%3000==0:print('Rendered',i+1,flush=True)
    a.flush();del a
    assert len(audit)==15000
    tmp.replace(target);(V/'G.tmp.zip').replace(V/'G.zip')
    with (V/'G.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow('image_id width height new_width new_height border otsu ink_pixels edge_touch'.split());w.writerows(audit)
    m={'script':sha(Path(__file__)),'source':lock['glyphs.zip'],'npy':sha(target),'native_zip':sha(V/'G.zip'),'images':len(audit),'view':'G'}
    (V/'G.json').write_text(json.dumps(m,indent=2))
    mark.write_text(m['npy'],encoding='ascii')
def encode():
    import encode as enc
    enc.OUTPUT=D/'soft'/'dino'
    enc.OUTPUT.mkdir(exist_ok=True,parents=True)
    enc.VIEWS='G'
    sys.argv=['encode.py','--views','G','--batch','96']
    enc.main()
    if (D/'dino/A.json').is_file():
        assert json.loads((D/'dino/A.json').read_text())['signature']==json.loads((enc.OUTPUT/'G.json').read_text())['signature']
    (D/'dino').mkdir(exist_ok=True)
    for n in ['G.json','G.npz']:
        src=enc.OUTPUT/n; dest=D/'dino'/n
        if dest.exists():assert sha(src)==sha(dest)
        else:shutil.copyfile(src,dest)
def train(fold):
    import fit_fusion as ff
    assert fold in ff.FOLDS and __debug__ and tuple(ff.arc.SEEDS)==ff.SEEDS
    ff.torch.set_num_threads(3);ff.torch.set_num_interop_threads(1)
    ff.pa.set_cpu_count(3);ff.pa.set_io_thread_count(1)
    with ff.threadpool_limits(limits=3):ff.fit('G',fold,3,'all')
def entire():
    import batch_fit as batch
    (D/'features').mkdir(exist_ok=True)
    render()
    with ThreadPoolExecutor(2) as pool:
        c=pool.submit(batch.call,'classic_G',['image_study/classic_views.py','--views','G','--workers','4'])
        e=pool.submit(batch.call,'encode_G',['image_study/soft_edges.py','encode'])
        e.result();c.result()
    batch.combine('G')
    for fold in 'ABC':
        batch.call('train_G'+fold,['image_study/soft_edges.py','train',fold])
    batch.call('metrics_G',['image_study/soft_edges.py','evaluate'])
    print('G VERIFIED',flush=True)
if __name__=='__main__':
    cmd=sys.argv[1] if len(sys.argv)>1 else 'all'
    if cmd=='all':entire()
    elif cmd=='render':render()
    elif cmd=='encode':encode()
    elif cmd=='train':train(sys.argv[2])
    elif cmd=='evaluate':
        import evaluate
        evaluate.VIEWS=('A','G')
        evaluate.evaluate(D/'models',D/'soft'/'results',True,True)
    else:raise ValueError(cmd)
