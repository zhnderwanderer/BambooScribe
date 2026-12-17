"""Reproduce gpu4060 preprocessing; summarize the 15k release without using pair scores."""
from pathlib import Path
import os,sys,io,hashlib,json,time,zipfile
from concurrent.futures import ProcessPoolExecutor
sys.dont_write_bytecode=True
DEST=Path(__file__).resolve().parent
ROOT=DEST.parents[1]
sys.path.insert(0,str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[k]="1"
import numpy as np
import pandas as pd
from PIL import Image
from gpu4060.build import prepare,binary,threshold_otsu

def edge(x):
    return np.r_[x[0],x[-1],x[:,0],x[:,-1]]

def stats(item):
    raw,sha=item
    assert hashlib.sha256(raw).hexdigest()==sha
    with Image.open(io.BytesIO(raw)) as im:
        w,h=im.size
        orig=np.asarray(im.convert("L"))
    src_edge=edge(orig)
    paper=int(np.median(src_edge))
    x=prepare(raw)
    m=binary(x)
    t=int(threshold_otsu(x))
    border=float(np.median(edge(x)))
    light=border<=t
    assert np.array_equal(m,x>t if light else x<=t)
    rw,rh=(224,round(h/w*224)) if w>h else (round(w/h*224),224)
    i,j=round((224-rh)*.5),round((224-rw)*.5)
    inner=m[i:i+rh,j:j+rw]
    pad_ink=int(m.sum()-inner.sum())
    assert pad_ink==(224**2-rh*rw)*int(paper>t if light else paper<=t)
    return dict(w=w,h=h,ratio=w/h,pad=1-rw*rh/224**2,edge_raw=paper,edge_sd=float(src_edge.std()),
                edge_prepared=border,otsu=t,edge_minus_otsu=border-t,light_ink=int(light),
                ink=float(m.mean()),ink_inside=float(inner.mean()),pad_ink=pad_ink,mean_gray=float(x.mean()))

def main():
    start=time.monotonic()
    base=ROOT/"assets/bundle"
    lock=json.loads((ROOT/"gpu4060/checksums.json").read_text())
    for fn in ("images.csv","glyphs.zip"):
        assert hashlib.sha256((base/fn).read_bytes()).hexdigest()==lock[fn]
    df=pd.read_csv(base/"images.csv")
    assert len(df)==15000 and df.image_id.is_unique
    with zipfile.ZipFile(base/"glyphs.zip") as z:
        todo=[(z.read(r.image_id+".png"),r.sha256) for r in df.itertuples()]
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for k,r in enumerate(pool.map(stats,todo,chunksize=64),1):
            rows.append(r)
            if k%3000==0:print(k,round(time.monotonic()-start,2),flush=True)
    features=pd.DataFrame(rows)
    out=pd.concat([df[["image_id","article","split"]],features],axis=1)
    out.to_csv(DEST/"pixels.csv",index=False)
    q=features.quantile([0,.01,.05,.25,.5,.75,.95,.99,1]).T
    q.to_csv(DEST/"quantiles.csv")
    print(q.round(4).to_string(),flush=True)
    g=out.groupby("article")
    a=g[features.columns].median().join(g.size().rename("n"))
    a["light_count"]=g.light_ink.sum()
    a.to_csv(DEST/"articles.csv")
    print(a[["n","w","h","pad","edge_raw","otsu","ink","ink_inside","light_count"]].round(4).to_string())
    print("light",out.light_ink.sum(),"pad classified as ink",sum(out.pad_ink>0),"ink<1%",sum(out.ink<.01),
          "ink>50%",sum(out.ink>.5),"pad>50%",sum(out["pad"]>.5),"pad>75%",sum(out["pad"]>.75))
    out[(out["pad"]>.50)|(out.light_ink>0)|(out.pad_ink>0)|(out.ink<.01)|(out.ink>.5)].to_csv(DEST/"extremes.csv", index=False)
if __name__=="__main__":
    main()

