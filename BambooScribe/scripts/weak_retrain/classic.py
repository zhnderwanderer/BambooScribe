"""Hash & decode once, then recompute HOG, LBP, contour features and background for the union."""
import csv,zipfile,hashlib,time,os
from pathlib import Path
import concurrent.futures as cf
import numpy as np
from bambooscribe.features import classic_features

def main():
 start=time.monotonic()
 p=Path('prep/png');p.mkdir(exist_ok=True,parents=True)
 out=Path('prep/classic.npz')
 rows=list(csv.DictReader(open('datasets/merged/images.csv',encoding='utf8')))
 ids=[r['image_id'] for r in rows]
 assert set(ids).issuperset(r['image_id'] for n in ('mined','propagated') for r in csv.DictReader(open('datasets/'+n+'/images.csv')))
 jobs=[]
 with zipfile.ZipFile("assets/bundle/glyphs.zip") as z:
  for r in rows:
   filename=r['image_id']+'.png'
   raw=z.read(filename)
   assert hashlib.sha256(raw).hexdigest()==r['sha256']
   path=p/filename
   if not path.is_file() or path.read_bytes()!=raw:path.write_bytes(raw)
   jobs.append(path)
 print('hashes',len(jobs),time.monotonic()-start,flush=True)
 records=[]
 with cf.ProcessPoolExecutor(5) as ex:
  for i,r in enumerate(ex.map(classic_features,jobs,chunksize=64)):
   records.append(r)
   if not (i%1000):print(i,round(time.monotonic()-start,2),flush=True)
 arrays={k:np.vstack([v[k] for v in records]) for k in records[0]}
 for k,x in arrays.items():
  assert np.isfinite(x).all()
  print(k,x.shape)
 np.savez(out,image_id=np.array(ids),**arrays)
 print('done',len(ids),time.monotonic()-start)
if __name__=='__main__':main()
