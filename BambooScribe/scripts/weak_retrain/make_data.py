"""Create reproducible slip-isolated comparisons. Never read the 15k proposed writer to label a row."""
from pathlib import Path
import hashlib,zipfile,json,sys
from collections import Counter
import pandas as pd
from bambooscribe.split import controlled_pairs

ROOT=Path(__file__).resolve().parent
IN=ROOT/'inputs'
OUT=ROOT/'datasets'
FILES={'mined':'round2','propagated':'same_slip','merged':'slip_merge'}
LABELS={'xiao2024:A':'Yin Zhi','lai2023:尹至':'Yin Zhi','li2020b:良臣祝辞':'Liang Chen',
        'yue_shi2018:A':'Shi A','yue_shi2018:B':'Shi B'}
def stamp(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
def save(df,p):
 data=df.to_csv(index=False,lineterminator='\n').encode('utf8')
 if p.exists():
  if p.read_bytes()!=data:raise ValueError('Existing experiment has different manifest: '+str(p))
 else:p.write_bytes(data)
def read(p):
 return pd.read_csv(p,keep_default_na=False,dtype=str)
def prepare(name,g,paths,archive):
 ann=read(IN/(FILES[name]+'.csv')).set_index('image_id')
 assert ann.index.is_unique
 rows=[]
 with zipfile.ZipFile(archive) as z:
  for uid,x in ann.sort_index().iterrows():
   lit=x.get('literature_groups',x.get('slip_groups',x.get('source_group','')))
   hist=x.get('historical_group','')
   options={LABELS[t] for t in lit.split('|') if t}
   if hist:options.add(hist)
   if len(options)!=1:raise ValueError((uid,options))
   label=options.pop()
   a=g.loc[uid]
   assert a.slip_id==x.slip_id and a.split==x.get('split',a.split)
   raw=z.read(uid+'.png')
   rows.append((uid,label,a.article,a.slip_id,a.split,paths[uid],hashlib.sha256(raw).hexdigest()))
 df=pd.DataFrame(rows,columns='image_id scribe_id article slip_id split original_path sha256'.split())
 assert df.groupby('slip_id').split.nunique().max()==1 and df.groupby('slip_id').scribe_id.nunique().max()==1
 assert df.sha256.is_unique
 folder=OUT/name
 folder.mkdir(parents=True,exist_ok=True)
 save(df,folder/'images.csv')
 save(df.groupby(['scribe_id','split']).agg(images=('image_id','size'),slips=('slip_id','nunique')).reset_index(),folder/'counts.csv')
 specs=[('train_'+str(s),'train',15000,s) for s in (42,123,2026)]+[('val','val',1200,271),('test','test',2400,811)]
 info={}
 for fn,split,size,seed in specs:
  part=df[df.split==split]
  pairs=controlled_pairs(part,size,seed)
  assert len(pairs)==size
  save(pairs,folder/(fn+'.csv'))
  info[fn]=[len(pairs),len(set(pairs.image_a)|set(pairs.image_b))]
 for split in ('test',):
  pairs=read(OUT/'mined'/(split+'.csv'))
  s=df[df.split==split].set_index('image_id')
  assert ((s.loc[pairs.image_a,'scribe_id'].to_numpy()==s.loc[pairs.image_b,'scribe_id'].to_numpy()).astype(int)==pairs.label.astype(int).values).all()
  save(pairs,folder/('shared_'+split+'.csv'))
 meta={'n_images':len(df),'splits':df.split.value_counts().to_dict(),'slips':df.slip_id.nunique(),'n_classes':df.scribe_id.nunique(),
       'train_classes':df[df.split=='train'].scribe_id.nunique(),'pairs_count_unique_endpoints':info,
       'source_sha256':stamp(IN/(FILES[name]+'.csv')),'files':{f.name:stamp(f)for f in sorted(folder.glob('*.csv'))}}
 (folder/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
 print(name,meta['n_images'],meta['splits'],meta['n_classes'],info,flush=True)
if __name__=='__main__':
 g=read(IN/'glyph_links.csv').set_index('image_id')
 paths=read(IN/'pool.csv').set_index('locator').zip_path.to_dict()
 for name in (sys.argv[1:] or list(FILES)):
  z=next(p for p in (ROOT/'assets/bundle/glyphs.zip',ROOT/'prep/full.glyphs.zip',ROOT/'prep/mined.glyphs.zip') if p.exists() and zipfile.is_zipfile(p))
  prepare(name,g,paths,z)

