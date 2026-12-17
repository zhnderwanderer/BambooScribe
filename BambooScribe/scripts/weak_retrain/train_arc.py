"""Refit verification banks and ArcFace on each weak-label subset. Run from the project directory."""
import argparse,hashlib,time,json,sys,gc,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits
from bambooscribe.arc_head import train_head,pair_features,tasks,MARGIN
from bambooscribe.efe15k_bank import assignments,comparisons,flat
from bambooscribe.arc_views import KEYS
from bambooscribe.arc_search import merge,search,classify
from bambooscribe.efe15k_search import design
from bambooscribe.model import measure,validation_threshold

SEEDS=(42,123,2026)
ROOT=Path(__file__).resolve().parent
BUNDLE=ROOT/'assets/bundle'
def digest(p):
 with p.open("rb") as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def load_vectors(df):
 raw={}
 for p in (BUNDLE/'features.npz',ROOT/'prep/classic.npz',ROOT/'prep/hinge.npz'):
  with np.load(p,allow_pickle=False) as z:
   idx=pd.Index(z['image_id'])
   loc=idx.get_indexer(df.image_id)
   assert idx.is_unique and loc.min()>=0
   for name in z.files:
    if name!='image_id' and not (p.name=='features.npz' and name=='i_hinge'):
     raw[name]=np.ascontiguousarray(z[name][loc])
     assert np.isfinite(raw[name]).all()
 keys=['o_'+k for k in KEYS]+['b_avg6','b_avg9']
 x=torch.from_numpy(np.stack([raw[k] for k in keys],axis=1))
 return raw,x
def pairs(folder,df,name):
 p=pd.read_csv(folder/(name+'.csv'))
 idx=pd.Index(df.image_id)
 a,b=idx.get_indexer(p.image_a),idx.get_indexer(p.image_b)
 y=p.label.to_numpy(dtype='int64')
 split=name.split('_')[0] if name!='shared_test' else 'test'
 assert p.pair_id.is_unique and min(a.min(),b.min())>=0 and np.all(a<b)
 assert (df.split.values[np.r_[a,b]]==split).all() and y.sum()*2==len(y)
 assert np.array_equal(df.scribe_id.values[a]==df.scribe_id.values[b],y)
 return (a,b,y),p
def compute(df,raw,x,tr,va,test,seed,folder,model_path):
 a,b,y=tr
 training=np.flatnonzero((df.split=='train').values)
 fold=assignments(df,training)
 assert np.min(fold[training])>=0
 learn=df.scribe_id.values
 start=time.monotonic()
 # Exclude the entire slip folds of both endpoints from both supervised heads.
 def fit(ids,rseed):
  labels=pd.factorize(learn[ids],sort=True)[0].astype('int64')
  assert len(np.unique(labels))>=2
  return train_head(x,ids,labels,rseed,MARGIN)
 def primitive(state,keep,i,j):
  return pair_features(state,x,i,j),comparisons(raw,tr,keep,i,j)
 oof1=[];oof2=[];verification=[]
 for f,h,loc,fit_ids in tasks(fold,a,b):
  keep=np.zeros(len(df),bool)
  keep[fit_ids]=True
  assert not keep[a[loc]].any() and not keep[b[loc]].any()
  state=fit(fit_ids,seed+100*f+h)
  head,base=primitive(state,keep,a[loc],b[loc])
  head.index=loc;base.index=loc
  oof1.append(head);oof2.append(base)
  verification.append({'folds':[f,h],'fit_images':len(fit_ids),'pairs':len(loc),'fitting_slips':int(df.slip_id.iloc[fit_ids].nunique())})
  if f==h:print('OOF',folder.name,seed,f,round(time.monotonic()-start,1),flush=True)
 dump(model_path/f'folds_{seed}.json',verification)
 state=fit(training,seed+777)
 torch.save(state,model_path/f'arc_{seed}.pt')
 def join(head,base,i,j):
  assert np.array_equal(head.index,np.arange(len(i))) and head.index.equals(base.index)
  bank=pd.concat([base,flat(raw,i,j)],axis=1).clip(0,1)
  fusion=merge(head,bank)
  assert np.isfinite(fusion.values).all()
  return fusion
 values={'train':join(pd.concat(oof1).sort_index(),pd.concat(oof2).sort_index(),a,b)}
 for key,t in [('val',va),('test',test)]:
  i,j=t[:2]
  heads,base=primitive(state,fold>=0,i,j)
  values[key]=join(heads,base,i,j)
 for k,v in values.items():v.to_parquet(model_path/f'{seed}_{k}.parquet',index=False)
 print('banks ready',folder.name,seed,values['train'].shape,time.monotonic()-start,flush=True)

def train(name):
 folder=ROOT/'datasets'/name
 out=ROOT/'outputs'/name/'arc'
 out.mkdir(parents=True,exist_ok=True)
 meta=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
 for n,h in meta['files'].items():assert digest(folder/n)==h
 assert digest(BUNDLE/'features.npz')==json.loads((ROOT/'gpu4060/checksums.json').read_text())['features.npz']
 df=pd.read_csv(folder/'images.csv')
 assert df.image_id.is_unique and df.groupby('slip_id').split.nunique().max()==1
 raw,x=load_vectors(df)
 trains={s:pairs(folder,df,'train_'+str(s))[0] for s in SEEDS}
 va,valpairs=pairs(folder,df,'val')
 te,native=pairs(folder,df,'test')
 sh,shared=pairs(folder,df,'shared_test')
 combined=tuple(np.r_[p,q] for p,q in zip(te,sh))
 config={'name':name,'seeds':list(SEEDS),'bank_inputs':digest(folder/'manifest.json'),
  'classic':digest(ROOT/'prep/classic.npz'),'hinge':digest(ROOT/'prep/hinge.npz'),'encoder_cache':digest(BUNDLE/'features.npz'),
  'code':digest(Path(__file__)),'folds':'5, both endpoint folds excluded','primary':'fusion_16_lr','baseline':'efe_16_svm'}
 if (out/'config.json').exists():
  assert json.loads((out/'config.json').read_text(encoding='utf8'))==config
 dump(out/'config.json',config)
 print('start',name,torch.__version__,len(df),flush=True)
 for s in SEEDS:
  if not (out/f'bank_done_{s}').exists():
   compute(df,raw,x,trains[s],va,combined,s,folder,out)
   (out/f'bank_done_{s}').write_text('OK')
   gc.collect()
 del raw,x
 banks={s:pd.read_parquet(out/f'{s}_train.parquet') for s in SEEDS}
 val={s:pd.read_parquet(out/f'{s}_val.parquet') for s in SEEDS}
 y={s:trains[s][2] for s in SEEDS}
 lock={};scores=[]
 for tag,kind in [('fusion_16_lr','lr'),('efe_16_svm','svm')]:
  def convert(v):
   if kind=='lr':return v
   return v.filter(regex='^old_').rename(columns=lambda c:c[4:])
  trbanks={s:convert(banks[s]) for s in SEEDS}
  assert all(t.shape[1]==(111 if kind=='lr' else 94) for t in trbanks.values())
  recipe=search(trbanks,y)
  recipes=recipe['selected']
  print('features',name,tag,recipe['count'],recipes,flush=True)
  assert len(set(recipes))==16
  lock[tag]={'recipe':recipe,'validation':{}}
  for s in SEEDS:
   clf=classify(kind).fit(design(trbanks[s],recipes),y[s])
   path=out/f'{tag}_{s}.joblib'
   joblib.dump(clf,path)
   values=clf.decision_function(design(convert(val[s]),recipes))
   thr=validation_threshold(va[2],values)
   metrics=measure(va[2],values,thr)
   lock[tag]['validation'][str(s)]={'threshold':thr,'metrics':metrics,'weights':digest(path)}
   scores.append({'dataset':name,'model':tag,'split':'val','seed':s,**metrics})
   valpairs.assign(score=values,prediction=(values>=thr).astype(int)).to_csv(out/f'{tag}_{s}_val.csv',index=False)
 # Recipes and validation thresholds are fixed before scoring either test set.
 dump(out/'selection.json',lock)
 for tag,plan in lock.items():
  for s in SEEDS:
   threshold=plan['validation'][str(s)]['threshold']
   model=joblib.load(out/f'{tag}_{s}.joblib')
   test=pd.read_parquet(out/f'{s}_test.parquet')
   if tag=='efe_16_svm':test=test.filter(regex='^old_').rename(columns=lambda c:c[4:])
   pred=model.decision_function(design(test,plan['recipe']['selected']))
   for key,source,v in [('test',native,pred[:len(native)]),('shared_test',shared,pred[len(native):])]:
    source.assign(score=v,prediction=(v>=threshold).astype(int)).to_csv(out/f'{tag}_{s}_{key}.csv',index=False)
    stats=measure(source.label.to_numpy(),v,threshold)
    scores.append({'dataset':name,'model':tag,'split':key,'seed':s,**stats})
    print(name,tag,s,key,stats['accuracy'],stats['auc'],flush=True)
 pd.DataFrame(scores).to_csv(out/'metrics.csv',index=False)
 print('finished',name,flush=True)
if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):
  for ds in sys.argv[1:] or ['mined','propagated','merged']:
   train(ds)
   gc.collect()

