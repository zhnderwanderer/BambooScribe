"""Recalculate verification metrics from frozen predictions. Never used for model selection."""
import json, csv, sys, gzip, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
from bambooscribe.model import validation_threshold

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'deliverables'
DS=['mined','propagated','merged']
NAMES={'mined':'文献 914','propagated':'同简 6,749','merged':'合并 9,800'}
TAGS={'wang':'Wang 孪生网络','mdr':'MDR-Net K=1','efe_16_svm':'16 项特征 SVM','fusion_16_lr':'ArcFace 融合'}
def load(p):
 return json.loads(p.read_text(encoding='utf8'))
def read(p):
 return pd.read_csv(p,float_precision='round_trip',keep_default_na=False)
def prefix(d,m,s):
 if m=='wang':return ROOT/'wang'/d/str(s)
 if m=='mdr':return ROOT/'mdr'/'runs'/d/str(s)/'epoch_100'
 return ROOT/'outputs'/d/'arc'
def prediction(d,m,s,split):
 name=split if m in ('mdr','wang') else f'{m}_{s}_{split}'
 return prefix(d,m,s)/(name+'.csv')
def results(d,m,s):
 p=prefix(d,m,s)
 if m in ('mdr','wang'):
  if not (p/'metrics.json').is_file():return None
  t=load(p/'metrics.json')
  if m=='mdr':
   if not (p/'shared_metrics.json').is_file():return None
   th=t['val']['cosine']['threshold']
  else:th=t['val']['threshold']
  return th,t['best_epoch'],len(load(p/'history.json'))
 if not (p/'metrics.csv').is_file():return None
 return load(p/'selection.json')[m]['validation'][str(s)]['threshold'],None,(10 if m=='fusion_16_lr' else None)
def props(pairs,tab):
 a=tab.loc[pairs.image_a].reset_index()
 b=tab.loc[pairs.image_b].reset_index()
 y=pairs.label.values
 assert (a.split==b.split).all() and (y==(a.scribe_id==b.scribe_id).to_numpy()).all()
 tr=tab[tab.split=='train']
 assert tr.groupby('article').scribe_id.nunique().max()==1
 ref=tr.drop_duplicates('article').set_index('article').scribe_id.to_dict()
 f=lambda x:ref.get(x,'?'+x)
 by_title=(a.article.map(f)==b.article.map(f)).astype(int)
 shi_pair=(a.scribe_id.isin(['Shi A','Shi B'])&b.scribe_id.isin(['Shi A','Shi B'])&(a.scribe_id!=b.scribe_id))
 old_same=(a.scribe_id.isin(['Shi A','Shi B','Huang Men'])&b.scribe_id.isin(['Shi A','Shi B','Huang Men'])&(a.scribe_id!=b.scribe_id))
 return pd.DataFrame({'same_article':a.article==b.article,'same_slip':a.slip_id==b.slip_id,'disputed_ab':shi_pair,'old_would_merge':old_same,'article_lookup':by_title,
   'article_a':a.article,'article_b':b.article,'slip_a':a.slip_id,'slip_b':b.slip_id,'group_a':a.scribe_id,'group_b':b.scribe_id})
def calc(y,score,pred):
 assert len(pred)==len(score)==len(y)
 return dict(n=len(y),same=int(y.sum()),correct=int(sum(y==pred)),acc=accuracy_score(y,pred),ba=balanced_accuracy_score(y,pred),auc=roc_auc_score(y,score),far=float(pred[y==0].mean()),frr=float(1-pred[y==1].mean()))
def evaluate(require=False):
 OUT.mkdir(exist_ok=True)
 scores=[]; info=[]; alt=[];features=[]; split_detail=[]; shared_hash=set()
 for d in DS:
  folder=ROOT/'datasets'/d
  tab=read(folder/'images.csv').set_index('image_id')
  val=read(folder/'val.csv')
  assert tab.index.is_unique and tab.groupby('slip_id').split.nunique().max()==1
  names=['test','shared_test']
  po={n:read(folder/(n+'.csv')) for n in names}
  shared_hash.add(hashlib.sha256((folder/'shared_test.csv').read_bytes()).hexdigest())
  for split in ('train','val','test'):
   t=tab[tab.split==split]
   split_detail.append(dict(dataset=d,subset=split,images=len(t),slips=t.slip_id.nunique(),articles=t.article.nunique(),groups=t.scribe_id.nunique()))
  meta={}
  for k,q in po.items():
   z=props(q,tab);meta[k]=z
   assert q.pair_id.is_unique and len(q)==2400 and q.label.sum()==1200
   assert (tab.loc[np.r_[q.image_a,q.image_b]].split=='test').all()
   mask=q.label.eq(1)
   assert not ((~mask)&z.same_article).any()
   info.append(dict(dataset=d,panel=k,images=len(set(q.image_a)|set(q.image_b)),slips=len(set(z.slip_a)|set(z.slip_b)),same_slip=z.same_slip.sum(),same_article=z.same_article.sum(),cross_positive=(mask&~z.same_article).sum(),disputed=z.disputed_ab.sum(),title_baseline=accuracy_score(q.label,z.same_article.astype(int)),article_train_lookup=accuracy_score(q.label,z.article_lookup)))
  data={k:pd.concat([po[k],meta[k]],axis=1) for k in names}
  for m in TAGS:
   for s in ([42] if m in ('mdr','wang') else [42,123,2026]):
    r=results(d,m,s)
    if not r:
     if require:raise FileNotFoundError((d,m,s))
     continue
    thresh,epoch,epochs=r
    v=read(prediction(d,m,s,'val'))
    assert v.pair_id.equals(val.pair_id) and v.label.equals(val.label)
    assert np.isclose(thresh,validation_threshold(val.label.values,v.score.values),atol=1e-9)
    for k in names:
     q=po[k];z=meta[k]
     pv=read(prediction(d,m,s,k))
     assert pv.pair_id.equals(q.pair_id) and pv.label.equals(q.label)
     y=q.label.to_numpy()
     u=pv.score.to_numpy().astype('float64');pred=(u>=thresh).astype(int)
     assert np.isfinite(u).all() and np.array_equal(pred,pv.prediction.to_numpy(dtype='int64')),(d,m,s,k)
     row=dict(dataset=d,model=m,seed=s,panel=k,epoch=epoch,trained_epochs=epochs,threshold=thresh)
     mask=(y==1)&(~z.same_article.to_numpy())
     measured=calc(y,u,pred)
     scores.append(dict(**row,**measured,cross_recall=pred[mask].mean(),cross_count=int(mask.sum())))
     data[k][m+'_'+str(s)]=u
     data[k][m+'_'+str(s)+'_pred']=pred
     exclude=~z.disputed_ab.to_numpy()
     changed=np.maximum(y,z.old_would_merge.astype(int).to_numpy())
     for experiment,stats in [('drop_AB',calc(y[exclude],u[exclude],pred[exclude])),('old_grouping',calc(changed,u,pred))]:
      alt.append(dict(**row,scenario=experiment,**stats))
  for k,t in data.items():
   t.to_csv(OUT/(d+'_'+k+'_pairs.csv.gz'),index=False,compression={'method':'gzip','compresslevel':5,'mtime':0})
  p=prefix(d,'fusion_16_lr',42)/'selection.json'
  if p.exists():
   for model,rec in load(p).items():
    program=rec['recipe']
    assert len(set(program['selected']))==16
    for j,col in enumerate(program['selected']):
     features.append(dict(dataset=d,model=model,candidates=program['count'],position=j+1,feature=col,selected_by='fixed' if j<2 else 'training folds'))
 assert len(shared_hash)==1
 for name,data in [('scores',scores),('sensitivity',alt),('pairs',info),('features',features),('splits',split_detail)]:
  pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
 table=pd.DataFrame(scores)
 if len(table):
  print(table[table.seed.eq(42)][['dataset','model','panel','acc','auc','cross_recall']].round(5).to_string(index=False))
 if require:assert len(scores)==48
if __name__=='__main__':evaluate('--require-all' in sys.argv)
