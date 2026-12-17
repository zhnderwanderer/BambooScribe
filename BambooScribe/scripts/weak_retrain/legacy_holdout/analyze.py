"""Compare status of the same old 2400 pairs, with every pair weighted equally per seed."""
import csv,hashlib,json,sys,os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import joblib
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
from bambooscribe.efe15k_search import design
from bambooscribe.model import validation_threshold
B=ROOT/'assets/bundle'
SEEDS=[42,123,2026]
F=['A','B','C']
def read(p):return pd.read_csv(p,keep_default_na=False,float_precision='round_trip')
def dump(t,path):t.to_csv(HERE/path,index=False,encoding='utf-8-sig')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rates(pos,neg,same,cross):
    return dict(acc=float((pos.sum()+neg.sum())/(len(pos)+len(neg))),ba=float((pos.mean()+neg.mean())/2),
                frr=float(1-pos.mean()),far=float(1-neg.mean()),
                same_title_recall=float(same.mean()),cross_title_recall=float(cross.mean()))
def score():
    inp=read(B/'images.csv'); tab=inp.set_index('image_id');tr=inp[inp.split=='train']
    assert tab.index.is_unique and inp.groupby('slip_id').split.nunique().max()==1
    assert all(set(g.scribe_id)==set(tr.scribe_id) for _,g in inp.groupby('split'))
    test=read(B/'test.csv')
    assert len(test)==2400 and test.pair_id.nunique()==2400
    a=tab.loc[test.image_a].reset_index();b=tab.loc[test.image_b].reset_index()
    y=test.label.values; pos=y==1;neg=~pos
    assert np.array_equal(a.scribe_id.values==b.scribe_id.values,pos)
    assert set(a.article)|set(b.article)<=set(tr.article) and (a.split=='test').all() and (b.split=='test').all()
    same=(a.article==b.article).values;cross=pos&~same
    assert pos.sum()==1200 and same.sum()==886 and cross.sum()==314
    ref=tr.drop_duplicates('article').set_index('article').scribe_id.to_dict()
    assert tr.groupby('article').scribe_id.nunique().max()==1
    assert np.array_equal(a.article.map(ref).values==b.article.map(ref).values,pos)
    cfg={g:json.loads((HERE/g/'config.json').read_text(encoding='utf8')) for g in F}
    mapping={k:g for g in F for k in cfg[g]['heldout']}
    assert sorted(sum([cfg[g]['heldout'] for g in F],[]))==sorted(tr.scribe_id.unique())
    fa=a.scribe_id.map(mapping).values; fb=b.scribe_id.map(mapping).values
    levels=np.stack([(fa==g).astype(int)+(fb==g).astype(int) for g in F])
    eq=(fa==fb)
    assert np.array_equal((levels==2).sum(0),eq.astype(int))
    assert (eq&neg).sum()==327 and (pos&eq).sum()==1200
    sets=[('all',np.ones(len(test),bool)),('both_possible',eq)]
    overview=[];byfold=[]; rejected=[]; flips=[]; raw_summ=[]
    combined=test.assign(group_a=a.scribe_id,group_b=b.scribe_id,slip_a=a.slip_id,slip_b=b.slip_id,
                         article_a=a.article,article_b=b.article,held_a=fa,held_b=fb)
    counts=[]; verific=[]
    for g in F:
        p=HERE/g; local=read(p/'images.csv'); h=set(cfg[g]['heldout'])
        assert not set(local.loc[local.split!='test','scribe_id']) & h
        assert set(local.loc[local.split=='train','scribe_id'])==set(tr.scribe_id)-h
        assert set(local.loc[local.split=='val','scribe_id'])==set(tr.scribe_id)-h
        assert local[local.split=='test'].reset_index(drop=True).equals(inp[inp.split=='test'].reset_index(drop=True))
        assert sha(p/'test.csv')==sha(B/'test.csv')
        assert not set(local[local.split!='test'].article)&set(inp[inp.scribe_id.isin(h)].article)
        for sp in ['train','val','test']:
            d=local[local.split==sp]
            counts.append(dict(fold=g,partition=sp,images=len(d),groups=d.scribe_id.nunique(),slips=d.slip_id.nunique(),
                titles=d.article.nunique(),excluded_groups=' | '.join(sorted(h))))
    dump(pd.DataFrame(counts),'folds.csv')
    def check(t):
        assert all(t[k].equals(test[k]) for k in ['image_a','image_b','label','pair_id'])
    def display(seed,name,scenario,ids,correct):
        p=pos&ids;q=neg&ids
        overview.append(dict(seed=seed,comparison=name,scenario=scenario,positives=int(p.sum()),negatives=int(q.sum()),
                        **rates(correct[p],correct[q],correct[same&ids],correct[cross&ids])))
    for s,expected in zip(SEEDS,[2262,2266,2256]):
        base=read(HERE/'reference'/f'{s}.csv')
        check(base); ok=(base.prediction.values==y).astype(float)
        assert ok.sum()==expected
        combined[f'original_{s}']=base.prediction
        pred=[]
        for gi,g in enumerate(F):
            p=HERE/g; rec=read(p/f'{s}.csv');check(rec)
            locked=json.loads((p/'locked.json').read_text(encoding='utf8'))
            th=locked['thresholds'][str(s)]
            val=read(p/f'val_{s}.csv')
            assert abs(validation_threshold(val.label.values,val.score.values)-th)<1e-10
            model=joblib.load(p/f'fusion_{s}.joblib')
            for key,data in (('test',rec),('val',val)):
                bank=pd.read_parquet(p/f'{s}_{key}.parquet')
                scores=model.decision_function(design(bank,locked['recipe']['selected']))
                diff=np.max(np.abs(scores-data.score.values))
                changes=int(((scores>=th)!=data.prediction.values).sum())
                assert diff<1e-8 and changes==0
                verific.append(dict(fold=g,seed=s,subset=key,n=len(data),max_score_diff=diff,changes=changes))
            pred.append(rec.prediction.values)
            combined[f'{g}_{s}']=rec.prediction
            for kind,mask in [('seen',levels[gi]==0),('at_least_one_unseen',levels[gi]>0),('both_unseen',levels[gi]==2)]:
                pr=rec.prediction.values; correct=(pr==y).astype(float)
                a1=mask&pos; a0=mask&neg
                row=dict(seed=s,fold=g,scenario=kind,positives=int(a1.sum()),negatives=int(a0.sum()),
                         auc=roc_auc_score(y[mask],rec.score.values[mask]),threshold=th,
                         **rates(correct[a1],correct[a0],correct[mask&same],correct[mask&cross]))
                byfold.append(row)
        eff=(np.array(pred)==y[None,:]).astype(float)
        cond=lambda mask:np.sum(mask*eff,0)/np.maximum(mask.sum(0),1)
        seen=cond(levels==0); unseen=cond(levels>0); both=cond(levels==2)
        assert (seen<=1).all() and np.array_equal(unseen[eq],both[eq])
        for k,vals in [('seen',seen),('unseen',unseen)]:
            combined[f'{k}_correct_fraction_{s}']=vals
        for name,ids in sets:
            display(s,name,'published',ids,ok)
            display(s,name,'seen',ids,seen)
            display(s,name,'at_least_one_unseen' if name=='all' else 'both_unseen',ids,unseen)
        for k,mask in [('known_known',neg),('one_unknown',neg&~eq),('two_unknown',neg&eq)]:
            rejected.append(dict(seed=s,scenario=k,n=int(mask.sum()),seen_far=1-seen[mask].mean(),unseen_far=1-unseen[mask].mean()))
        for group in sorted(mapping):
            mask=pos&(a.scribe_id==group).values
            raw_summ.append(dict(group=group,seed=s,heldout=mapping[group],positives=int(mask.sum()),
                             seen_recall=seen[mask].mean(),unseen_recall=unseen[mask].mean(),published_recall=ok[mask].mean()))
    dump(combined,'pair_audit.csv');dump(pd.DataFrame(verific),'replay.csv')
    dd=pd.DataFrame(overview)
    dump(dd,'by_seed.csv');dump(pd.DataFrame(byfold),'by_fold.csv');dump(pd.DataFrame(raw_summ),'by_positive_group.csv')
    rej=pd.DataFrame(rejected).replace({'known_known':'all_negative_pairs'})
    dump(rej,'negative_pairs.csv')
    means=dd.groupby(['comparison','scenario','positives','negatives'],sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    dump(means,'summary.csv')
    print(means.round(5).to_string(index=False))
    print(pd.DataFrame(byfold).groupby(['fold','scenario'])[['ba','auc']].mean().round(5))
    print(dd[dd.comparison=='all'].pivot(index='seed',columns='scenario',values='acc').round(5))
if __name__=='__main__':
    with threadpool_limits(limits=2):score()
