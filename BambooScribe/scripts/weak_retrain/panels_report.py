"""Cross-test analysis. No test-set refitting, thresholds are locked in each training run."""
from itertools import combinations
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from score_report import DS, TAGS, ROOT, OUT, read, results, prediction, calc, props

def run(require=False):
    rows=[]; stress=[]; recipes=[]; loo=[]; detail=[]; compare=[]
    table=read(ROOT/'datasets/merged/images.csv').set_index('image_id')
    features=read(OUT/'features.csv')
    for tag,f in features.groupby('model'):
        chosen={d:set(f[(f.dataset==d)&(f.position>2)].feature) for d in DS}
        for d1,d2 in combinations(DS,2):
            common=sorted(chosen[d1]&chosen[d2])
            recipes.append(dict(model=tag,first=d1,second=d2,common_selected=len(common),replaced=14-len(common),same=' | '.join(common)))
    for p in DS:
        exam=read(ROOT/'datasets'/p/'test.csv')
        z=props(exam,table)
        y=exam.label.values.astype(int)
        assert not exam.duplicated(['image_a','image_b']).any()
        assert (table.loc[np.r_[exam.image_a,exam.image_b]].split=='test').all()
        left=z.slip_a.values;right=z.slip_b.values
        slips=sorted(set(left)|set(right))
        mask_new=~(z.group_a.isin(['Shi A','Shi B','Yin Zhi','Liang Chen'])&z.group_b.isin(['Shi A','Shi B','Yin Zhi','Liang Chen']))
        cuts={'cross_slip':~z.same_slip,'cross_title':~z.same_article,'drop_AB':~z.disputed_ab,
              'drop_AB_cross_title':~z.same_article & ~z.disputed_ab,
              'no_Bie_Gua':(z.group_a!='Bie Gua') & (z.group_b!='Bie Gua'),
              'new_groups':mask_new}
        measured={}
        for m in TAGS:
            for seed in ([42] if m in ('wang','mdr') else [42,123,2026]):
                for d in DS:
                    param=results(d,m,seed)
                    path=ROOT/'panels'/d/f'{m}_{seed}_{p}.csv'
                    if not param or not path.exists():
                        if require:raise FileNotFoundError(str(path))
                        continue
                    th=param[0]
                    pv=read(path)
                    assert all(pv[c].equals(exam[c]) for c in exam.columns),path
                    sc=pv.score.to_numpy(float)
                    pred=(sc>=th).astype(int)
                    assert np.isfinite(sc).all() and np.array_equal(pred,pv.prediction.values.astype(int)),path
                    delta=np.nan
                    if p==d or p=='mined':
                        base=read(prediction(d,m,seed,'test' if p==d else 'shared_test'))
                        assert base.pair_id.equals(pv.pair_id)
                        delta=np.abs(sc-base.score.values).max()
                        assert np.array_equal(pred,base.prediction.values.astype(int)),(path,delta)
                        assert delta<.001,(path,delta)
                        sc=base.score.values
                    a=dict(dataset=d,model=m,seed=seed,panel=p)
                    measured[m,d,seed]=(pred==y).astype(float)
                    rows.append(dict(**a,threshold=th,**calc(y,sc,pred),max_score_diff=delta))
                    for kind,f in cuts.items():
                        ids=f.values
                        if len(set(y[ids]))==2:
                            stress.append(dict(**a,scenario=kind,**calc(y[ids],sc[ids],pred[ids])))
                    if p=='mined':
                        for k in ['Shi A','Shi B','Yin Zhi']:
                            for h in ['Shi A','Shi B','Yin Zhi']:
                                if k>h:continue
                                t=(((z.group_a==k)&(z.group_b==h))|((z.group_b==k)&(z.group_a==h))).values
                                assert t.sum()
                                detail.append(dict(**a,first=k,second=h,n=int(t.sum()),errors=int(sum(pred[t]!=y[t])),accuracy=float(np.mean(pred[t]==y[t]))))
        for m in TAGS:
            ids=[42] if m in ('mdr','wang') else [42,123,2026]
            if not all((m,d,s) in measured for d in DS for s in ids):continue
            scores={d:np.mean([measured[m,d,s] for s in ids],0) for d in DS}
            for d1,d2 in combinations(DS,2):
                delta=scores[d2]-scores[d1]
                keep=[]
                for slip in slips:
                    ok=(left!=slip)&(right!=slip)
                    rate=np.mean([delta[ok&(y==k)].mean() for k in [0,1]])
                    keep.append(rate)
                    loo.append(dict(panel=p,model=m,first=d1,second=d2,omitted_slip=slip,remaining=int(ok.sum()),delta_ba=rate))
                compare.append(dict(panel=p,model=m,seeds=len(ids),first=d1,second=d2,delta=delta.mean(),slips=len(slips),min_leave_one_slip_out=min(keep),max_leave_one_slip_out=max(keep),positive_count=sum(np.array(keep)>0)))
    if require:
        assert len(rows)==72 and len(loo)>0
        assert len(recipes)==6 and len(features)==96
    for name,data in [('cross_scores',rows),('cross_checks',stress),('feature_overlap',recipes),('slip_influence',loo),('group_scores',detail),('paired_deltas',compare)]:
        pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
    f=pd.DataFrame(rows)
    if len(f):
        print((f.pivot_table(index=['model','dataset'],columns='panel',values='acc')*100).round(3))
if __name__=='__main__':run('--require-all' in sys.argv)
