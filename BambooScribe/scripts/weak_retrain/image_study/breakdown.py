"""Attribute accuracy changes to disjoint pair types. This file never fits or selects a model."""
from pathlib import Path
import os, argparse
for name in ('OPENBLAS','MKL','OMP','NUMEXPR'): os.environ[name+'_NUM_THREADS']='1'
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
R=D/'results'
UN='at_least_one_unseen'
def save(table,name):
    out=R/(name+'.csv')
    t=out.with_suffix('.tmp')
    table.to_csv(t,encoding='utf-8-sig',index=False)
    t.replace(out)
def compute(strict):
    p=pd.read_csv(R/'pair_correct_fractions.csv')
    s=pd.read_csv(R/'summary.csv')
    f=pd.read_csv(R/'by_fold.csv')
    pos=(p.label==1)
    simple=p.slip_a.eq(p.slip_b)
    title=p.article_a.eq(p.article_b)
    cross=pos&~title
    groups=set(p.loc[cross,'group_a'])
    restricted=p.group_a.isin(groups)&p.group_b.isin(groups)
    assert all(pos[title]) and all(title[simple]) and len(groups)==4
    masks={'same_slip':simple,'same_title_diff_slip':title&~simple,'diff_title':cross,
           'one_unseen_neg':~pos & p.held_a.ne(p.held_b),'both_unseen_neg':~pos & p.held_a.eq(p.held_b)}
    assert [int(m.sum()) for m in masks.values()]==[529,357,314,873,327]
    assert np.all(np.array(list(masks.values())).sum(0)==1)
    views=sorted(s.view.unique())
    if strict: assert ''.join(views)=='ABCDEF' and len(s)==48 and len(f)==324
    main=[]; parts=[]; details=[]; folds=[]; shifts=[]
    for m in ['locked','search']:
        for scenario in ['seen',UN]:
            def success(v):
                return p[[f'{v}_{m}_{seed}_{scenario}' for seed in (42,123,2026)]].mean(axis=1)
            base=success('A')
            for v in views:
                key=dict(view=v,mode=m,scenario=scenario)
                a=success(v)
                r=s[(s['mode']==m)&(s.view==v)&(s.comparison=='all')&(s.scenario==scenario)].iloc[0]
                assert r.seeds==3 and np.allclose(a.mean(),r.acc) and np.allclose(a[cross].mean(),r.cross_title_recall)
                d=a-base
                assert (a>=0).all() and (a<=1).all()
                row=dict(**key,n=len(p),acc=a.mean(),delta_acc=d.mean(),specificity=a[~pos].mean(),recall=a[pos].mean())
                for k,mask in masks.items():
                    row[k]=a[mask].mean()
                    parts.append(dict(**key,pair_type=k,n=int(mask.sum()),baseline=base[mask].mean(),correct=a[mask].mean(),
                                      delta=d[mask].mean(),delta_contribution_to_overall_acc=d[mask].sum()/len(a)))
                assert np.isclose(sum(z['delta_contribution_to_overall_acc'] for z in parts[-len(masks):]),d.mean())
                for k,mask in [('different_slips',~simple),('different_titles',~title),('cross_four_groups',~title&restricted)]:
                    yes=mask&pos; no=mask&~pos
                    assert yes.any() and no.any()
                    row[k+'_ba']=(a[yes].mean()+a[no].mean())/2
                    row[k+'_neg_n']=int(no.sum())
                for g in sorted(groups):
                    mask=cross&p.group_a.eq(g)
                    details.append(dict(**key,group=g,n=int(mask.sum()),cross_recall=a[mask].mean(),delta=d[mask].mean()))
                sel=f[(f['mode']==m)&(f.view==v)&(f.scenario==scenario)]
                row['mean_fold_auc']=sel.auc.mean()
                row['mean_fold_ba']=sel.ba.mean()
                main.append(row)
                for h,g in sel.groupby('fold'):
                    ref=f[(f['mode']==m)&(f.view=='A')&(f.scenario==scenario)&(f.fold==h)]
                    assert len(g)==len(ref)==3
                    folds.append(dict(**key,fold=h,n=int(g.n.iloc[0]),ba=g.ba.mean(),delta_ba=g.ba.mean()-ref.ba.mean(),
                                      auc=g.auc.mean(),delta_auc=g.auc.mean()-ref.auc.mean(),far=g.far.mean(),frr=g.frr.mean()))
                # Paired deletion of all pairs touching a given candidate group. No threshold adjustment.
                for group in sorted(set(p.group_a)|set(p.group_b)):
                    keep=(p.group_a!=group)&(p.group_b!=group)
                    yes=keep&pos; no=keep&~pos
                    shifts.append(dict(**key,deleted_group=group,n=int(keep.sum()),delta_acc=d[keep].mean(),
                                       delta_ba=(d[yes].mean()+d[no].mean())/2,
                                       cross_delta_ba=(d[keep&cross].mean()+d[no].mean())/2))
    save(pd.DataFrame(main),'diagnostics')
    save(pd.DataFrame(parts),'contributions')
    save(pd.DataFrame(details),'cross_groups')
    save(pd.DataFrame(folds),'fold_means')
    save(pd.DataFrame(shifts),'group_deletion')
    print(pd.DataFrame(main).query('scenario==@UN')[['view','mode','acc','delta_acc','specificity','recall','different_slips_ba','different_titles_ba','cross_four_groups_ba','mean_fold_auc']].round(5).to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--partial',action='store_true')
    compute(not a.parse_args().partial)
