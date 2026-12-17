"""Threshold-free supplementary check. Each AUC uses only scores from one fitted model."""
import os,sys
from pathlib import Path
for n in ('OMP','MKL','OPENBLAS','NUMEXPR'):os.environ[n+'_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
D=Path(__file__).resolve().parent
def collect(views):
    table=pd.read_csv(D/'results/pair_correct_fractions.csv')
    diff=table.article_a!=table.article_b
    four=set(table.loc[diff & (table.label==1),'group_a'])
    mask4=table.group_a.isin(four)&table.group_b.isin(four)
    assert len(four)==4 and (diff&mask4).sum()==444
    output=[]
    for v in views:
        for mode in ['locked','search']:
            for fold in 'ABC':
                un=(table.held_a==fold)|(table.held_b==fold)
                masks={'all':un,'different_titles':un&diff,'four_groups':un&diff&mask4}
                for seed in [42,123,2026]:
                    file=D/'models'/v/fold/f'{mode}_{seed}_test.csv'
                    pred=pd.read_csv(file,float_precision='round_trip')
                    assert pred[['pair_id','image_a','image_b','label']].equals(table[['pair_id','image_a','image_b','label']])
                    for k,m in masks.items():
                        part=pred.loc[m]
                        pos=int(part.label.sum())
                        assert 0<pos<len(part)
                        output.append(dict(view=v,mode=mode,fold=fold,seed=seed,panel=k,n=len(part),pos=pos,neg=len(part)-pos,auc=roc_auc_score(part.label,part.score)))
    a=pd.DataFrame(output)
    comp=a.groupby(['view','mode','panel']).auc.mean().unstack()
    print(comp.round(5).to_string())
    if set(views)==set('ABCDEFG'):
        for source in ['results','soft/results']:
            sub=pd.read_csv(D/source/'by_fold.csv')
            sub=sub[sub.scenario=='at_least_one_unseen']
            joined=sub.merge(a[a.panel=='all'],on=['view','mode','fold','seed'],suffixes=('_reference','_check'),validate='one_to_one')
            assert len(joined)==len(sub) and np.allclose(joined.auc_reference,joined.auc_check)
        a.to_csv(D/'results/cross_auc.csv',index=False,encoding='utf-8-sig')
        comp.to_csv(D/'results/cross_auc_mean.csv',encoding='utf-8-sig')
if __name__=='__main__':collect(sys.argv[1] if len(sys.argv)>1 else 'ABCDEFG')
