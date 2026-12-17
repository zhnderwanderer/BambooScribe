"""Format results with the matched baseline, decompose changes by title without any model selection."""
import pandas as pd,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
def read(file):
    return pd.read_csv(D/file,float_precision='round_trip',keep_default_na=False)
labels={'baseline':'原版，减均值并分块 L2','no_center':'只去掉中心化','no_l2':'只去掉分块 L2','neither':'两项都去掉'}
s=read('summary.csv').set_index('method').loc[list(labels)]
g=read('group_breakdown.csv')
seed=read('by_seed.csv').set_index(['method','seed'])
panels=read('panels.csv').set_index(['method','panel'])
old=read('../l2_ablation/summary.csv').set_index('method').loc['raw']
assert np.allclose(s.loc['baseline'].values,old.values,rtol=0,atol=1e-12)
for name in s.index:
    q=g[g.method==name]
    assert np.isclose(q.hits_all_seeds.sum()/q.n_predictions.sum(),s.loc[name,'cross_unseen_recall'])
for name in ['cross_seen','both_unseen','cross_both_unseen']:
    s[name+'_acc']=panels.xs(name,level='panel').acc
s['same_title_recall']=(1200*panels.xs('unseen',level='panel').recall-314*s.cross_unseen_recall)/886
s['both_negative']=panels.xs('both_unseen',level='panel').tnr
s['one_negative']=(1200*s.unseen_tnr-327*s.both_negative)/873
for m,v in s.iterrows():
    assert np.isclose(v.unseen_acc,(v.same_title_recall*886+v.cross_unseen_recall*314+v.unseen_tnr*1200)/2400)
fields={'unseen_acc':'未见组准确率','cross_unseen_acc':'跨篇未见准确率','cross_unseen_ba':'跨篇未见平衡准确率','cross_unseen_recall':'跨篇未见同组召回率',
        'unseen_tnr':'未见异组判对率','one_negative':'仅一端未见异组判对率','both_negative':'双未见异组判对率','same_title_recall':'同篇未见同组召回率','both_unseen_acc':'双未见准确率','both_unseen_ba':'双未见平衡准确率',
        'cross_both_unseen_acc':'跨篇双未见准确率','cross_both_unseen_ba':'跨篇双未见平衡准确率','seen_acc':'已见组准确率',
        'cross_seen_acc':'跨篇已见准确率','cross_seen_recall':'跨篇已见同组召回率','cross_seen_ba':'跨篇已见平衡准确率',
        'unseen_auc':'未见 AUC','cross_unseen_auc':'跨篇未见 AUC'}
disp=s[list(fields)].copy()
for k in fields:
    disp[k]=disp[k].map(lambda v:f'{v:.5f}' if k.endswith('auc') else f'{v:.2%}')
disp.index=disp.index.map(labels)
disp.rename(columns=fields).to_csv(D/'comparison_zh.csv',encoding='utf-8-sig',index_label='岭回归输入变换')
changes=[]
for k in list(labels)[1:]:
    d=100*(seed.loc[k]-seed.loc['baseline'])
    d.loc['mean']=d.mean()
    d.insert(0,'method',k)
    changes.append(d)
    print(d[['method','unseen_acc','cross_unseen_acc','cross_unseen_ba','cross_unseen_recall','both_unseen_ba','cross_both_unseen_ba']].round(4).to_string())
pd.concat(changes).to_csv(D/'deltas_pp.csv',encoding='utf-8-sig')
pd.concat([read(path) for path in D.glob('?/audit_*.csv')]).sort_values(['fold','seed','method']).to_csv(D/'thresholds.csv',index=False)
diff=s.subtract(s.loc['baseline'])
cnt=pd.DataFrame({'same_title_positive_gain':diff.same_title_recall*886,
                  'cross_title_positive_gain':diff.cross_unseen_recall*314,
                  'cross_title_negative_gain':diff.unseen_tnr*1200,
                  'total_gain':diff.unseen_acc*2400})
assert np.allclose(cnt.iloc[:,:3].sum(axis=1),cnt.total_gain)
cnt['one_unseen_negative_gain']=diff.one_negative*873
cnt['both_unseen_negative_gain']=diff.both_negative*327
assert np.allclose(cnt.iloc[:,-2:].sum(axis=1),cnt.cross_title_negative_gain)
cnt.to_csv(D/'change_correct_counts.csv',index_label='method')
print(cnt.round(3).to_string())
print(disp.T.to_string())

