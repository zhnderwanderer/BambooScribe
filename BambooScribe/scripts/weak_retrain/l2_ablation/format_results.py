from pathlib import Path
import pandas as pd
import numpy as np

D=Path(__file__).resolve().parent
def read(p):return pd.read_csv(D/p,float_precision='round_trip')
s=read('summary.csv').set_index('method')
zs=read('by_seed.csv').set_index(['method','seed'])
h=read('group_breakdown.csv')
prev=pd.read_csv(D.parent/'centering_study/summary.csv').set_index('method')
for name in ('a0','a100'):
    assert np.allclose(s.loc[name].values,prev.loc[name].values,rtol=0,atol=1.e-12)
for name in s.index:
    q=h[h.method==name]
    assert np.isclose(q.hits_all_seeds.sum()/q.n_predictions.sum(),s.loc[name,'cross_unseen_recall'])
labels={'a0':'仅分块 L2','raw':'直接拼接','center_only':'仅减均值','a100':'减均值再分块 L2'}
names={'unseen_acc':'未见组准确率','cross_unseen_acc':'跨篇未见准确率','cross_unseen_ba':'跨篇未见平衡准确率','cross_unseen_recall':'跨篇未见同组召回率','unseen_tnr':'未见异组判对率','both_unseen_ba':'双未见平衡准确率','cross_both_unseen_ba':'跨篇双未见平衡准确率','seen_acc':'已见组准确率','cross_seen_recall':'跨篇已见同组召回率','cross_seen_ba':'跨篇已见平衡准确率','unseen_auc':'未见 AUC','cross_unseen_auc':'跨篇未见 AUC'}
disp=s[list(names)].copy()
for k in names:
    disp[k]=disp[k].map(lambda v:f'{v:.5f}' if k.endswith('auc') else f'{v:.2%}')
disp.index=disp.index.map(labels)
disp.rename(columns=names).to_csv(D/'comparison_zh.csv',encoding='utf-8-sig',index_label='投影前变换')
d=100*(zs.loc['raw']-zs.loc['a0'])
d.loc['mean']=d.mean()
print(d.T.round(4).to_string())
d.to_csv(D/'deltas_pp.csv',encoding='utf-8-sig')
pd.concat([read(p) for p in D.glob('?/audit_*.csv')]).sort_values(['fold','seed','method']).to_csv(D/'thresholds.csv',index=False)

