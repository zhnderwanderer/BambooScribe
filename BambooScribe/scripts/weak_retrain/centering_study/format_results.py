from pathlib import Path
import pandas as pd, numpy as np
D=Path(__file__).resolve().parent
def csv(n):
    return pd.read_csv(D/n,encoding='utf-8-sig',float_precision='round_trip')
s=csv('summary.csv').set_index('method')
seed=csv('by_seed.csv').set_index(['method','seed'])
g=csv('group_breakdown.csv')
zh={'a0':'α = 0，仅 L2','a25':'α = 0.25','a50':'α = 0.50','a75':'α = 0.75','a100':'α = 1，完全中心化','dual_lr':'双分支，特征拼接','dual_avg':'双分支，概率平均'}
names={'unseen_acc':'未见组准确率','cross_unseen_acc':'跨篇未见准确率','cross_unseen_ba':'跨篇未见平衡准确率','cross_unseen_recall':'跨篇未见同组召回率','unseen_tnr':'未见异组判对率','both_unseen_ba':'双未见平衡准确率','cross_both_unseen_ba':'跨篇双未见平衡准确率','seen_acc':'已见组准确率','cross_seen_recall':'跨篇已见同组召回率','cross_seen_ba':'跨篇已见平衡准确率','unseen_auc':'未见 AUC','cross_unseen_auc':'跨篇未见 AUC'}
z=s[list(names)].copy()
for k in names:
    z[k]=z[k].map(lambda v:f'{v:.5f}' if k.endswith('auc') else f'{v:.2%}')
z.index=z.index.map(zh)
z.rename(columns=names).to_csv(D/'comparison_zh.csv',encoding='utf-8-sig',index_label='方法')
for name in s.index:
 q=g[g.method==name]
 assert np.isclose(q.hits_all_seeds.sum()/q.n_predictions.sum(),s.loc[name,'cross_unseen_recall'])
dfs=pd.concat([pd.read_csv(p) for p in D.glob('?/audit_*.csv')])
assert len(dfs)==63 and (dfs[dfs.method.isin(['a0','a100'])].flips==0).all()
dfs.sort_values(['fold','seed','method']).to_csv(D/'thresholds.csv',index=False,encoding='utf-8-sig')
print(z.to_string())
for a in ['unseen_acc','cross_unseen_acc','cross_unseen_ba','cross_unseen_recall']:
 t=100*seed[a].unstack()
 print(a,t.sub(t.loc['a0']).round(2).to_string())

