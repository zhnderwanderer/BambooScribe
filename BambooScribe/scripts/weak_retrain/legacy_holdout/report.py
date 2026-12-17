"""Short Chinese report, diagnostics and portable supplementary archive."""
from pathlib import Path
import zipfile,hashlib
import pandas as pd
from decimal import Decimal,ROUND_HALF_UP
D=Path(__file__).resolve().parent
def read(name):return pd.read_csv(D/(name+'.csv'))
def fmt(v):return str(Decimal(str(round(v*100,8))).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))
def pct(v):return fmt(v)+'%'
def main():
    t=read('summary').set_index(['comparison','scenario'])
    original,known,unknown=(t.loc['all',s] for s in ['published','seen','at_least_one_unseen'])
    pair_known,both=(t.loc['both_possible',s] for s in ['seen','both_unseen'])
    by=read('by_fold').groupby(['fold','scenario']).mean(numeric_only=True)
    counts=read('folds')
    replay=read('replay')
    assert len(replay)==18 and replay.changes.sum()==0
    detail=[]
    for row in counts[counts.partition=='train'].itertuples():
        a,b,c=[by.loc[row.fold,s] for s in ['seen','at_least_one_unseen','both_unseen']]
        detail.append('| '+row.fold+' | '+row.excluded_groups.replace(' | ','、')+' | '+str(row.images)+' | '+pct(a.ba)+' | '+pct(b.ba)+' | '+pct(c.ba)+' |')
    tests=[]
    for n,r in [('旧版公开结果',original),('重训后两端组均已见',known),('重训后至少一端组未见',unknown)]:
        tests.append('| '+n+' | '+' | '.join(pct(v) for v in [r.acc,r.far,r.frr,r.same_title_recall,r.cross_title_recall])+' |')
    table=read('by_seed')
    scores=table[table.comparison=='all'].pivot(index='seed',columns='scenario',values='acc')
    seeds=['| '+str(s)+' | '+' | '.join(pct(r[k]) for k in ('published','seen','at_least_one_unseen'))+' |' for s,r in scores.iterrows()]
    report=f"""# 旧版 15,000 张图能否泛化到没见过的书手组？

使用旧版 11 个候选组和原测试 2,400 对，复核 ArcFace 融合主模型。原划分按简隔离，训练、验证、测试分别为 10,528、2,236、2,236 张。所有测试候选组和 30 个测试篇号都出现过在训练集中。原有测试不包含整组未见的字对。原模型分数来自 [85ec070 的结果](https://github.com/zhnderwanderer/BambooScribe/tree/85ec07059a6953d50489d561a9f388fc26faa26b/BambooScribe/results/arc15k)，三次分别答对 2,262、2,266、2,256 对。

**同一道题，训练见过两端所属组时平均准确率为 {pct(known.acc)}，至少一端所属组没见过时为 {pct(unknown.acc)}，相差 {fmt(known.acc-unknown.acc)} 个百分点。**

## 同样的 2,400 对

| 条件 | 准确率 | 异组误认率 | 同组漏判率 | 同篇正对召回率 | 跨篇正对召回率 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(tests)}

每道题只在满足指定条件的模型之间平均判定是否正确，再等权平均全部题目和三个种子。每套题 1,200 个正对、1,200 个负对，涉及 1,429 张图、87 支简。三次留组训练只用于分解泛化差异，部署时不使用组别选择模型。

| 随机种子 | 旧版原模型 | 两端组已见 | 至少一端组未见 |
|---|---:|---:|---:|
{chr(10).join(seeds)}

## 两端所属组都未见的严格对照

原测试中有 1,200 个正对和 327 个负对可以在同一轮把两端所属组同时留出。只用这 1,527 道相同题，按正负类召回率各占一半计算平衡准确率。两端组均见过为 **{pct(pair_known.ba)}**，两端组均未见为 **{pct(both.ba)}**。其余 873 个负对来自不同轮的留出组，未计入这项严格对照。

| 轮次 | 整组留出的候选组 | 保留训练图 | 两端均见 BA | 至少一端未见 BA | 两端均未见 BA |
|---|---|---:|---:|---:|---:|
{chr(10).join(detail)}

各行的题目构成不同，轮次表仅作分解。上文的等权结果用同一批题按字对配对，不能简单地把表中三行相加取平均。

## 方法和局限

- 按训练图数大致均分 11 组，每组整组留出一次。训练和验证都移除留出组，保留原版按简划分的全部测试题。每轮以原方法重新配出 15,000 个训练对和 1,200 个验证对。模型看不到书手组号和篇号作为预测输入。
- 三轮各跑 42、123、2026 三个随机种子，重训 ArcFace 投影和岭回归响应模型。在按简五折交叉拟合的训练数据上重新选 16 项特征，拟合逻辑回归，阈值只用当轮保留组的验证对确定。使用旧发布包的固定 DINOv2 和轮廓缓存。9 个分类器的验证和测试预测均已从归档特征重算，判定变化 {int(replay.changes.sum())} 条。
- 重新划分的是候选组，真实书手未独立鉴定。一个篇号只对应一个组，整组移除也会移除对应篇目。原题只按是否同篇判定即可达到 86.92%，由训练篇号查组可达 100%。因此，无法用此实验单独区分新篇、采集条件与新书手的影响。
- 此为事后诊断，沿用原有模型设计和测试样本，只有一种三轮划分。只重训了 ArcFace 融合主模型。其结果不可直接等同于 6,749 张版测试 9,800 张版时的准确率。

[逐对判定](pair_audit.csv) · [按种子汇总](by_seed.csv) · [按留出组汇总](by_fold.csv) · [正对分组明细](by_positive_group.csv) · [分区计数](folds.csv) · [复验](replay.csv)

将补充包中的 legacy_holdout 目录置于此前完整版重训包根目录。在该根目录执行以下命令。原参考分数已经附在 reference 下，需要重新提取时运行 reference/recover.py 并用 --repo 指定含原提交的本地仓库。

~~~powershell
python -B legacy_holdout/prepare_classic.py
python -B legacy_holdout/fit.py A
python -B legacy_holdout/fit.py B
python -B legacy_holdout/fit.py C
python -B legacy_holdout/analyze.py
python -B legacy_holdout/report.py
~~~
"""
    (D/'README.md').write_text(report.replace('都出现过在训练集中','都在训练集中出现过'),encoding='utf8')
    out=D.parent/'deliverables'/'BambooScribe-15k-holdout.zip'
    files=[p for p in D.rglob('*') if p.is_file() and p.suffix in ('.py','.csv','.md','.pt','.json','.joblib')]
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        for f in sorted(files):archive.write(f,f.relative_to(D.parent))
    with zipfile.ZipFile(out) as archive:assert archive.testzip() is None
    print(out,out.stat().st_size)
if __name__=='__main__':main()
