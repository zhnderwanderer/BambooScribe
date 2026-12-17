"""Build an offline comparison once audit, replay and the pair-level diagnostics pass."""
from pathlib import Path
import argparse,html,json,os
for name in ('OPENBLAS','MKL','OMP','NUMEXPR'): os.environ[name+'_NUM_THREADS']='1'
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
R=D/'results'
UN='at_least_one_unseen'
M=['locked','search']
TITLE={'A':'原图','B':'统一背景','C':'局部光照校正','D':'墨迹居中','E':'墨色标准化','F':'光照 + 去背景 + 居中'}
NOTES={'A':'按原图边缘的中位灰度补边，等比缩放。灰度图和二值图都进入模型。','B':'每张原图用大津法找暗像素，保留暗像素的原始灰度，其余置为 224。','C':'避开墨迹及其一圈邻域，估计局部底色，将局部亮度校正到灰度 224。高斯核标准差为 8 个原图像素。','D':'以全部暗像素的外接框为中心，长边约占方形画布的 80%，等比缩放。画布内保留原有简面。','E':'用每张图暗像素的第 5 和第 95 百分位把灰度线性映射到 40 和 132，上限截在原分割阈值，不改背景。','F':'用原图的暗像素范围，先校正光照，再统一背景，最后按墨迹框居中。不叠加 E。'}
MODE={'locked':'固定原特征组合','search':'重新选择特征'}
def fmt(v):return f'{v:.2%}'
def num(v):return f'{v*100:+.2f}'.replace('-','−')
def load(n):return pd.read_csv(R/(n+'.csv'),encoding='utf-8-sig')
def tab(head,body,cap=''):
    return '<div class="scroll"><table>'+('<caption>'+cap+'</caption>' if cap else '')+'<thead><tr>'+''.join('<th>'+h+'</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in body)+'</tbody></table></div>'
def label(v):return f'<b>{v}</b>　{TITLE[v]}'
def meter(val):
    width=abs(val*100)/6*49
    lo=50-min(width,49) if val<0 else 50
    return f'<span class="meter"><i style="width:{min(49,width):.3f}%;left:{lo:.3f}%;background:{"#aa452e" if val<0 else "#087466"}"></i></span><span class="chg">{num(val)}</span>'
def report(strict):
    s=load('summary')
    views=sorted(s.view.unique())
    status=''
    if strict:
        audit=load('audit'); rr=load('replay')
        assert len(audit)==108 and audit.archive_verified.all() and audit.threshold_file.all()
        assert len(rr)==216 and rr['changes'].sum()==0 and rr.n.sum()==388800 and rr.max_score_diff.max()<1.e-8
        assert len(views)==6 and len(s)==48 and s.seeds.eq(3).all()
        status=f'复算了 {len(audit)} 个分类器的 {rr.n.sum():,} 条验证和测试分数。最大绝对偏差 {rr.max_score_diff.max():.2g}，分类判定变化 {int(rr["changes"].sum())} 条。'
    else: status='训练中，以下是已完成版本的临时结果。'
    metrics=load('diagnostics').set_index(['mode','scenario','view'])
    cuts=s.set_index(['mode','comparison','scenario','view'])
    folds=load('fold_means').set_index(['mode','scenario','view','fold'])
    seeds=load('by_seed').set_index(['mode','comparison','scenario','view','seed'])
    slip=load('slip_summary').set_index(['mode','comparison','scenario','view','metric'])
    groups=load('group_deletion')
    def pick(m,v):return metrics.loc[(m,UN,v)]
    def seen(m,v):return metrics.loc[(m,'seen',v)]
    def both(m,v):return cuts.loc[(m,'both_possible','both_unseen',v)]
    def row(m,v):
        a=pick(m,v)
        return [label(v),fmt(seen(m,v).acc),'<strong>'+fmt(a.acc)+'</strong>',meter(a.delta_acc) if v!='A' else '基准',fmt(both(m,v).ba),fmt(1-a.specificity),fmt(a.diff_title),f'{a.mean_fold_auc:.4f}']
    def headline(m):
        return tab(['图像输入','两端组已见','至少一端组未见','比原图变化（百分点）','两端组未见 BA','异组误认率','跨篇召回率','平均 AUC'],[row(m,v) for v in views])
    def subtype(m):
        rows=[]
        for v in views:
            a=pick(m,v)
            rows.append([label(v),fmt(a.same_slip),fmt(a.same_title_diff_slip),fmt(a.diff_title),fmt(a.specificity),fmt(a.different_slips_ba),fmt(a.different_titles_ba),fmt(a.cross_four_groups_ba)])
        return tab(['图像输入','同简召回','同篇异简召回','跨篇召回','异组判对率','只看异简 BA','只看跨篇 BA','四组跨篇 BA'],rows)
    def robust(m):
        rows=[]
        for v in views:
            if v=='A':continue
            entry=slip.loc[(m,'all',UN,v,'acc')]
            a=groups[(groups.view==v)&(groups['mode']==m)&(groups.scenario==UN)]
            def deltas(seed):
                return num(seeds.loc[(m,'all',UN,v,seed)].acc-seeds.loc[(m,'all',UN,'A',seed)].acc)
            rows.append([label(v)]+[num(folds.loc[(m,UN,v,f)].delta_ba) for f in 'ABC']+[' / '.join(deltas(t) for t in [42,123,2026]),num(entry.min_after_delete)+' 至 '+num(entry.max_after_delete),num(a.delta_ba.min())+' 至 '+num(a.delta_ba.max())])
        return tab(['图像输入','留出轮 1','留出轮 2','留出轮 3','三个种子的准确率变化','逐简删除后准确率变化','逐组删除后 BA 变化'],rows)
    headline_lines=[]
    for m in M:
        for v in views:
            a=pick(m,v)
            headline_lines.append([MODE[m],v,TITLE[v],fmt(seen(m,v).acc),fmt(a.acc),round(100*a.delta_acc,4),fmt(both(m,v).ba),fmt(1-a.specificity),fmt(a.diff_title),fmt(a.different_slips_ba),fmt(a.different_titles_ba),fmt(a.cross_four_groups_ba),round(a.mean_fold_auc,6)])
    pd.DataFrame(headline_lines,columns=['融合方式','版本','处理','两端组已见准确率','至少一端组未见准确率','未见相对原图变化（百分点）','两端组未见平衡准确率','未见异组误认率','未见同组跨篇召回率','异简平衡准确率','跨篇平衡准确率','四组跨篇平衡准确率','轮次及种子平均AUC']).to_csv(R/'comparison_zh.csv',index=False,encoding='utf-8-sig')
    best=max(views,key=lambda v:pick('locked',v).acc)
    ab=pick('locked','A')
    title='原图与预处理的留组对照'
    hero=f'原图 {fmt(ab.acc)}'
    if 'F' in views:
        af=pick('locked','F')
        hero+=f'，组合处理 {fmt(af.acc)}'
    bestline=f'固定特征组合时，至少一端组未见的最高准确率来自 {best} 版{TITLE[best]}，为 {fmt(pick("locked",best).acc)}。'
    extra=(D/'interpretation.txt').read_text(encoding='utf-8-sig').strip() if strict and (D/'interpretation.txt').is_file() else ''
    desc=''.join('<p>'+html.escape(line)+'</p>' for line in extra.splitlines() if line)
    desc=desc or '<p>'+bestline+'</p>'
    qc=''
    if (D/'qc/summary.csv').exists():
        qc='<a href="qc/summary.csv">图像质量统计</a>'
    supplement=''
    extra_dir=D/'soft'
    if strict and (extra_dir/'results/replay.csv').is_file():
        gr=pd.read_csv(extra_dir/'results/replay.csv').query("view=='G'")
        ga=pd.read_csv(extra_dir/'results/audit.csv').query("view=='G'")
        assert len(ga)==18 and ga.archive_verified.all() and ga.threshold_file.all()
        assert len(gr)==36 and gr.n.sum()==64800 and gr.changes.sum()==0 and gr.max_score_diff.max()<1.e-8
        status+=f' 补充组 G 的 18 个分类器另外复算 64,800 条，判定变化 0 条。'
        soft=pd.read_csv(extra_dir/'results/diagnostics.csv').set_index(['mode','scenario','view'])
        more=[]
        for m in M:
            assert np.isclose(soft.loc[m,UN,'A'].acc,pick(m,'A').acc)
            for v in 'ABG':
                b=(soft if v=='G' else metrics)
                z=b.loc[m,UN,v]
                more.append([MODE[m],label(v) if v!='G' else '<b>G</b>　渐进弱化背景',fmt(b.loc[m,'seen',v].acc),fmt(z.acc),num(z.delta_acc),fmt(1-z.specificity),fmt(z.diff_title),fmt(z.different_titles_ba),f'{z.mean_fold_auc:.4f}'])
        more_table=tab(['融合方式','图像输入','已见准确率','未见准确率','相对原图（百分点）','异组误认率','跨篇召回率','跨篇 BA','平均 AUC'],more)
        overlap=json.loads((extra_dir/'mask_summary.json').read_text('utf8'))
        supplement=f"""<h2>补充实验　给浅色边缘留出空间</h2>
<p>看到组合处理会改变笔画边缘后，增加了一个探索性版本 G。保留原始暗像素和周围 1.5 像素的灰度。从 1.5 到 5 像素逐渐减弱背景，5 像素以外混入 85% 的统一灰底。字形尺寸和位置不变。</p>{more_table}
<p class="note">二次分割与 A 原图前景的交并比中位数，B 为 {overlap['iou_B']:.3f}，G 为 {overlap['iou_G']:.3f}。G 也保留了更多近邻背景纹理，不能将 B 与 G 的差完全归因于笔锋。这个版本是在看到部分主实验结果后增加的。</p>
<nav><a href="soft/examples.html">查看原图、硬阈值和渐进处理</a><a href="soft/results/summary.csv">补充指标</a><a href="soft/results/replay.csv">补充复算</a></nav>"""
    ranking=''
    if strict and (R/'cross_auc_mean.csv').exists():
        rankings=load('cross_auc_mean').set_index(['view','mode'])
        rankingrows=[]
        for v in sorted(rankings.index.get_level_values(0).unique()):
            rankingrows.append([label(v) if v!='G' else '<b>G</b>　渐进弱化背景（补充）']+[f'{rankings.loc[(v,m),p]:.4f}' for p in ['different_titles','four_groups'] for m in M])
        ranking='<h3>跨篇字对的排序能力</h3><p>召回率取决于验证集选定的阈值。AUC 则看正对得分能否排在负对前面，无须选定分类阈值。下表只看至少一端组未见的跨篇字对，先在每轮及每个种子内分别算 AUC，再等权平均。</p>'+tab(['图像输入','跨篇 · 固定特征','跨篇 · 重选特征','四组跨篇 · 固定特征','四组跨篇 · 重选特征'],rankingrows)+'<a href="results/cross_auc.csv">查看逐轮跨篇 AUC</a>'
    template="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>简牍字图预处理实验 | BambooScribe</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f6f1;color:#162f2c;font:16px/1.65 "Microsoft YaHei UI",system-ui,sans-serif}main{max-width:1270px;margin:auto;padding:38px 4vw 72px}
h1,h2,h3,.lead{line-height:1.35}h1{font-size:clamp(28px,3.3vw,42px);letter-spacing:.02em;margin:.3em 0 .6em}h2{font-size:23px;margin:2em 0 .4em}h3{font-size:18px}
.lead{font-size:clamp(21px,2.6vw,34px);font-weight:650}section{background:#e1eee8;border-left:4px solid #087466;padding:19px 25px;margin:24px 0 16px}
small,.note{color:#45605a;font-size:14px}section p{margin:.55em 0}header{letter-spacing:.14em;color:#1c6257;font-weight:650;font-size:14px}
nav{display:flex;gap:18px;flex-wrap:wrap;margin:10px 0}a{color:#03675c;font-weight:600;text-underline-offset:4px}
table{font-variant-numeric:tabular-nums;font-size:14px;border-collapse:collapse;width:100%;white-space:nowrap;background:white}
td,th{padding:11px 10px;border-bottom:1px solid #dbe2dc;text-align:right}th{font-size:13px;font-weight:600;background:#214c44;color:white}
td:first-child,th:first-child{text-align:left}tr:nth-child(1){background:#f1f5f1}tbody tr:hover{background:#e6f2ee}b,strong{color:#00675c}
.scroll{overflow-x:auto;margin:15px 0}.meter{display:inline-block;width:80px;height:11px;margin:0 5px;position:relative;background:linear-gradient(90deg,transparent 49%,#82968e 49%,#82968e 51%,transparent 51%)}i{position:absolute;height:9px;top:1px}
.chg{display:inline-block;width:54px}details{background:white;padding:12px 17px;margin:12px 0;border:1px solid #d8dfd9;border-radius:5px}summary{cursor:pointer;font-weight:600}
dl{display:grid;grid-template-columns:minmax(175px,23%) 1fr;gap:12px 18px}dt{font-weight:600}dd{margin:0}footer{margin-top:38px;border-top:1px solid #b8c5bf;padding-top:20px}
@media(max-width:650px){main{padding:22px 14px}section{padding:12px 15px}dl{display:block}dd{margin:2px 0 12px}}
@media print{body{background:#fff}main{padding:0}nav{display:none}td,th{font-size:10px;padding:5px}.meter{display:none}table,section{break-inside:avoid}details>*{display:block}}
</style><main>"""
    text=template+f"""<header>BAMBOOSCRIBE　/　CHUBS-15K　/　2026.12.16</header>
<h1>{title}</h1>
<p>用旧版 15,000 张简牍字图，检验保留笔画灰度、校正简面亮度和调整字形位置，会怎样影响模型判断两个字是否属于同一候选书手组。</p>
<nav><a href="examples.html">查看六版字图</a><a href="results/comparison_zh.csv">中文汇总表</a><a href="results/summary.csv">原始指标</a><a href="results/by_fold.csv">分轮明细</a>{qc}</nav>
<section><div class="lead">{hero}</div>{desc}<small>上方数字为固定原特征组合时，至少一端组未见条件下的准确率。每个版本都重训。</small></section>
<h2>01　单独看图像处理带来的变化</h2>
<p>固定原来各轮的 16 项特征公式。每版都重新提取图像特征、训练 ArcFace 投影及融合分类器，并用对应验证集重新确定阈值。</p>
{headline('locked')}
<p class="note">两端组已见、至少一端组未见共用相同的 2,400 对。两端组均未见只覆盖 1,527 对，其中 1,200 正对、327 负对，使用正负两类召回率的平均值（BA）。后三列均按至少一端组未见计算。异组误认率越低越好，AUC 是各轮各随机种子分别计算后的均值。</p>
<h2>02　允许每个版本重新选择特征</h2>
<p>每轮只用三个种子对应的训练数据，从 1,953 项候选表达式中重新选择 16 项。与上一表对照，可以看出换了图像输入后，重新选特征是否改变判断。</p>
{headline('search')}
<h2>03　同简、同篇和跨篇</h2>
<p>1,200 个正对里，529 对来自同简，357 对同篇异简，314 对跨篇。1,200 个负对全都跨篇。去除同简样本后仍可检查模型对不同简的辨别力。</p>
{subtype('locked')}
<p class="note">只看异简使用 671 个正对，只看跨篇使用 314 个正对，两者均保留所有 1,200 个负对。跨篇正对只来自尹至、皇门、管仲、筮法四个候选组，四组跨篇一列将负对也限制在这四组内，剩 {int(ab.cross_four_groups_neg_n)} 对。以上均为至少一端组未见。</p>
<details><summary>重新选特征后的同简、同篇和跨篇指标</summary>{subtype('search')}</details>
{ranking}<h2>04　结果是否集中在个别轮次或少数简</h2>
<p>下表给出相对各自原图版本的变化，单位是百分点。留出轮列为各轮未见组的平衡准确率变化。删除列每次从测试结果中移走涉及一支简或一个组的所有字对，报告最小和最大变化，不重新训练。这个范围反映敏感性，不能当作置信区间。</p>
{robust('locked')}
<details><summary>重新选特征后的稳定性</summary>{robust('search')}</details>
{supplement}<h2>05　原定六版做了什么</h2>
<dl>{''.join('<dt>'+label(v)+'</dt><dd>'+NOTES[v]+'</dd>' for v in views)}</dl>
<p class="note">处理只用单张图像的信息。灰度图等比缩放补边到 224 × 224 后重新做大津法分割，传统特征另用各版本原尺寸 PNG。暗色裂纹可能被保留，浅色笔锋可能被删掉。掩膜差异不能直接解释成真实笔画损失。</p>
<h2>06　训练与复核</h2>
<p>11 个候选组分三轮整组留出，训练和验证仅使用另外的组，训练图像分别为 6,799、6,955 和 7,302 张。原测试清单覆盖 1,429 张图、87 支简。组已见只表示训练集中有该组其他简的样本，测试简在所有训练和验证中均未出现。</p>
<p>每轮使用随机种子 42、123、2026。DINOv2-small 权重保持冻结，重新提取九组特征。ArcFace 各块减训练均值后做 L2 归一化，投影维度 64，训练 10 轮。训练字对的监督特征按简做五折交叉拟合，同时排除两端所在的折。逻辑回归阈值取验证集约登指数最大值，并列时取较高阈值。</p>
<p>每个字对在符合条件的轮次中先平均判定是否正确，再对字对和种子等权平均。分轮 AUC 单独计算。这个对照用已知组别划分统计条件，无法直接用作未知样本的路由规则。</p>
<p>组别来自旧版候选标签，篇号和候选组相关。整组留出也会带走相应篇目，无法把书手变化与篇目、载体、成像差异完全分开。各方案共享测试题，最高分只作探索性比较。</p>
<footer><strong>{status}</strong><nav><a href="results/by_seed.csv">种子明细</a><a href="results/contributions.csv">各类字对贡献</a><a href="results/cross_groups.csv">跨篇四组</a><a href="results/slip_summary.csv">逐简删除</a><a href="results/audit.csv">阈值核查</a>{'<a href="results/replay.csv">复算核查</a>' if strict else ''}</nav></footer></main></html>"""
    path=D/('index.html' if strict else 'interim.html')
    path.write_text(text,encoding='utf-8');print(path)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--partial',action='store_true')
    report(not ap.parse_args().partial)
