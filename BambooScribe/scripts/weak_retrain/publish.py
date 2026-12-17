"""Create offline Chinese tables from verified pair-level scores."""
from pathlib import Path
import csv, sys, json, html
import numpy as np
import pandas as pd
from decimal import Decimal,ROUND_HALF_UP
from score_report import DS, ROOT, OUT, TAGS, prefix, load
from itertools import combinations
NUM={'mined':'914','propagated':'6,749','merged':'9,800'}
NAME={'mined':'文献例字','propagated':'文献同简扩展','merged':'历史匹配合并'}
ARC='fusion_16_lr'
SVM='efe_16_svm'
METHODS=[ARC,'wang','mdr',SVM]
def nfmt(v):
    return str(Decimal(str(round(v*100,9))).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))
def pct(v):return nfmt(v)+'%'
def table(titles,rows,cls=''):
    head='<thead><tr>'+''.join('<th scope="col">'+s+'</th>' for s in titles)+'</tr></thead>'
    body=''.join('<tr><th scope="row">'+row[0]+'</th>'+''.join('<td>'+v+'</td>' for v in row[1:])+'</tr>' for row in rows)
    return '<div class="scroll"><table class="'+cls+'">'+head+'<tbody>'+body+'</tbody></table></div>'
def ref_compare(t):
    p=ROOT/'release_reference/deliverables/cross_scores.csv'
    if not p.exists():return
    ref=pd.read_csv(p)
    key=['dataset','model','seed','panel']
    u=t[key+['acc','auc']].merge(ref[key+['acc','auc']],on=key,validate='one_to_one',suffixes=('_local','_release'))
    assert len(u)==54
    u['delta']=u.acc_local-u.acc_release
    u.to_csv(OUT/'contour_comparison.csv',encoding='utf-8-sig',index=False)

def run():
    rd=lambda name:pd.read_csv(OUT/(name+'.csv'),float_precision='round_trip')
    sc=rd('cross_scores');x=rd('cross_checks');pairs=rd('pairs');hist=rd('scores')
    bg=rd('background');feat=rd('feature_overlap')
    assert len(sc)==72 and len(hist)==48 and len(bg)==9
    ref_compare(sc)
    slices=sc.set_index(['model','dataset','panel','seed'],verify_integrity=True)
    tests=x.set_index(['model','dataset','panel','seed','scenario'],verify_integrity=True)
    stats=sc.groupby(['model','dataset','panel']).agg(n_seeds=('seed','size'),mean_acc=('acc','mean'),sd_acc=('acc','std'),mean_auc=('auc','mean'),sd_auc=('auc','std'))
    stats.to_csv(OUT/'averages.csv',encoding='utf-8-sig')
    ave=lambda d,p,m=ARC:stats.loc[(m,d,p)]
    def plotcell(value,win=False):
        return f'<span class="{"top" if win else ""}">{value}</span>'
    dataset=[];matrix=[]
    for p in DS+['own']:
        for metric in ('acc','auc','cross_title','drop_AB','cross_slip'):
            part=[]
            for d in DS:
                test=d if p=='own' else p
                vals=[]
                for m in METHODS:
                    r=slices.loc[(m,d,test,42)]
                    v=r[metric] if metric in ('acc','auc') else tests.loc[(m,d,test,42,metric),'ba']
                    vals.append(v)
                    if metric=='acc':
                        k=lambda key:tests.loc[(m,d,test,42,key),'ba']
                        row=dict(训练数据=NAME[d],训练版图数=NUM[d].replace(',',''),测试题=NAME[test] if p!='own' else '各自测试',模型=TAGS[m],随机种子=42,答对数=int(r.correct),总对数=int(r.n),准确率=pct(v),AUC=round(r.auc,6),跨篇平衡准确率=pct(k('cross_title')),异简平衡准确率=pct(k('cross_slip')),去掉史AB争议对后平衡准确率=pct(k('drop_AB')),误认率=pct(r.far),漏认率=pct(r.frr))
                        if p!='own':dataset.append(row)
                part.append(vals)
            best=np.max(part,axis=0)
            rows=[[NAME[d]+' · '+NUM[d]]+[plotcell(f'{u:.4f}' if metric=='auc' else pct(u),p!='own' and u==b) for u,b in zip(vals,best)] for d,vals in zip(DS,part)]
            hidden='' if p=='mined' and metric=='acc' else ' hidden'
            matrix.append(f'<div data-view="{p}-{metric}"{hidden}>'+table(['训练数据',*(TAGS[m] for m in METHODS)],rows)+'</div>')
    pd.DataFrame(dataset).to_csv(OUT/'comparison.csv',encoding='utf-8-sig',index=False)
    group_rows=[];baseline_rows=[];history=[];checks=[];impact=[]
    for d in DS:
        mean=ave(d,'mined')
        group_rows.append([NAME[d],*[pct(ave(d,p).mean_acc)+' <small>± '+nfmt(ave(d,p).sd_acc)+'</small>' for p in DS]])
        r=pairs[(pairs.dataset==d)&(pairs.panel=='test')].iloc[0]
        g=bg[(bg.dataset==d)&(bg.panel==d)].iloc[0]
        baseline_rows.append([NUM[d],str(r.images)+' / '+str(r.slips),f'{r.same_article:,} / 1,200',pct(r.title_baseline),pct(g.acc),f'{g.auc:.4f}'])
        for m in ['wang','mdr']:
            s=hist[(hist.dataset==d)&(hist.model==m)&(hist.panel=='test')].iloc[0]
            mfile=load(prefix(d,m,42)/'metrics.json')
            val=mfile['val']['cosine'] if m=='mdr' else mfile['val']
            history.append([NUM[d]+' · '+TAGS[m],str(int(s.trained_epochs)),str(int(s.epoch)),pct(val['balanced_accuracy']),f'{s.threshold:.5f}',pct(s.acc),f'{s.auc:.4f}'])
        a=slices.loc[(ARC,d,'mined',42)]
        cut=lambda k:tests.loc[(ARC,d,'mined',42,k)]
        checks.append([NUM[d],pct(a.acc),f'{a.auc:.4f}',pct(cut('drop_AB').ba),pct(cut('cross_title').ba),pct(cut('drop_AB_cross_title').ba),pct(a.far),pct(a.frr)])
    for r in rd('paired_deltas').query("model=='fusion_16_lr' and panel=='mined'").itertuples():
        impact.append([NUM[r.first]+' → '+NUM[r.second],nfmt(r.delta),nfmt(r.min_leave_one_slip_out),nfmt(r.max_leave_one_slip_out),f'{r.positive_count} / {r.slips}'])
    core=max(DS,key=lambda d:ave(d,'mined').mean_acc)
    broad=max(DS,key=lambda d:ave(d,'merged').mean_acc)
    gap=ave('propagated','mined').mean_acc-ave('merged','mined').mean_acc
    gain=ave('merged','merged').mean_acc-ave('propagated','merged').mean_acc
    stable=rd('arc_replay')
    assert len(stable)==54 and stable.prediction_mismatches.sum()==0
    qa=stable[stable.split!='val'].projection_prediction_mismatches.sum()
    assert qa==0
    overlap=[str(r.common_selected) for r in feat[feat.model==ARC].itertuples()]
    assert len(overlap)==3
    refmsg=''
    if (OUT/'contour_comparison.csv').exists():
        ref=rd('contour_comparison').query("model=='fusion_16_lr' and panel=='mined'").groupby('dataset').mean(numeric_only=True)
        refmsg='首轮用发布包内的轮廓缓存，共享题三种子均值依次为 '+'、'.join(pct(ref.loc[d,'acc_release']) for d in DS)+'。本页主结果均使用本机从原图重新计算的轮廓。<a href="contour_comparison.csv">两轮差异</a>'
    article_counts=[str(pairs[(pairs.dataset==d)&(pairs.panel=='test')].iloc[0].cross_positive) for d in DS]
    doc=f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BambooScribe · 三套弱标签重训</title>
<style>
*{{box-sizing:border-box}}body{{background:#f6f6f0;color:#182e2a;font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif;margin:0;font-variant-numeric:tabular-nums}}
main{{max-width:1110px;margin:auto;padding:36px 30px 48px}}header{{border-top:5px solid #185744;padding-top:17px}}h1,h2{{font-family:STSong,SimSun,serif;letter-spacing:.01em;line-height:1.3;color:#133e32}}
h1{{font-size:clamp(28px,4vw,43px);margin:16px 0 12px}}h2{{font-size:25px;margin:0 0 14px}}h3{{font-size:17px;margin:20px 0 8px}}p{{margin:10px 0}}section{{margin:26px 0;border-top:1px solid #b9cfc4;padding-top:23px}}a{{color:#165a47;text-underline-offset:4px}}small,.aside{{font-size:14px;color:#537067}}.tag{{font-size:13px;letter-spacing:.12em;color:#486659}}.lead{{font-size:17px}}.columns{{display:grid;gap:12px;grid-template-columns:1fr 1fr;margin:18px 0}}.cell{{background:#154f42;color:#f3eee0;border-radius:5px;padding:17px 22px}}.cell:last-child{{background:#304943}}.cell strong{{display:block;font:600 37px/1.5 system-ui;color:#fff}}.cell p{{font-size:14px;margin:0}}.cell b{{font-weight:500;color:#eee0b3}}
.scroll{{overflow:auto;margin:14px 0}}table{{background:#fff;width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:15px}}
th,td{{padding:11px 14px;border-bottom:1px solid #dde6dc}}thead th{{background:#e5ece5;color:#244d42}}th:first-child{{text-align:left}}tbody th{{font-weight:500}}td span{{display:inline-block;padding:1px 7px}}.top{{background:#d8efde;color:#124735;font-weight:bold;border-radius:3px}}.control{{display:flex;gap:14px;flex-wrap:wrap;align-items:center}}select{{font:inherit;background:#fff;color:#164e40;border:1px solid #8fac9d;border-radius:4px;padding:6px 12px}}.note{{border-left:4px solid #aa6831;background:#f4ebdc;padding:12px 18px;color:#693d1e}}.links{{display:flex;flex-wrap:wrap;gap:9px 22px}}.links a{{font-size:15px}}summary{{cursor:pointer;color:#125641;font-weight:bold}}li{{margin-bottom:7px}}details{{margin:16px 0}}@media(max-width:680px){{main{{padding:20px 14px}}.columns{{grid-template-columns:1fr}}th,td{{padding:8px 10px}}}}@media print{{body{{background:white}}main{{padding:0}}.control{{display:none}}table{{font-size:11px}}th,td{{padding:6px}}.scroll{{overflow:visible}}.cell{{color:#133e32;background:#fff!important;border:1px solid #133e32}}.cell strong,.cell b{{color:#133e32}}.scroll,.columns{{break-inside:avoid}}}}
</style></head><body><main><header><div class="tag">BAMBOOSCRIBE　/　实验记录　·　2026.12.16</div><h1>哪些标签能提高书手验证准确率？</h1>
<p class="lead">针对 914 张文献例字组成的测试题，ArcFace 融合在同简扩展后得分最高。测试范围扩大到合并版的 13 个候选组时，合并训练的优势才显现出来。</p>
<div class="columns"><div class="cell">文献例字测试 · 3 个候选组<strong>{pct(ave(core,'mined').mean_acc)}</strong><b>{NUM[core]} 张版训练</b><p>比合并版高 {nfmt(gap)} 个百分点</p></div><div class="cell">合并测试 · 13 个候选组<strong>{pct(ave(broad,'merged').mean_acc)}</strong><b>{NUM[broad]} 张版训练</b><p>比同简扩展版高 {nfmt(gain)} 个百分点</p></div></div>
<p class="aside">两项均为 ArcFace 融合的三种子平均准确率。每套题各含 1,200 个同组对与 1,200 个异组对。每个模型只使用自己验证集上锁定的阈值。</p>
<div class="note">分数衡量模型与候选分组的一致性。篇号在本实验中足以推回全部测试标签，图像模型可能利用篇别和采集背景。文献例字仍需专家复核。</div></header>
<section><h2>01　四种方法做同一批题</h2><p>固定随机种子 42。切换测试题后，列中绿色标出该方法得分最高的训练版本。选择“各自测试”时各行题目不同。</p>
<div class="control"><label>测试题　<select id="panel"><option value="mined">914 · 文献例字</option><option value="propagated">6,749 · 同简扩展</option><option value="merged">9,800 · 合并</option><option value="own">各自测试</option></select></label>
<label>指标　<select id="metric"><option value="acc">准确率</option><option value="auc">ROC AUC</option><option value="cross_title">仅跨篇 · 平衡准确率</option><option value="cross_slip">仅异简 · 平衡准确率</option><option value="drop_AB">去掉史 A/B 争议对 · 平衡准确率</option></select></label></div>
<div id="views">{''.join(matrix)}</div>
<p class="aside">每版清单分别有 914、6,749、9,800 张图，其中 646、4,669、6,717 张属于训练集。测试题实际涉及 143、1,069、1,189 张图。平衡准确率取两类召回率的平均值。</p>
<p><a href="comparison.csv">中文对照表</a>　<a href="cross_scores.csv">全部种子和指标</a>　<a href="cross_checks.csv">分项检查</a></p></section>
<section><h2>02　扩充训练集对 ArcFace 有什么影响？</h2><p>每列使用相同题目。分别以 42、123、2026 训练，表中为百分比的均值和样本标准差。三次共用一套在训练折上选出的特征。</p>
{table(['训练数据','文献例字测试','同简扩展测试','合并测试'],group_rows)}
<p>各版均按简隔离，同一支简的字图不会跨训练、验证和测试。合并测试多出多个训练时未见的组，尤其考验仅用文献标签训练的模型。合并版的《别卦》仅有 1 张测试图，参与 172 个负对。<a href="cross_checks.csv">另列去除该图的结果</a>。</p>
<details><summary>单支简能否改变结论？</summary><p>在 41 支简的文献例字测试中，每次去掉一支简涉及的所有字对，再计算三种子平均平衡准确率的变化。正数表示后者更好，单位为百分点。此范围表示对单支简的敏感性，不代表置信区间。</p>
{table(['训练数据变化','完整测试','最小变化','最大变化','提升次数'],impact)}<a href="slip_influence.csv">逐简诊断</a></details></section>
<section><h2>03　争议标签和篇别能解释多少？</h2>
<p>文献例字测试仅覆盖尹至、史 A、史 B。史桢英的 A、B 按不同组训练，两组之间有 400 个负对。删去这些对后还剩 1,200 个正对和 800 个负对。下表为种子 42 的 ArcFace 融合，删减后沿用原验证阈值。</p>
{table(['训练版','准确率','AUC','去争议 BA','跨篇 BA','两项同时 BA','误认率','漏认率'],checks)}
<p class="aside">BA 为平衡准确率。误认是将异组判为同组，漏认是将同组判为异组。去争议只排除直接比较史 A 与史 B 的字对。<a href="sensitivity.csv">可另查按旧分组改判的敏感性</a>。</p>
<h3>篇号规则与背景图像对照</h3><p>三版各自测试的跨篇正对分别为 {'、'.join(article_counts)} 个，所有负对都跨篇。只要同篇就判同组，合并版即可答对 92.50%。再用训练集建立篇号到组别的对照，未见篇独立成组，三套题全部答对。训练的图像模型没有输入篇号。</p>
{table(['各自测试','实际字图 / 简','同篇正对','同篇即同组','仅背景准确率','仅背景 AUC'],baseline_rows)}
<p class="aside">背景对照只用远离墨迹的 28 维灰度和梯度直方图，训练 ExtraTrees 分类器。它揭示了背景中可用的信息，不能直接量化主模型使用背景的比例。<a href="background.csv">查看交叉结果</a></p></section>
<section><h2>04　训练和特征工程</h2><p>Wang 孪生网络和 MDR-Net K=1 使用仓库复现版本从头训练。下表统一报告种子 42。每轮按验证集选模型，测试集不参与选轮次与定阈值。MDR-Net 使用余弦分数。</p>
{table(['训练版与方法','训练轮数','选中轮次','验证 BA','阈值','各自测试','测试 AUC'],history)}
<p>本机重算 9,800 张原图的方向梯度直方图、局部二值模式、形态、背景和轮廓转角特征。复用发布包中校验过的冻结 DINOv2 向量。按简分 5 折，拟合训练对特征时排除两端所在折。ArcFace 投影头和响应模型分版重训。</p>
<p>融合从 111 个基础量扩展出 1,953 个候选表达式，传统 SVM 从 94 个扩展到 1,647 个。每版固定两项，再根据训练折选择 14 项。三套融合方案中，914 与 6,749、914 与 9,800、6,749 与 9,800 两两共有的新增项分别为 {'、'.join(overlap)} 项。<a href="features.csv">查看特征与顺序</a></p>
<p class="aside">{refmsg}</p>
<details><summary>数据来源与分组假设</summary><ul>
<li>逐图定位的文献例字 914 张。假定同一支简由一人书写，扩展到 6,749 张。按仓库双字种规则结合历史匹配后为 9,625 张。再用库外同简证据补入 124 张，保留同简证据不足但自身有匹配的 51 张，共 9,800 张，覆盖 410 支简、32 篇。</li>
<li>肖芸晓 A 和赖怡璇尹至组合并。史 A、史 B 与历史《皇门》组分别保留。三版候选组数为 4、4、13，训练可见 4、4、12。排除补写归属未定的 07D-72-21。</li>
<li>已有测试划分沿用仓库发布版。标签和测试题均有变化，本实验与原仓库旧分数不可直接比较。仅用文献版和同简扩展版的书手标签，图像本身仍取自同一套 CHUBS 图库。</li></ul></details></section>
<section id="files"><h2>核验与下载</h2><p>18 份分类器从保存的特征表复算了 108,000 条验证和测试记录，分数完全一致。独立重建投影时两条恰在阈值上的验证记录因浮点误差改变判定，重新计算验证阈值后恢复一致。测试预测均未改变。各模型均保留逐对分数和验证阈值。不同题目会重复用到字图，2,400 对不等于 2,400 份独立证据。</p>
<div class="links"><a href="comparison.csv">中文对照表</a><a href="averages.csv">跨种子均值</a><a href="scores.csv">原始指标</a><a href="group_scores.csv">分组错误</a><a href="arc_replay.csv">复验明细</a><a href="README.md">复现说明</a><a href="BambooScribe-9800.zip">弱标签与依据</a></div></section>
</main><script>
const panel=document.getElementById('panel'),metric=document.getElementById('metric');
function show(){{for(const box of document.querySelectorAll('[data-view]')) box.hidden=box.dataset.view!==panel.value+'-'+metric.value}}
panel.addEventListener('change',show);metric.addEventListener('change',show);show()
</script></body></html>'''
    (OUT/'index.html').write_text(doc,encoding='utf8')
    print('Verified report',len(dataset),'cells',len(matrix),'views',len(doc),'characters')
    print((stats.mean_acc.unstack()*100).round(3))
if __name__=='__main__':run()
