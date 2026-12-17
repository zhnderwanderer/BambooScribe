"""Summarize matched predictions without fitting any new models or thresholds."""
from pathlib import Path
import sys,os,csv,argparse,statistics as st
from itertools import combinations
from protocol import read,load,sha,D,R,H,M
for k in ['OPENBLAS','OMP','MKL','NUMEXPR']:os.environ[k+'_NUM_THREADS']='1'
import numpy as np
from sklearn.metrics import roc_auc_score
MODELS={'uncentered_l2':'ArcFace 融合（仅分块 L2）','wang':'Wang 孪生网络','mdr':'MDR-Net K=1'}
OUR='uncentered_l2'
def save(path,head,body):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(body)
def rate(a):return f'{float(a):.2%}'
def delta(a):return f'{100*a:+.2f}'
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{v}</th>' for v in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def report(dest):
    meta=load(dest/'provenance.json')
    seeds=meta['seeds'];models=meta['models'];final=meta['mode']=='full'
    assert set(models)==set(MODELS) and seeds and (not final or seeds==[42,123,2026])
    data=read(dest/'summary.csv');audit=read(dest/'audit.csv')
    assert len(audit)==len(seeds)*9 and len(data)==12
    assert all(int(a['test_predictions_changed'])==0 and int(a['n_val'])==1200 and int(a['n_test'])==2400 for a in audit)
    assert all(a['epoch_verified']==a['file_hashes_verified']=='True' for a in audit if a['model']!=OUR)
    score={(r['model'],r['scenario']):r for r in data}
    byseed={(r['model'],int(r['seed'])):r for r in read(dest/'by_seed.csv') if r['scenario']=='unseen'}
    folds=read(dest/'by_fold.csv')
    foldstats={(r['model'],r['fold'],int(r['seed'])):r for r in folds if r['scenario']=='unseen'}
    pairs=read(dest/'pair_correct_fractions.csv')
    assert len(pairs)==2400 and len({p['pair_id'] for p in pairs})==2400
    y=np.array([int(p['label']) for p in pairs]);pos=y==1;neg=y==0
    cross=np.array([p['article_a']!=p['article_b'] for p in pairs])
    slip=np.array([p['slip_a']==p['slip_b'] for p in pairs])
    assert (cross&pos).sum()==314 and (cross&neg).sum()==1200 and slip.sum()==529
    # Verify eligibility independently of the stored fold codes and pool the decisions per pair.
    unknown={}
    for f in 'ABC':
        training={r['scribe_id'] for r in read(H/f/'images.csv') if r['split']=='train'}
        unknown[f]=np.array([int(p['group_a'] not in training)+int(p['group_b'] not in training) for p in pairs])
    strict=sum((unknown[f]==2).astype(int) for f in 'ABC')==1
    assert strict.sum()==1527 and (strict&neg).sum()==327
    series={};rows=[];cross_metrics=[];auc={};cauc={};fmeans={}
    for m in models:
        successful=[]
        av=[];cv=[]
        for seed in seeds:
            totals=np.zeros(len(y));n=np.zeros(len(y))
            for f in 'ABC':
                sel=unknown[f]>0
                a=foldstats[m,f,seed]
                if m==OUR:
                    path=M/f/('test_'+str(seed)+'.csv');col=m
                else:
                    path=D/m/f/str(seed)/'test.csv';col='score'
                pred=read(path)
                assert len(pred)==len(pairs) and all(all(r[k]==p[k] for k in ('pair_id','image_a','image_b','label')) for r,p in zip(pred,pairs))
                x=np.array([float(r[col]) for r in pred]);ok=((x>=float(a['threshold']))==pos)
                totals[sel]+=ok[sel];n+=sel
                av.append(roc_auc_score(y[sel],x[sel]));assert abs(float(a['auc'])-av[-1])<1e-10
                cv.append(roc_auc_score(y[sel&cross],x[sel&cross]))
                cross_metrics.append([m,seed,f,int(sel.sum()),int((sel&cross&pos).sum()),int((sel&neg).sum()),av[-1],cv[-1]])
            assert n.min()==1 and n.max()==2
            t=totals/n
            assert np.allclose(t,[float(p[f'{m}_{seed}_unseen']) for p in pairs])
            assert abs(t.mean()-float(byseed[m,seed]['accuracy']))<1e-12
            successful.append(t)
        series[m]=t=np.mean(successful,axis=0)
        s=score[m,'unseen'];a=score[m,'seen'];b=score[m,'both_unseen']
        assert abs(t.mean()-float(s['accuracy']))<1e-12 and abs((t[pos].mean()+t[strict&neg].mean())/2-float(b['balanced_accuracy']))<1e-12
        auc[m]=st.mean(av);cauc[m]=st.mean(cv)
        fmeans[m]=[st.mean(float(foldstats[m,f,k]['balanced_accuracy']) for k in seeds) for f in 'ABC']
        rows.append([MODELS[m],len(seeds),rate(a['accuracy']),rate(t.mean()),rate(b['balanced_accuracy']),rate(s['far']),rate(s['frr']),rate(s['cross_title_recall']),f'{auc[m]:.5f}',f'{cauc[m]:.5f}'])
    order=sorted(models,key=lambda m:-series[m].mean())
    rows=[rows[models.index(m)] for m in order]
    head=['模型','种子数','两端组已见准确率','至少一端组未见准确率','两端组均未见平衡准确率','未见异组误认率','未见同组漏判率','未见跨篇同组召回率','未见平均AUC','未见跨篇平均AUC']
    save(dest/'comparison_zh.csv',head,rows)
    save(dest/'cross_title_auc.csv',['model','seed','fold','n_unseen','cross_positive','cross_negative','auc','cross_title_auc'],cross_metrics)
    detail=[]
    for m in order:
        t=series[m]
        for typ,mask in [('same_slip',slip),('same_title_different_slip',~slip&~cross),('different_titles',cross&pos),('one_unknown_negative',~strict&neg),('two_unknown_negative',strict&neg)]:
            detail.append([m,typ,int(mask.sum()),t[mask].mean(),(t[mask]-series[OUR][mask]).mean(),(t[mask]-series[OUR][mask]).sum()/len(y)])
    save(dest/'decomposition.csv',['model','type','n','accuracy','delta_vs_arcface','weighted_delta_vs_arcface'],detail)
    diffs=[];deletions=[]
    for m1,m2 in combinations(order,2):
        dif=series[m1]-series[m2]
        drops=[]
        for g in sorted({p['group_a'] for p in pairs}|{p['group_b'] for p in pairs}):
            keep=np.array([g not in (p['group_a'],p['group_b']) for p in pairs])
            d=(dif[keep&pos].mean()+dif[keep&neg].mean())/2
            drops.append(d)
            deletions.append([m1,m2,g,int(keep.sum()),dif[keep].mean(),d])
        dd=[]
        for ident in sorted({p['slip_a'] for p in pairs}|{p['slip_b'] for p in pairs}):
            keep=np.array([ident not in (p['slip_a'],p['slip_b']) for p in pairs])
            dd.append(dif[keep].mean())
        assert len(dd)==87 and len(drops)==11
        diffs.append([MODELS[m1]+' − '+MODELS[m2],delta(dif.mean()),delta(min(dd))+' 至 '+delta(max(dd)),delta(min(drops))+' 至 '+delta(max(drops))])
    save(dest/'remove_group.csv',['model_a','model_b','omit','n','delta','delta_ba'],deletions)
    a,b,c=order
    heading='三模型对照' if final else '阶段性结果'
    seedtext='、'.join(map(str,seeds))
    caution='' if final else '目前只纳入已完成的共同种子，最终结果仍会变化。'
    lead=f'{MODELS[a]} 的未见组准确率最高，为 {rate(series[a].mean())}。比 {MODELS[b]} 高 {(series[a]-series[b]).mean()*100:.2f} 个百分点，比 {MODELS[c]} 高 {(series[a]-series[c]).mean()*100:.2f} 个百分点。'
    title=f'旧版 15,000 张字图的未见组验证'
    visual=''.join(f'<div class="bar"><span>{MODELS[m]}</span><div><i style="width:{100*series[m].mean():.7f}%;background:{"#12664f" if m==a else "#83b3a4"}"></i></div><strong>{rate(series[m].mean())}</strong></div>' for m in order)
    short=['模型','已见准确率','未见准确率','双未见 BA','误认率','漏判率','跨篇召回率','平均 AUC','跨篇 AUC']
    shortrows=[[r[0],*r[2:]] for r in rows]
    seedshead=['模型']+['种子 '+str(k) for k in seeds]+['留出 A','留出 B','留出 C']
    seedsrows=[[MODELS[m]]+[rate(byseed[m,k]['accuracy']) for k in seeds]+[rate(v) for v in fmeans[m]] for m in order]
    drophead=['模型差值','未见准确率差','逐简删除后准确率差','逐组删除后 BA 差']
    maskshead=['模型','同简正对','同篇异简正对','跨篇正对','一端未见负对','两端未见负对']
    masksrows=[[MODELS[m]]+[rate(r[3]) for r in detail if r[0]==m] for m in order]
    notes=[
        '同一批 2,400 个字对中，正负各 1,200 对。一个字对只要有一端属于本轮从训练和验证中整组排除的候选书手组，就计入未见组。按字对在符合条件的轮次中平均判定是否正确，再按题目和种子等权平均。测试简始终与训练简和验证简分开。',
        '双未见只保留有机会同时留出两端组的 1,527 对，包括 1,200 个正对和 327 个负对。平衡准确率（BA）取同组召回率和异组判对率的平均值。误认率、漏判率、跨篇召回率及两项 AUC 属于至少一端组未见的条件。AUC 在每个模型的每轮和每个种子内计算，再取均值。',
        '单独按种子列出的是相同 2,400 对的未见组准确率。最后三列是各轮未见子集的平衡准确率，分别覆盖 841、1,214、1,218 道题，同一负对可能出现在两轮。各轮结果简单平均无法还原主指标。',
        '表中为各类字对的判对率。正对中有 529 对同简、357 对同篇异简、314 对跨篇。负对全部跨篇，其中 873 对一端组未见，327 对两端组未见。',
        '差值单位为百分点。每次删除涉及一支测试简或一个候选组的全部字对，再计算差值。删除 87 支简或 11 个组的结果范围反映对样本构成的敏感性，不代表置信区间。'
    ]
    method='三轮分别使用 6,799、6,955、7,302 张训练图，每轮在自己的 1,200 对验证集上按仓库原规则最大化约登指数来选阈值。Wang 用各轮各种子 15,000 个固定训练对，最多 12 轮、验证早停，以负欧氏距离打分。MDR-Net K=1 每轮遍历一次训练图，训练 100 轮，使用余弦相似度。两者均用验证集选择模型。ArcFace 融合沿用 76.94% 那次只做分块 L2、未减训练均值的投影与分类器，重新核对逐对预测。'
    limits='外部模型来自仓库的独立实现。旧版 11 组按篇目推定，每篇只对应一个候选组。整组留出同时排除了相关篇目，书手差异仍与篇目、成像及材料条件相关。基线方案在前期实验中已查看过这些测试题，当前对比是同题复核，不能作为独立盲测或原论文排名。'
    links=[('comparison_zh.csv','中文对照表'),('summary.csv','完整指标'),('by_seed.csv','分种子'),('by_fold.csv','分轮'),('audit.csv','阈值与哈希'),('cross_title_auc.csv','跨篇 AUC'),('decomposition.csv','五类字对'),('slip_summary.csv','逐简删除'),('remove_group.csv','逐组删除')]
    nav='　'.join(f'<a href="{k}">{label}</a>' for k,label in links)
    style="""body{font:16px/1.7 'Microsoft YaHei',system-ui,sans-serif;background:#f6f6ef;color:#18352d;width:min(94%,1160px);margin:30px auto 55px}header{font-size:14px;letter-spacing:.1em;color:#35645a}h1{font-size:clamp(26px,4vw,40px);line-height:1.3}h2{margin:30px 0 4px;font-size:22px}article{background:#e2f0e8;border-left:5px solid #12664f;padding:16px 24px;margin:18px 0}.bar{display:grid;grid-template-columns:minmax(140px,26%) 1fr 76px;align-items:center;gap:12px;font-size:15px;margin:8px 0}.bar div{height:15px;background:white}.bar i{display:block;height:100%}strong{text-align:right;font-variant-numeric:tabular-nums}.scroll{overflow-x:auto;margin:16px 0}table{border-collapse:collapse;width:100%;white-space:nowrap;background:white;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}td,th{padding:10px;border-bottom:1px solid #dde5df}th{color:white;background:#214d42}td:first-child,th:first-child{text-align:left}tbody tr:first-child{background:#ebf3ed}a{color:#096150;font-weight:600;text-underline-offset:4px}p.note{font-size:14px;color:#495f59}nav{line-height:2}footer{margin-top:25px;border-top:1px solid #ceddd3;padding-top:15px} @media(max-width:650px){.bar{font-size:13px;grid-template-columns:120px 1fr 55px;gap:6px}article{padding:12px}}"""
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{style}</style>
<header>BAMBOOSCRIBE　/　{heading}　/　种子 {seedtext}</header><h1>{title}</h1>
<article><p><b>{lead}</b> {caution}</p>{visual}</article><nav>{nav}</nav>
<h2>同题结果</h2><p>{notes[0]}</p>{table(short,shortrows)}<p class="note">{notes[1]}</p>
<h2>各个种子和留出轮次</h2>{table(seedshead,seedsrows)}<p class="note">{notes[2]}</p>
<h2>哪些字对容易判错</h2>{table(maskshead,masksrows)}<p class="note">{notes[3]}</p>
<h2>少数简或候选组对排名的影响</h2>{table(drophead,diffs)}<p class="note">{notes[4]}</p>
<h2>如何训练与评价</h2><p>{method}</p><footer>{limits}</footer></html>"""
    (dest/'index.html').write_text(page,encoding='utf8')
    def tab(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','|---|'+'---:|'*(len(h)-1),*['| '+' | '.join(row)+' |' for row in rows]])
    md=[f'# {title}',f'{heading}，共同种子为 {seedtext}。{caution}',lead,notes[0],tab(short,shortrows),notes[1],'## 分种子与分轮',tab(seedshead,seedsrows),notes[2],'## 各类字对判对率',tab(maskshead,masksrows),notes[3],'## 逐简和逐组删除',tab(drophead,diffs),notes[4],'## 训练和局限',method,limits,' · '.join(f'[{label}]({k})' for k,label in links)]
    (dest/'README.md').write_text('\n\n'.join(md)+'\n',encoding='utf8')
    print(lead);print(tab(short,shortrows));print(tab(drophead,diffs))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scope',default='full',choices=['full','common_42','common_42_123','first_42'])
    report(D/'eval'/p.parse_args().scope)
