"""Offline, auto-updating status sheet. Never use a partial holdout to compare models."""
import argparse,datetime,time,re,os
from statistics import mean
from protocol import D,load,read,SEEDS,FOLDS
L=D/'logs'
MODELS={'uncentered_l2':'ArcFace 融合 · 仅分块 L2','mdr':'MDR-Net K=1','wang':'Wang 孪生'}
def val(v):return f'{float(v):.2%}'
def table(head,rows):
    return '<div class="tab"><table><thead><tr>'+''.join(f'<th>{x}</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def prog():
    running=load(L/'running.json') if (L/'running.json').exists() else {}
    finished=0; jobs=[]; current=''; error=''
    for s in SEEDS:
        for m in ('wang','mdr'):
            lines=[str(s),MODELS[m]]
            for fold in FOLDS:
                tag=f'{m}_{fold}_{s}'
                folder=D/m/fold/str(s)
                summary=folder/'summary.json'
                if summary.is_file():
                    finished+=1
                    best=load(summary)['epoch']
                    lines.append(f'<b>✓</b>　选第 {best} 轮')
                elif running.get("name")==tag and 'pid' in running:
                    log=(L/(tag+'.log')).read_text(encoding='utf-8-sig',errors='replace')
                    epochs=re.findall(r'epoch (\d+)(?:/(\d+))?',log)
                    ep=int(epochs[-1][0]) if epochs else 0
                    part=f'第 {ep} 轮' if ep else '载入数据'
                    if m=='mdr' and ep:part=f'已跑 {ep} / 100 轮'
                    lines.append('<em>'+part+'</em>')
                    current=f'{MODELS[m]}　留出 {fold} 组　种子 {s}　{part}'
                elif (L/(tag+'.err')).exists() and 'Traceback' in (L/(tag+'.err')).read_text(errors='replace'):
                    lines.append('等待核查')
                    error='部分任务需要核查'
                else:lines.append('等候')
            jobs.append(lines)
    panel=None
    for suffix in ['full','common_42_123','common_42']:
        folder=D/'eval'/suffix
        if (folder/'slip_summary.csv').is_file():
            panel=folder;break
    final=finished==18 and panel and panel.name=='full'
    title='三模型留组验证已完成' if final else '三模型留组验证进度'
    if final:current='18 次训练完成，已核对三个共同种子。'
    now=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    if not final:page+='<meta http-equiv="refresh" content="45">'
    page+=f"""<title>{title} · BambooScribe</title>
<style>body{{font:16px/1.65 'Microsoft YaHei',system-ui,sans-serif;color:#172e29;background:#f5f5ee;margin:3vh auto;width:min(93%,1080px)}}header{{color:#38655a;letter-spacing:.09em;font-size:14px}}h1{{font-size:clamp(26px,4vw,38px)}}h2{{margin:32px 0 6px;font-size:22px}}article{{padding:17px 24px;background:#e1eee6;border-left:4px solid #177563}}.big{{font-size:24px;font-weight:bold}}small{{color:#3d645b}}.tab{{overflow-x:auto;margin:12px 0}}table{{width:100%;white-space:nowrap;background:white;border-collapse:collapse;text-align:right;font-size:14px;font-variant-numeric:tabular-nums}}th,td{{padding:11px;border-bottom:1px solid #d4e1d7}}th:first-child,td:first-child{{text-align:left}}th{{background:#1e4b41;color:white}}b,a{{color:#076756}}em{{font-style:normal;color:#994024;font-weight:650}}progress{{width:100%;accent-color:#06735e}}</style>
<header>BAMBOOSCRIBE　/　CHUBS-15K　/　{now}</header><h1>{title}</h1><article><div class="big">{finished} / 18 次外部模型训练完成</div><progress value="{finished}" max="18"></progress><div>{current or error or '正在准备下一项任务或复核分数'}</div></article>
<p>旧版 15,000 张图，三轮留出，三种种子。ArcFace 融合沿用上次不减均值、仅分块 L2 的存档，三种子未见组平均准确率为 76.94%。只有三种模型都完成同一个种子的 A、B、C 三轮后，才列出该种子的对比结果。</p>"""
    if panel:
        rows=read(panel/'summary.csv')
        rec={(r['model'],r['scenario']):r for r in rows}
        order=sorted(MODELS,key=lambda m:-float(rec[m,'unseen']['accuracy']))
        page+=f'<h2>{"三种子最终对比" if final else "阶段对比，非最终结果"}　·　共同种子 {rows[0]["seed_ids"].replace("|","、")}</h2>'
        out=[]
        for m in order:
            a=rec[m,'unseen'];b=rec[m,'both_unseen']
            out.append([MODELS[m],'<b>'+val(a['accuracy'])+'</b>',val(rec[m,'seen']['accuracy']),val(b['balanced_accuracy']),val(a['cross_title_recall']),val(a['far']),val(a['frr'])])
        page+=table(['模型','未见准确率','已见准确率','双未见 BA','跨篇正对召回','误认率','漏判率'],out)
        page+='<p><small>未见和已见使用相同的 2,400 道测试题。双未见覆盖 1,527 对，含 1,200 个正对和 327 个负对，BA 取两类召回率的均值。后三列属于未见条件。</small></p>'
        page+=f'<a href="eval/{panel.name}/summary.csv">汇总指标</a>　<a href="eval/{panel.name}/by_seed.csv">分种子</a>　<a href="eval/{panel.name}/by_fold.csv">分轮</a>　<a href="eval/{panel.name}/slip_summary.csv">逐简删除</a>'
    page+='<h2>任务明细</h2>'+table(['种子','重训模型','留出 A','留出 B','留出 C'],jobs)
    page+='<p>验证集单独选轮、定阈值。Wang 最多训练 12 轮，按原实现早停。MDR-Net 每轮遍历训练图一次，训练 100 轮。三轮分别保留 6,799、6,955、7,302 张训练图。没有把 6,749 张版或 9,800 张版的成绩混入本次对照。</p>'
    page+='<p>每道题按所属候选书手组判断能否用于当前比较。至少一端来自整组留出的书手组时计入未见。先在适用轮次中平均各题是否答对，再按题、按种子等权平均。旧版使用篇目推定标签，留出候选组也会留出相应篇目。</p>'
    page+='<small>页面更新时间以页首为准。'+('' if final else '打开后每 45 秒自动刷新。')+'</small></html>'
    temp=D/'progress.html.tmp'
    temp.write_text(page,encoding='utf8')
    temp.replace(D/'progress.html')
    return final,finished,current
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');args=ap.parse_args()
    last=-1
    while True:
        try:
            final,n,current=prog()
            if n!=last or final:print(datetime.datetime.now(),n,current,flush=True)
            last=n
            if final or not args.watch:break
        except PermissionError:
            if not args.watch:raise
        state=L/'dispatch.log'
        if state.exists() and time.time()-state.stat().st_mtime>3*3600:break
        time.sleep(30)
