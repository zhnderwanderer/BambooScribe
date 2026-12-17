"""Offline progress page. Only read validation history or final locked test metrics."""
from pathlib import Path
import time,json,csv,html,datetime,sys,os
root=Path(__file__).resolve().parent
D=root/'deliverables'
def read(p,default=None):
 try:return json.loads(p.read_text(encoding='utf-8'))
 except (OSError,ValueError):return default
def fmt(v):
 return '—' if v is None else f'{100*v:.2f}%'
def state(ds,m):
 if m=='arc':
  p=root/'outputs'/ds/'arc'
  if (p/'metrics.csv').exists():
   with (p/'metrics.csv').open(encoding='utf8') as f:
    rows=[x for x in csv.DictReader(f) if x['model']=='fusion_16_lr' and x['seed']=='42']
   if len(rows)==3:
    r={x['split']:float(x['accuracy']) for x in rows}
    return 1,'3 个种子已完成',r['test'],r['shared_test']
  j=len(list(p.glob('bank_done_*')))
  return j/4,('已完成 '+str(j)+'/3 组特征' if p.exists() else '等待中'),None,None
 if m=='wang':
  p=root/'wang'/ds/'42'; total=12
  h=read(p/'history.json',[]);r=read(p/'metrics.json')
  if r:return 1,'已完成 · 第 '+str(r['best_epoch'])+' 轮最佳',r['test']['accuracy'],r['shared_test']['accuracy']
 else:
  p=root/'mdr/runs'/ds/'42';total=100
  h=read(p/'history.json',[]);r=read(p/'epoch_100/metrics.json');s=read(p/'epoch_100/shared_metrics.json')
  if r and s:return 1,'已完成 · 第 '+str(r['best_epoch'])+' 轮最佳',r['test']['cosine']['accuracy'],s['shared_test']['cosine']['accuracy']
 if len(h)==total:return .99,'复核中',None,None
 if not (root/'runlogs'/f'{m}_{ds}.log').exists():return 0,'等待中',None,None
 return len(h)/total,f'第 {len(h)} / {total} 轮',None,None
def render():
 rows=[];n=0
 for ds,name in [('mined','原文例字 · 914'),('propagated','同简扩展 · 6,749'),('merged','历史图合并 · 9,800')]:
  for m,label in [('arc','ArcFace 融合'),('wang','Wang 孪生网络'),('mdr','MDR-Net K=1')]:
   a,status,own,shared=state(ds,m)
   n+=a==1
   left=f'<th rowspan="3">{name}</th>' if m=='arc' else ''
   rows.append(f'<tr>{left}<td>{label}</td><td><div>{status}</div><progress max="1" value="{a}"></progress></td><td>{fmt(own)}</td><td><b>{fmt(shared)}</b></td></tr>')
 now=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
 refresh='<meta http-equiv="refresh" content="30">' if n<9 else ''
 main=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width,initial-scale=1"><title>简验 · 训练进度</title>
 <style>body{{background:#f6f6f0;font:16px/1.6 system-ui;color:#163a34;margin:5vh 6vw}}main{{max-width:1060px;margin:auto}}h1{{font-family:SimSun,serif;font-size:36px;line-height:1.2;margin:12px 0}}span{{float:right;font-size:24px}}div,small{{color:#486359;font-size:14px}}section{{overflow:auto}}table{{margin:18px 0;background:white;width:100%;border-collapse:collapse;min-width:690px}}th,td{{text-align:left;padding:10px 16px;border-bottom:1px solid #dce3dc;font-variant-numeric:tabular-nums}}td:nth-last-child(-n+2),th:nth-last-child(-n+2){{text-align:right}}thead th{{color:white;background:#165746}}progress{{width:100%;height:9px;accent-color:#28735c}}b{{color:#854824}}a{{color:#165746}}</style><main><small>BAMBOOSCRIBE　/　{now}</small><h1>三套数据重训<span>{n} / 9 已完成</span></h1>
 <div>准确率统一展示种子 42。共享测试固定使用同一批 143 张图组成的 2,400 对，适合比较训练数据的影响。</div>
 <section><table><thead><tr><th>数据集</th><th>模型</th><th>训练进度</th><th>各自测试</th><th>共享测试</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section>
 <small>ArcFace 与特征工程使用三个种子。Wang 和 MDR-Net 使用种子 42，依据验证集选轮次与阈值。文献和历史图仅提供候选标签。</small>
 <p><a href="BambooScribe-9800.zip">下载弱标签与逐简匹配代码</a>　<a href="../runlogs/queue.log">查看 GPU 队列</a></p></main></html>'''
 tmp=D/'progress.tmp'
 tmp.write_text(main,encoding='utf8');tmp.replace(D/'progress.html')
 return n
if __name__=='__main__':
 for _ in range(1200):
  try:
   n=render()
   if n==9 or '--once' in sys.argv:break
  except (OSError,ValueError,IndexError,KeyError) as e:print(e,flush=True)
  time.sleep(20)

