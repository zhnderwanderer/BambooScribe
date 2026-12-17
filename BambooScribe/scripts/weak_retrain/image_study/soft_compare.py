"""Quality check of the supplementary G arm and a visual comparison with A and B."""
from pathlib import Path
import os,csv,io,base64,hashlib,json,sys
for lib in ('OMP','MKL','OPENBLAS','NUMEXPR'):os.environ[lib+'_NUM_THREADS']='1'
D=Path(__file__).resolve().parent
S=D/'soft'
sys.path.insert(0,str(D.parent))
import numpy as np
from PIL import Image
from gpu4060.build import binary
def sha(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def compare():
    S.mkdir(exist_ok=True)
    names=[r['image_id'] for r in csv.DictReader(open(D.parent/'assets/bundle/images.csv',encoding='utf-8-sig'))]
    select=[names.index(uid) for uid in ['01A-01-04','01E-04-20','07A-01-07','04A-48-18','03D-09-33']]
    select.extend(i for i in np.random.default_rng(704).choice(len(names),18,replace=False) if i not in select)
    images={}
    counts={}
    for v in 'ABG':
        path=D/'views'/(v+'.npy')
        meta=json.loads(path.with_suffix('.json').read_text())
        assert meta['npy']==sha(path)
        if v=='G':assert meta['script']==sha(D/'soft_edges.py') and meta['native_zip']==sha(D/'views/G.zip')
        images[v]=np.load(path,mmap_mode='r')
        table=list(csv.DictReader(open(D/'classic'/(v+'.csv'),encoding='utf-8-sig')))
        assert [r['image_id'] for r in table]==names
        counts[v]=[int(r['ink']) for r in table]
    rows=[]
    for i,uid in enumerate(names):
        m={v:binary(images[v][i]) for v in images}
        for v in images:assert 0<int(m[v].sum())==counts[v][i]<224*224
        row={'image_id':uid}
        for v in 'BG':
            row['iou_'+v]=(m[v]&m['A']).sum()/(m[v]|m['A']).sum()
            row['retained_'+v]=(m[v]&m['A']).sum()/counts['A'][i]
            row['absolute_change_'+v]=np.abs(images[v][i].astype('int16')-images['A'][i]).mean()
        rows.append(row)
    with (S/'mask_overlap.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    summary={k:float(np.median([r[k] for r in rows])) for k in rows[0] if k!='image_id'}
    print('Medians',summary,flush=True)
    (S/'mask_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>对比边缘处理方式</title>
<style>body{font:16px/1.6 'Microsoft Yahei',sans-serif;background:#f6f6f1;color:#16362e;margin:24px auto;width:min(96%,980px)}table{border-spacing:4px;width:100%}th{background:#19483e;color:white;font-size:15px;padding:7px}img{display:block;width:100%;height:auto}td{width:28%}thead{position:sticky;top:0}h1{font-size:26px}</style>
<h1>补充对照　保留笔画边缘，减弱远处竹纹</h1>
<p>同一张字图，保持文字大小和位置。B 将所有前景外像素直接改为灰底。G 保留前景及周围 1.5 个原图像素，在距离 1.5 至 5 像素间平滑过渡，5 像素以外混入 85% 灰底。两者使用相同的原始前景估计。</p>"""
    page+=f"<p>15,000 张图在缩放后二次分割，和原图分割区域的交并比中位数为 B {summary['iou_B']:.3f}、G {summary['iou_G']:.3f}。交并比描述分割一致性，无法判断真实笔画是否完整。下表和主实验采用相同样例，原图来源为 CHUBS。</p>"
    page+='<table><thead><tr><th>编号</th><th>A　原图</th><th>B　统一背景</th><th>G　渐进弱化背景</th></tr></thead><tbody>'
    for i in select:
        page+=f'<tr><th>{names[i]}</th>'
        for v in 'ABG':
            b=io.BytesIO();Image.fromarray(images[v][i]).save(b,format='PNG')
            page+=f'<td><img alt="{v} {names[i]}" src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}"></td>'
        page+='</tr>'
    (S/'examples.html').write_text(page+'</tbody></table></html>',encoding='utf-8')
if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='metrics':
        import breakdown
        breakdown.R=S/'results'
        breakdown.compute(False)
    else:compare()
