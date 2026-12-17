from pathlib import Path
import csv,io,base64
from PIL import Image,ImageFont,ImageDraw
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parent
TITLES={'A':'原图','B':'保留墨迹，换灰底','C':'局部光照校正','D':'按墨迹框居中','E':'墨色标准化','F':'光照、去背景、居中'}
fontpath=Path('C:/Windows/Fonts/msyh.ttc')
font=ImageFont.truetype(str(fontpath),17)
small=ImageFont.truetype(str(fontpath),13)
def main():
    names=[r['image_id'] for r in csv.DictReader(open(ROOT/'assets/bundle/images.csv',encoding='utf8'))]
    meta=list(csv.DictReader(open(D/'views/A.csv',encoding='utf8')))
    assert [r['image_id'] for r in meta]==names
    v={k:np.load(D/'views'/(k+'.npy'),mmap_mode='r') for k in TITLES}
    ids=[names.index(uid) for uid in ['01A-01-04','01E-04-20','07A-01-07','04A-48-18','03D-09-33']]
    ids.extend(i for i in np.random.default_rng(704).choice(len(names),18,replace=False) if i not in ids)
    for j,subset in enumerate([ids[:6],ids[6:12]]):
        pic=Image.new('RGB',(1236,50+len(subset)*224),'#f6f6f0')
        draw=ImageDraw.Draw(pic)
        for c,(k,t) in enumerate(TITLES.items()):
            draw.text((102+c*206,25),k+'  '+t,anchor='mm',fill='#123f38',font=font)
            for r,ind in enumerate(subset):
                px=Image.fromarray(v[k][ind]).resize((198,198),Image.Resampling.LANCZOS)
                pic.paste(px,(4+c*206,50+r*224))
                draw.text((102+c*206,258+r*224),names[ind],anchor='mm',font=small,fill='#37554b')
        pic.save(D/f'preview{j+1}.png')
    rows=[]
    for idx in ids:
        cells=[]
        for k in TITLES:
            buf=io.BytesIO()
            Image.fromarray(v[k][idx]).save(buf,format='PNG')
            cells.append(f'<td><img width="224" height="224" alt="{names[idx]} {k}" src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'"></td>')
        rows.append('<tr><th scope="row">'+names[idx]+'</th>'+''.join(cells)+'</tr>')
    header='<th>字图编号</th>'+''.join(f'<th>{k} · {t}</th>' for k,t in TITLES.items())
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>字图对照</title><style>body{font:16px/1.5 "Microsoft YaHei",sans-serif;background:#faf9f5;color:#153e35;margin:14px}table{border-spacing:3px;margin:auto}thead{position:sticky;top:0;z-index:3}th{background:#134e41;color:#fff;padding:12px;font-size:14px;white-space:nowrap}th:first-child{position:sticky;left:0}img{display:block;width:clamp(136px,14vw,224px);height:auto}td{padding:0}h1{font-size:26px}</style><h1>同一张字图，六种模型输入</h1><p>显示训练和测试使用的灰度输入。前五张包含文献例字及极端宽高比、墨迹占比较大的样本，后续按固定种子随机抽取。原始字图来源为 CHUBS。</p><table><thead><tr>'''+header+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></html>'
    (D/'examples.html').write_text(page,encoding='utf8')
if __name__=='__main__':main()
