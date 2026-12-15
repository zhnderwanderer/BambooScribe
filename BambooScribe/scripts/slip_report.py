"""Render an offline review sheet, including untouched local glyphs and scan profiles."""
from base64 import b64encode
from html import escape
from zipfile import ZipFile
from scripts.slip_study import OUT, CACHE, RAW
import pandas as pd

def read(name):
    return pd.read_csv(OUT/(name+'.csv'))

def chart(scope,code):
    d=read(scope+'_curves').query('article==@code')
    m=d.r2.max()*1.12
    def x(k):return 50+600*(k-4)/max(1,d.k.max()-4)
    def y(a):return 195-175*a/m
    def tag(t,x,y):return f'<text x="{x}" y="{y}" fill="#475c60" font-size="13">{t}</text>'
    out='<svg viewBox="0 0 703 232" role="img" aria-label="各切点的段间变异占比">'
    for val in [0,m/2,m]:
        out+=f'<path d="M50 {y(val)}h600" stroke="#dbe2df"/>'+tag(f'{val:.0%}',3,y(val)+4)
    for v,c in [('paper','#bd7330'),('flat','#5873bd'),('binary','#03685f')]:
        a=d[d.view==v]
        best=a.loc[a.r2.idxmax()]
        line=' '.join(f'{x(i.k):.1f},{y(i.r2):.1f}' for i in a.itertuples())
        out+=f'<polyline stroke="{c}" fill="none" stroke-width="2.6" points="{line}"/><circle cx="{x(best.k)}" cy="{y(best.r2)}" r="4" fill="{c}"/>'
        if v=='binary':
            out+=f'<path d="M{x(best.k)} {y(best.r2)}V195" stroke="{c}" stroke-dasharray="4 4"/>'
            out+=tag(best.left+' / '+best.right,max(46,min(530,x(best.k)-40)),217)
    return out+'</svg>'

def examples(code,k,z):
    d=pd.read_csv(CACHE/(code+'.csv'),dtype=str)
    d['g']=d.original_path.str.split('/').str[1]
    d['num']=d.slip_id.str.split('-').str[-1].astype(int)
    a=d[d.num<=k].sort_values(['num','image_id'],ascending=[False,True]).drop_duplicates('g')
    b=d[d.num>k].sort_values(['num','image_id']).drop_duplicates('g')
    ab=a.merge(b,on='g')
    ab['span']=ab.num_y-ab.num_x
    out='<div class="tiles">'
    for r in ab.sort_values(['span','g']).head(4).itertuples():
        out+='<div><b>'+escape(r.g)+'</b><div>'
        for side in 'xy':
            raw=z.read(getattr(r,'original_path_'+side))
            uid=escape(getattr(r,'image_id_'+side))
            out+='<figure><img alt="'+uid+'" src="data:image/png;base64,'+b64encode(raw).decode()+'"><figcaption>'+uid+'</figcaption></figure>'
        out+='</div></div>'
    return out+'</div>'

def page():
    t="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>清华简 · 篇内书手核查</title>
<style>
body{margin:0;background:#f3f4ef;color:#172f31;font:16px/1.72 system-ui,"PingFang SC",sans-serif}main{max-width:950px;margin:auto;padding:4vw}h1,h2{font-family:"Songti SC",serif;line-height:1.38}h1{font-size:clamp(29px,4.6vw,48px);margin:16px 0}h2{font-size:26px;margin:1.7em 0 .5em}h3{margin:0}p{margin:.55em 0 1em}header{border-top:5px solid #146257;padding-top:20px}small,.small{font-size:14px;color:#516669}a,b,summary{color:#035d56}summary{cursor:pointer;font-weight:bold}section,details{background:white;border:1px solid #dce1dc;border-radius:12px;padding:20px;margin:14px 0;break-inside:avoid}table{border-collapse:collapse;min-width:100%;white-space:nowrap;font-size:15px;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:9px 11px;border-bottom:1px solid #dfe6df}td:first-child,th:first-child{text-align:left}th,tr.hit{background:#e3eeea}.table{overflow-x:auto}svg{width:100%;max-height:285px}.tiles{display:flex;flex-wrap:wrap;justify-content:space-around;text-align:center;gap:8px}.tiles>div{background:#f6f7f3;padding:8px;border-radius:7px}img{height:88px;width:73px;object-fit:contain}figure{display:inline-block;margin:4px}figcaption{font-size:12px}.key{font-size:14px;text-align:center;word-spacing:16px}.lead{font-size:19px}footer{border-top:1px solid #c5d2d1;margin-top:30px;padding:14px 0}li{margin:.35em 0}@media print{body{background:white}main{padding:0}}
</style><main><header><small>BAMBOOID　/　清华简书手鉴别　　2026.12.15</small>
<h1>同一篇里，哪里值得复核书手？</h1>
<p class="lead">26 篇中有两处图像风格变化通过两种检验。最值得先看《汤在啻门》第 9、10 简。现有证据还不能把任何一处定为换手。</p></header>
<h2>对原来 2,400 对测试题有什么影响？</h2>
<p>原测试里有 886 对来自同篇，全部标为同手。用二值笔迹的分界做标记，《越公其事》涉及 10 对，《汤在啻门》涉及 5 对。三次模型都把这 15 对判为同手。</p>
<section><div class="table"><table><tr><th>纳入复核的范围</th><th>跨界对数</th><th>原准确率</th><th>暂时剔除</th><th>假设全为异手</th></tr>"""
    for a in read('sensitivity').itertuples():
        label='两项检验均通过的 2 篇' if a.group=='main' else '放宽到单简检验通过的 9 篇'
        t+=f'<tr><td>{label}</td><td>{a.flagged}</td><td>{a.original:.2%}</td><td>{a.exclude:.2%}</td><td>{a.flip:.2%}</td></tr>'
    t+='''</table></div><p class="small">复用原模型三个种子的逐对预测，按种子取平均。只处理同篇且跨越候选分界的测试对，保持其余标签不变。剔除后分母随之缩小。最后一列是假设情景，不能当成真实准确率或整体误差下限。没有重新训练或修改标签。<a href="test_review.csv">逐对核查表</a></p></section>
<h2>方法一　追到简号，区分证据来源</h2>
<p>历史图片检索的 768 个匹配中，有 655 个能按源路径落到这 15,000 张单字图上。592 支简里，130 支至少有两种不同字形指向同一历史组，76 支只命中一个字种，386 支没有命中。历史组在同篇内没有给出互相冲突的归属，无法据此识别篇内异手。<a href="slip_links.csv">逐简证据</a> · <a href="glyph_links.csv">逐字匹配</a></p>
<p>另取主数据集外的《治政之道》和《治邦之道》合编实例。依照<a href="https://www.tsinghua.edu.cn/info/1182/50515.htm">清华整理报道</a>和<a href="https://repository.dl.itc.u-tokyo.ac.jp/record/2007569/files/ioc183003.pdf#page=114">东京大学译注所述各家意见</a>，将前卷 1–41 简列为 A，后卷除第 15 简外的 26 简列为 B。前卷 42、43 简和后卷第 15 简因归属或校补问题留待复核。这是按文献整理的参照组，尚未逐字鉴定。<a href="control_slips_joint.csv">70 简参照表</a></p>
<section><h3>仅凭背景，也能分清这两卷</h3><p>每次拿出一支简，比较它到其余 A、B 组中心的距离。下表统计与参照组归属一致的简数。共同预处理使用了全部图像，仅作诊断。</p>
<div class="table"><table><tr><th>图像信息</th><th>符合参照分组</th><th>前卷 42、43</th><th>后卷 15</th></tr>'''
    for v,l in [('binary','二值笔迹'),('flat','灰底保留墨迹'),('paper','仅背景碎片')]:
        a=read('centers_'+v)
        r=a.set_index('slip_id').closer
        t+=f'<tr><td><a href="centers_{v}.csv">{l}</a></td><td>{(a.ref==a.closer).sum()} / 67</td><td>{r["09A-42"]}、{r["09A-43"]}</td><td>{r["08D-15"]}</td></tr>'
    t+='''</table></div><p class="small">两组与分卷重合。图版、简材和处理方式都可能影响结果。整简平均也可能掩盖少量校改字，不能据此裁定三支争议简。</p></section>
<h2>方法三　沿简序找变化最大的地方</h2>
<p>不输入书手标签，对 36 篇逐篇检查。要求每简至少 8 张图、分界两侧各至少 4 简，共 26 篇、523 简、13,577 张单字图符合条件。逐简打乱顺序后，9 篇通过检验。再把相邻两简捆在一起打乱，两项都通过的剩下 2 篇。</p>
<p class="small">下图横轴为候选切点，纵轴为前后两段均值差异解释的总变异比例。圆点表示各条曲线的峰值，虚线标出二值笔迹的峰值。两篇候选的曲线用补回同一来源更多图像后的数据绘制，属于事后复核。原图按分界两边简号距离最小的四个共同字种自动选取，左前右后。</p>'''
    key='<div class="key"><b>● 二值笔迹</b> <span style="color:#5873bd">● 灰底墨迹</span> <span style="color:#bd7330">● 背景碎片</span></div>'
    with ZipFile(RAW/'glyphs.zip') as z:
        for c,k,name,note in [
          ('05E',9,'《汤在啻门》　9 / 10','原 482 张图的二值笔迹在 9 / 10 达峰，灰底墨迹在 6 / 7 达峰。补到 586 张后，两种笔迹视图均指向 9 / 10。背景峰值在 6 / 7，单简置换 p = 0.1842。已有研究将本篇与《管仲》等归于同一书手，值得先核查同一人的书写变化。'),
          ('07D',36,'《越公其事》　36 / 37','原样本第 36 简仅 7 字，扫描时跳过，故区间是 35 / 37。补回后有 2,330 张图入选，分界落在 36 / 37。仅背景也在 33 / 34 显著变化，且不校正字种时笔迹峰值移到 4 / 5，解释需更谨慎。')]:
            t+='<section><h3>'+name+'</h3><p>'+note+'</p>'+key+chart('expanded',c)+examples(c,k,z)+'</section>'
    t+='''<h2>有分界就能判为换手吗？</h2>
<p>在合编的两卷中，算法找到了物理卷界。再将<a href="https://doi.org/10.1163/24689246-20240003">李松儒认为同一人书写的《筮法》和《子产》</a>人为拼接，算法同样找到了交界，而且信号更强。篇章、材质或图版差异都可能造成这样的结果。</p>'''
    for scope,code,title in [('control','joint','分卷抄写的参照　《治政之道》与《治邦之道》'),('same','same','同手对照　《筮法》与《子产》')]:
        a=read(scope+'_scan').query('article==@code and view=="binary"').iloc[0]
        t+=f'<section><h3>{title}</h3><p>{a.eligible_slips} 简，二值笔迹峰值 {a.r2:.1%}，双简分块置换 p = {a.block_p:.4f}。</p>'+key+chart(scope,code)+'</section>'
    t+='''<p>单看《子产》，文献所述竹筒交界在 21 / 22，二值笔迹全篇扫描未通过检验。另一同手参照《系年》逐简置换 p = 0.0358，分块后 p = 0.1322。分块能减少部分误报，仍不能排除长距离连续变化。</p>
<details><summary>查看全部 26 篇的主扫描结果</summary><div class="table"><table><tr><th>篇名</th><th>简数</th><th>分界</th><th>峰值</th><th>单简 q</th><th>双简 q</th></tr>'''
    for a in read('main_scan').query('view=="binary"').sort_values('block_q').itertuples():
        h='hit' if max(a.q,a.block_q)<.05 else ''
        t+=f'<tr class="{h}"><td>{a.title}</td><td>{a.eligible_slips}</td><td>{a.left.split("-")[1]} / {a.right.split("-")[1]}</td><td>{a.r2:.1%}</td><td>{a.q:.4f}</td><td>{a.block_q:.4f}</td></tr>'
    t+='''</table></div></details>
<details><summary>计算方法、局限与复核资料</summary>
<p>历史检索要求双向最近邻、相似度至少 0.95、第一与第二候选差至少 0.10。同一简的两个不同字种属于同一历史组才记录为候选，不给未匹配的单字补标签。</p>
<p>冻结 DINOv2 第 6、9 层图块特征分别取平均，在篇内中心化并归一化。每字减去同字种向量之和除以该字种频次加 3 的结果，再在每支简内平均。背景视图从分割墨迹以外的区域抽取并重排小块。分割错误仍可能带入字迹。</p>
<p>按简号排序，合编例按 09A 1–43、08D 14、1–13、15–27 的顺序。简号不一定是实际抄写次序。每篇只搜索一个主切点，以段间平方和占总平方和的最大值为统计量。每次置换重新搜索全部切点，随机置换 4,999 次，双简块数不超过 6 时枚举。两种检验分别对 26 篇进行 BH 校正，均要求 q &lt; 0.05。q 不能解释为换手概率。补图和对照使用未校正 p 值。无法排除交替书写、零星校改或未覆盖篇目中的异手。</p>
<p><a href="main_scan.csv">原始扫描</a> · <a href="expanded_scan.csv">补图复核</a> · <a href="expanded_thresholds.csv">每简字数门槛</a> · <a href="control_scan.csv">外部对照</a> · <a href="same_scan.csv">同手拼接</a> · <a href="sensitivity.csv">敏感性分析</a></p></details>
<footer class="small">文献补充　<a href="https://www.tsinghua.edu.cn/info/1662/123680.htm">李松儒谈清华简的书手</a>　<a href="https://m.fx361.com/news/2020/0104/12122601.html">《筮法》与《子产》字迹研究及《汤在啻门》相关注释</a><br>本地复核材料　·　字图来自 <a href="https://huggingface.co/datasets/chen-yingfa/CHUBS/tree/c32ac9e157bf309255a6d22553fddefbac5212e8">CHUBS</a>，原始 PNG 字节未改动（<a href="https://www.apache.org/licenses/LICENSE-2.0">Apache 2.0</a>）　·　没有修改训练集或测试集</footer></main></html>'''
    (OUT/'index.html').write_text(t,encoding='utf8')

if __name__=='__main__':
    page()
