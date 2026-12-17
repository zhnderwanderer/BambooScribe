"""Render a standalone, searchable review index from the frozen CSVs."""

import json

from .scribe_evidence import OUT, items


def render(out=OUT):
    data = {k: items(out / (k + ".csv")) for k in ("evidence", "weak_labels", "conflicts", "coverage")}
    package = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    stats = json.loads((out / "summary.json").read_text(encoding="utf8"))
    page = HTML.replace("__DATA__", package)
    for k in ("counted", "weak_glyphs", "weak_slips", "sources", "approved"):
        page = page.replace("@@" + k + "@@", str(stats[k]))
    (out / "index.html").write_text(page, encoding="utf8")


HTML = r"""<!doctype html>
<html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>清华简书手证据索引 · BambooScribe</title>
<style>
*{box-sizing:border-box}body{margin:0;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#1e3935;background:#f6f5ef}
main{max-width:1200px;margin:auto;padding:32px 28px}header{border-top:4px solid #1f5549;padding:22px 0 5px}
h1{font:700 clamp(27px,4vw,42px)/1.3 "Songti SC",SimSun,serif;margin:8px 0 12px;letter-spacing:1px}
.brand{letter-spacing:2px;color:#86602d;font-size:13px;font-weight:bold}p{margin:5px 0 12px}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:#487268;color:#f8f9f5;margin:20px 0 24px}
.metrics span{padding:14px 20px;background:#1b5045;font-size:14px}.metrics b{font-size:29px;margin-right:10px;font-variant-numeric:tabular-nums}
button,input,select{font:inherit;color:inherit;border:1px solid #bdccc6;background:#fff;border-radius:5px;padding:7px 13px}
button{cursor:pointer}button[aria-pressed=true]{background:#195448;color:white;border-color:#195448}button:disabled{opacity:.45;cursor:auto}
nav,.controls,footer{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:14px 0}.controls input{width:min(100%,420px)}
#hint,small{color:#536761}#count{margin-left:auto;font-size:14px}#box{overflow:auto}
table{border-collapse:collapse;width:100%;text-align:left;min-width:780px;background:white}th,td{padding:12px;vertical-align:top;border-bottom:1px solid #dfe6e2}
th{background:#e3ece5;font-size:14px}strong{font-weight:600}td:nth-child(1){min-width:83px}td:nth-child(2){min-width:145px}
small{display:block;font-size:13px;line-height:1.6}a{color:#08624b;text-underline-offset:3px}details{max-width:400px}summary{cursor:pointer}
mark{color:#9b4122;background:#fff2e2;padding:1px 6px}footer{font-size:14px}#next{margin-right:auto}
@media(max-width:720px){main{padding:15px}.metrics{grid-template-columns:repeat(2,1fr)}.metrics span{padding:8px}.metrics b{font-size:24px}nav button{font-size:14px;padding:6px 8px}}
</style></head><body><main>
<header><span class=brand>BAMBOOSCRIBE　/　文献试采 01</span><h1>清华简书手证据索引</h1>
<p>查阅 @@sources@@ 个来源。文献判断按原始观点计数，字图按项目编号去重。每条记录都需要人工复核。</p></header>
<div class=metrics><span><b>@@counted@@</b>条候选判断</span><span><b>@@weak_glyphs@@</b>张弱标注字图</span><span><b>@@weak_slips@@</b>支简涉及例字</span><span><b>@@approved@@</b>条人工核准</span></div>
<nav id=nav></nav><p id=hint></p>
<div class=controls><input id=q type=search placeholder="输入篇名、作者、字图或证据编号" aria-label="搜索"><select id=filter aria-label="筛选"></select>
<button id=reset>重置</button><span id=count aria-live=polite></span></div>
<div id=box><table><thead id=head></thead><tbody id=body></tbody></table></div>
<footer><button id=prev>上一页</button><span id=num></span><button id=next>下一页</button>
<a href="evidence.csv">证据 CSV</a><a href="weak_labels.csv">弱标签 CSV</a><a href="comparison.csv">全部篇对</a><a href="README.md">统计口径</a></footer>
</main><script>
const data=__DATA__, $=id=>document.getElementById(id);
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const sub=s=>'<small>'+esc(s)+'</small>', b=s=>'<strong>'+esc(s)+'</strong>';
const source=(r,t)=>/^https?:\/\//.test(r.url)?'<a href="'+esc(r.url)+'" target="_blank" rel="noopener noreferrer">'+esc(t)+'</a>':esc(t);
const groups={'xiao2024:A':'肖芸晓 A','yue_shi2018:A':'史桢英 A','yue_shi2018:B':'史桢英 B'};
const people=Object.fromEntries(data.evidence.map(r=>[r.id,r.author+' '+r.year]));
const ids=s=>s.split(' ').filter(Boolean).map(i=>'<button data-id="'+esc(i)+'">'+esc(i)+'</button> '+sub(people[i])).join('');
const tabs={
evidence:['文献判断','默认显示计入的候选。可切换到转引、背景及编号存疑项，点开出处可查看原文短引。',['编号','判断与范围','涉及对象','出处与核查说明'],
r=>[b(r.id)+sub(r.category),b(r.label+' · '+r.level)+sub('范围　'+r.scope+' / '+(r.articles||'集外'))+sub(r.position),
esc(r.left)+'<br>'+esc(r.right)+sub(r.certainty+' · '+r.stance),
source(r,r.author+'（'+r.year+'）')+sub(r.note)+'<details><summary>引文与定位</summary>'+esc(r.title)+sub(r.locator)+'「'+esc(r.quote)+'」'+sub(r.origin)+sub(r.access)+sub('同源主项 '+(r.duplicate_of||r.id)+' · 建集关联 '+(r.used_chain==='True'?'有':'未标出')+' · 事后调查 '+(r.posthoc==='True'?'是':'否'))+'</details>'],
['计入','同手','异手','校补','简组与字位','集内','混合','集外','同链','存疑','背景','全部']],
weak_labels:['字图弱标签','组名只在各自文献内有效。肖文与史文的 A 不能合并，史文两组的异手判断有争议。',['字图编号','篇目与字形','文内分组','文献定位'],
r=>[b(r.image_id),esc(r.title)+'　'+b(r.glyph),esc(groups[r.source_group])+sub(r.method),source(r,r.locator)+sub(r.review)],['全部',...Object.values(groups)]],
conflicts:['冲突篇对','每行是一对篇目。点击证据编号可回到具体来源，同一分组会涉及多行。',['篇目一','篇目二','同手出处','异手出处'],
r=>[b(r.title_a)+sub(r.a),b(r.title_b)+sub(r.b),ids(r.same),ids(r.different)],['全部']],
coverage:['篇目覆盖','同一判断可涉及多篇，行数不可累加。例字列只统计释字和坐标筛选，图版单独对齐的校补字另列。',['编号','篇名','项目简数 / 字图数','文章记录数','初筛例字 / 涉及简数'],
r=>[b(r.code),esc(r.title),esc(r.slips+' / '+r.images),b(r.records)+sub(r.claim_ids),esc(r.examples+' / '+r.example_slips)],['全部']]};
let tab,page,limit=18;
const simplify=s=>Array.from(String(s).toLowerCase()).map(c=>{let i='誥訓門說辭鵠湯處於壽鄭規問儀產餘晉趙簡氣屬華寫補異跡楨蕭順傑曉許別書'.indexOf(c);return i<0?c:'诰训门说辞鹄汤处于寿郑规问仪产余晋赵简气属华写补异迹桢萧顺杰晓许别书'[i]}).join('');
function draw(){
 const q=simplify($('q').value.trim()), f=$('filter').value;
 const rows=data[tab].filter(r=>(f==='全部'||f===r.category||(r.category==='计入'&&(f===r.label||f==='简组与字位'&&['简组','简号','字位','局部'].includes(r.level)||f==='集'+r.scope||f===r.scope))||f===groups[r.source_group])&&(tab==='evidence'&&/^[a-z][0-9]{2}$/.test(q)?r.id.toLowerCase()===q:simplify([...Object.values(r),groups[r.source_group]||''].join(' ')).includes(q)));
 const n=Math.max(1,Math.ceil(rows.length/limit)); page=Math.min(page,n-1);
 $('body').innerHTML=rows.slice(page*limit,(page+1)*limit).map(r=>'<tr>'+tabs[tab][3](r).map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')||'<tr><td colspan="5">未找到匹配项</td></tr>';
 $('count').textContent=rows.length+' 条匹配';$('num').textContent=(page+1)+' / '+n;$('prev').disabled=!page;$('next').disabled=page+1>=n;
}
function choose(k,id=''){
 tab=k;page=0;$('q').value=id;
 $('nav').innerHTML=Object.keys(tabs).map(name=>'<button aria-pressed="'+(k===name)+'" data-tab="'+name+'">'+tabs[name][0]+'</button>').join('');
 $('hint').textContent=tabs[k][1];$('head').innerHTML='<tr>'+tabs[k][2].map(c=>'<th>'+esc(c)+'</th>').join('')+'</tr>';
 $('filter').innerHTML=tabs[k][4].map(t=>'<option>'+t+'</option>').join('');if(id)$('filter').value='全部';draw();
}
$('nav').onclick=e=>{if(e.target.dataset.tab)choose(e.target.dataset.tab)};
$('box').onclick=e=>{if(e.target.dataset.id)choose('evidence',e.target.dataset.id)};
$('reset').onclick=()=>choose(tab);$('prev').onclick=()=>{page--;draw()};$('next').onclick=()=>{page++;draw()};
$('filter').onchange=$('q').oninput=()=>{page=0;draw()};choose('evidence');
</script></body></html>"""


if __name__ == "__main__":
    render()
