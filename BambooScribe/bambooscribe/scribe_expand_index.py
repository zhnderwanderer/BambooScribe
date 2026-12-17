"""Generate a standalone review index for the second round."""

import json

PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>清华简书手 · 字例复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5f0;color:#243a35;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1380px;margin:auto;padding:32px 4vw 46px}header,nav,section,.line{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
header,.line{justify-content:space-between}small,.dim{color:#536962}small{letter-spacing:.12em;font-size:12px}
h1{margin:.2em 0;font:600 clamp(27px,4vw,40px)/1.3 "Songti SC",SimSun,serif}p{margin:6px 0 20px}a{color:#136457;text-underline-offset:3px}
a:hover{color:#993e18}button,input,select{font:inherit;color:inherit;padding:8px 13px;border:1px solid #c7d1ca;background:white;border-radius:6px}
button{cursor:pointer}button:hover{border-color:#255744}button:disabled{opacity:.45;cursor:default}
nav{gap:7px;margin:16px 0}nav button{flex:1;text-align:left;min-width:136px}
nav b{font-size:25px;display:block;font-variant-numeric:tabular-nums}button.on{background:#184b41;color:#fff;border-color:#184b41}
section{margin-top:20px}input{flex:2;min-width:210px}select{max-width:100%}.line{margin:12px 0;font-size:14px}
.line button{padding:4px 13px}#page{margin:0 10px}.box{background:white;border:1px solid #ced6cf;border-radius:8px;overflow:auto;max-height:64vh}
table{border-collapse:collapse;width:100%;min-width:950px}td,th{padding:12px 14px;text-align:left;border-bottom:1px solid #e2e6e3}
td{vertical-align:top;font-size:14px}th{position:sticky;top:0;background:#e4ebe5;font-size:13px}tr:hover{background:#faf8f2}
td:nth-child(-n+3){white-space:nowrap}td:nth-child(4){width:24%}td:nth-child(5){width:32%}
code{font:bold 14px/1.7 Consolas,monospace}em{font-style:normal;color:#934322;font-size:12px;margin-left:6px}
.glyph{font:22px "Songti SC",SimSun,serif}footer{margin-top:16px;font-size:13px}
</style>
<main><header><div><small>BAMBOOSCRIBE　/　文献复核　02</small><h1>清华简书手字例索引</h1></div>
<div><a href="weak_labels.csv" download>主表 CSV</a>　<a href="added.csv" download>本轮新增 CSV</a>　<a href="README.md">核验说明</a></div></header>
<div id="summary"></div><nav id="tabs"></nav><p id="note"></p>
<section><input type="search" id="q" placeholder="搜索篇名、简号、字形、图号或出处" aria-label="搜索">
<select id="group" aria-label="来源组"></select><select id="how" aria-label="定位方式"></select><button id="reset">重置筛选</button></section>
<div class="line"><span id="count" aria-live="polite"></span><div><button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button></div></div>
<div class="box" id="box"><table><thead><tr><th>字图编号 / 篇名</th><th>库内释字</th><th>来源与组号</th><th>原文位置 ↗</th><th>对齐依据</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<footer>各组编号仅在同一来源内有效。史桢英的两组是否异手有争议。所有记录均待专家核准，不宜用作独立测试答案。<br>
<a href="set_only.csv">同简集合 CSV</a>　<a href="reserve.csv">间接线索 CSV</a>　<a href="../index.html">首轮文献与争议索引</a></footer></main>
<script>
const data=__ROWS__, stats=__STATS__, $=id=>document.getElementById(id), limit=50;
const names={xiao2024:'肖芸晓',yue_shi2018:'史桢英',cr_lai:'赖怡璇',cr_li2020b:'李松儒'};
const group=r=>names[r.source]+' '+r.source_group.split(':')[1];
const views=[
 ['主表字图',r=>r.grade==='direct','每张字图只计一次，可按原文图形或明确的释字与简号定位。'],
 ['本轮新增',r=>r.grade==='direct'&&!r.previous,'已从主表扣除首轮 450 个图号。下表仅显示本轮新找到的字图。'],
 ['同简集合',r=>r.grade==='set','原表同简同字的例数与原库相等，但个别字图与原表的对应顺序仍未确定。'],
 ['间接线索',r=>r.grade==='indirect','含转引、异释、残损和未标简号的引文，未计入主表或同简集合。']];
let current=0, page=0, available=[];
$('summary').textContent='主表覆盖 '+stats.direct.article+' 个篇目标识、'+stats.direct.slip_id+' 支简，占 15,000 张字图的 '+(stats.direct.image_id/150).toFixed(2)+'%。覆盖一支简表示至少定位到其中一个字。';
function add(el,tag,txt,cls=''){let item=document.createElement(tag);item.textContent=txt;item.className=cls;el.append(item);return item}
views.forEach(([key,test],i)=>{let button=add($('tabs'),'button',key);add(button,'b',data.filter(test).length);button.onclick=()=>choose(i)});
function options(el,title,values){
 el.replaceChildren(new Option(title,''));
 for(let x of [...new Set(values)].sort()) el.add(new Option(x,x));
}
function choose(i){
 current=i;available=data.filter(views[i][1]);$('q').value='';
 [...$('tabs').children].forEach((b,j)=>{b.className=j===i?'on':'';b.setAttribute('aria-pressed',j===i)});
 $('note').textContent=views[i][2];
 options($('group'),'全部来源组',available.map(group));options($('how'),'全部定位方式',available.map(r=>r.alignment));draw();
}
function draw(p=0){
 const search=$('q').value.toLowerCase().trim().split(/\s+/);
 const result=available.filter(r=>{
  if(($('group').value&&group(r)!==$('group').value)||($('how').value&&r.alignment!==$('how').value))return false;
  const text=[r.image_id,r.slip_id,r.title,r.glyph,r.printed,group(r),r.source_group,r.locator,r.method,r.alignment].join(' ').toLowerCase();
  return search.every(q=>text.includes(q));
 });
 const max=Math.max(1,Math.ceil(result.length/limit));page=Math.min(max-1,Math.max(p,0));
 $('prev').disabled=page===0;$('next').disabled=page===max-1;$('page').textContent=(page+1)+' / '+max;
 $('count').textContent=result.length+' 条匹配';$('rows').replaceChildren();$('box').scrollTop=0;
 for (const r of result.slice(page*limit,(page+1)*limit)){
  let tr=add($('rows'),'tr',''),a=add(tr,'td','');add(a,'code',r.image_id);if(!r.previous&&r.grade==='direct')add(a,'em','新增');add(a,'div',r.title,'dim');
  let g=add(tr,'td','');add(g,'div',r.glyph,'glyph');if(r.printed!==r.glyph)add(g,'div','文中 '+r.printed,'dim');
  let s=add(tr,'td',group(r));add(s,'div',r.disputed?'分组有争议':r.used_for_build?'建集来源':'待复核','dim');
  let link=add(add(tr,'td',''),'a',r.locator);link.href=r.url;link.target='_blank';link.rel='noopener noreferrer';
  let m=add(tr,'td','');add(m,'b',r.alignment);add(m,'div',r.method,'dim');
 }
 if(!result.length){let td=add(add($('rows'),'tr',''),'td','没有匹配的字图，请调整筛选条件。');td.colSpan=5;}
}
$('reset').onclick=()=>choose(current);$('prev').onclick=()=>draw(page-1);$('next').onclick=()=>draw(page+1);
for(const key of ['q','group','how'])$(key).oninput=()=>draw();choose(0);
</script></html>"""


def render(rows, stats):
    def encode(obj):
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")

    return PAGE.replace("__STATS__", encode(stats)).replace("__ROWS__", encode(rows))
