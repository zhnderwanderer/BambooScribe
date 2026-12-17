import fs from "node:fs/promises";
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const makeSpeakerNotesParagraphs = ({cues, sources}) =>
  ["Notes", ...cues, "", "", "Sources", ...sources].join("\n");
const presentation=Presentation.create({slideSize:{width:1280,height:720}});presentation.slides.add({width:1280,height:720});let input={files:{
  "A": "media/A.jpg",
  "B": "media/B.jpg",
  "C": "media/C.jpg",
  "tian": "media/tian.jpg",
  "huo": "media/huo.jpg",
  "wa": "media/wangA.png",
  "wb": "media/wangB.png",
  "cover": "media/plate3.jpg"
}};
const W=1280,F="Microsoft YaHei",ink="#153D38",jade="#166759",bg="#F9F7F1",white="#FFFFFF",pale="#E0EFE7",rust="#A64026",peach="#F6E5DB",dark="#122F2B",grey="#455D58",tan="#DCC49F",muted="#B7CEC4",deep="#173E37";
const no={style:"solid",fill:"none",width:0}, rect=(left,top,width,height)=>({left,top,width,height});
const tx=(s,name,str,x,y,w,ht,size,c=ink,b=true,align="left",va="middle")=>{let z=s.shapes.add({name,geometry:"textbox",position:rect(x,y,w,ht),fill:"none",line:no});z.text=str;z.text.style={typeface:F,fontSize:size+"pt",alignment:align,verticalAlignment:va,bold:b,color:c,insets:0,wrap:"square",autoFit:"none"};return z};
const image=(s,key,x,y,w,ht,alt,fit="contain")=>s.images.add({blob:img[key],contentType:input.files[key].endsWith(".png")?"image/png":"image/jpeg",fit,alt,position:rect(x,y,w,ht)});
const notes=(s,i)=>{s.speakerNotes.text=input.notes[i-input.from];};
const tx2=(s,txt,x,y,w,ht,pt=19,c=grey,b=false,align="left")=>tx(s,'Explanation',txt,x,y,w,ht,pt,c,b,align);
const head=(s,txt,subtitle='',inv=false)=>{s.background.fill=inv?deep:bg;tx(s,"Title",txt,65,48,1150,69,33,inv?white:ink);if(subtitle)tx(s,"Subtitle",subtitle,68,130,1145,66,18,inv?muted:grey,false,'left','top')};
const foot=(s,txt,inv=false)=>{let x=tx(s,'Footnote',txt,68,657,1120,33,11,inv?muted:grey,false);x.text.italic=true};
const para=(s,txt,x,y,w,ht,pt=19,col=ink,bold=true)=>tx(s,"Panel heading",txt,x,y,w,ht,pt,col,bold);
const make=(i,ttl,sub='',inv=false)=>{const s=presentation.slides.add({width:1280,height:720});head(s,ttl,sub,inv);notes(s,i);return s};
const tbl=(s,arr,x,y,widths,rh,opts={})=>{let rr=arr.length,cc=widths.length,heights=[opts.hh||62,...arr.slice(1).map(()=>rh)],t=s.tables.add({rows:rr,columns:cc,left:x,top:y,width:widths.reduce((a,b)=>a+b,0),height:heights.reduce((a,b)=>a+b,0),columnWidths:widths,values:arr});t.styleOptions={firstRow:false,bandRow:false,bandCol:false,firstCol:false,lastRow:false,lastCol:false};for(let i=0;i<rr;i++){t.rows[i].height=heights[i];for(let j=0;j<cc;j++){let key=i+'_'+j,hot=opts.hot?.includes(key),hl=opts.good?.includes(key),fill=i===0?ink:hot?peach:hl?pale:i%2?'#FFFDF8':'#EEF0E9',c=t.getCell(i,j);c.fill=fill;c.anchor="center";c.margins={left:16,right:16,top:6,bottom:6};let br={style:'solid',fill:bg,width:2};c.borders={top:br,bottom:br,left:br,right:br};c.text.style={typeface:F,fontSize:(i===0?(opts.hs||17):(opts.ps||19))+'pt',color:i===0?white:hot?rust:hl?jade:ink,bold:i===0||!!hl||!!hot,alignment:(opts.left||[0]).includes(j)?'left':'right',verticalAlignment:"middle",autoFit:"none",wrap:"square"}}}return t};
const chart=(s,x,y,w,ht,cats,vals,label,max=1,step=0.25,format='0.00%',cols=[])=>{let f={typeface:F,fontSize:22,fill:ink},u={typeface:F,fontSize:18,fill:grey};let data={name:label,values:vals,fill:jade,valuesFormatCode:format};if(cols.length)data.points=cols.map((v,i)=>({idx:i,fill:v}));let c=s.charts.add("bar",{position:rect(x,y,w,ht),hasLegend:false,barOptions:{direction:"column",grouping:"clustered",gapWidth:76},categories:cats,series:[data],xAxis:{textStyle:f,line:{style:'solid',width:1,fill:"#CDDAD1"}},yAxis:{min:0,max,majorUnit:step,numberFormatCode:format.endsWith('%')?'0%':'0',textStyle:u,majorGridlines:{style:'solid',fill:'#D5E0DA',width:1}},dataLabels:{position:'outEnd',showValue:true,showLegendKey:false,showCategoryName:false,showSeriesName:false,numberFormatCode:format,numberFormatSourceLinked:false,textStyle:{typeface:F,fontSize:24,bold:true,fill:ink}}});return c};

const img={};for(let [k,p] of Object.entries(input.files)){let b=await fs.readFile(p);img[k]=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength)}

{input.from=1;input.notes=[[["第一位讲者　00:00 至 00:20","各位老师好。我们想研究一个和抄写有关的问题。抄完这篇竹简的人，会不会还抄过另一篇？我们从两个单字入手，看看计算机能给研究者什么线索。"],["BambooScribe，reports/mdr_k1/汇报故事线.md，课程登记题目。","封面图取自《文汇报》清华简整理成果报道的图版照片，2019 年 11 月 22 日。https://whb-oss.oss-cn-shanghai.aliyuncs.com/zhuzhan/jjl/20191122/304628.html"]]].map(([cues,sources])=>makeSpeakerNotesParagraphs({cues,sources}));
let s=presentation.slides.getItem(0);s.background.fill=dark;image(s,'cover',650,0,630,720,'清华大学藏战国竹简图版','cover');tx(s,'Course','机器学习课程设计答辩',62,62,545,45,17,tan,false);tx(s,'Title','基于度量学习的\n清华简书手鉴别',60,204,560,199,46,white,true);tx(s,'Subtitle','模型消融、标签复核与跨篇泛化',64,431,560,60,20,muted,false);tx(s,'Group','BambooScribe 研究小组',64,602,550,47,17,white,true);notes(s,1);
}

{input.from=2;input.notes=[[["第一位讲者　00:20 至 01:00","我想先请大家帮我们标一条数据。这三个字都释作“吳”。如果有一栏要填书手编号，你会给它们同一个号码吗？也可以先空着。","停两秒，等听众做出选择。","现在补充一条信息。它们来自《越公其事》的同一支简。你会改变答案吗？请记住中间的 B，有一道关于它的题，我们把模型重训三次，按旧答案，三次都错了。"],["CHUBS 字图，按演示顺序为 07D-72-28、07D-72-21、07D-72-33。三张均为原始裁片，未按原简位置排列。","BambooScribe，reports/scribe_evidence/local_candidates.csv 第 Y10 项，same_slip/all_assumed.csv 的 07D-72-21、28、33。"]],[["第一位讲者　01:00 至 01:55","我们沿用 Wang 等人的单字验证任务。给两张字图，字可以不同，目标是估计两字是否可能出自同一只手。原论文的全套字对无法还原，我们用 CHUBS 字图重建数据，把 592 支简按篇暂定为 11 个候选组。","比较时，我们问两个问题。两张图彼此像不像？它们各自像哪些参考组？我们冻结 DINOv2，用 ArcFace 学习笔迹向量，让岭回归计算参考组响应，再补充笔画方向和轮廓信息。","我们先固定两项核心特征，再由数值算法从训练数据中选出另外十四项。最后用逻辑回归给字对打分。文献挖掘 Agent 稍后才会出现。"],["BambooScribe，reports/research_overview/README.md，第 1 节与第 3 节。","Wang 等，Tsinghua bamboo slip scribe verification using Siamese networks，npj Heritage Science，2026。https://www.nature.com/articles/s40494-026-02416-8"]],[["第一位讲者　01:55 至 02:40","第一轮先按简划分。放进测试集的简，训练和验证都看不到。固定 2,400 对，同组和异组各一半。这里的同组是我们的候选标签，真实归属还需要证据。","把两种外部方法放在这套划分上重建，三次平均下来，我们比 MDR-Net 单字版净多判对了约 63 对。","我们自己的起点是 88.51%。这次提高了 5.71 个百分点。要解释这五分多到底从哪里来，先得弄清楚新旧方法知道的答案是不是一样多。"],["BambooScribe，Git 85ec070，reports/arc15k/README.md 与 summary.csv。","BambooScribe，Git 85ec070，reports/mdr_k1/README.md，同题复核及前 500 名统计。","BambooScribe 仓库 README 的本地模型对照。三次种子为 42、123、2026。对 MDR-Net 分别净增 61、89、40 对。"]],[["第一位讲者　02:40 至 03:45","先看前两行。早期方法能看到的是训练字对的关系。我们让新方案也只用这些关系，把正对相连的字归到匿名组，最后仍用 16 项特征和 SVM。平均每次净多判对不到四道，重采样区间跨过零。","再看后两行。保持融合和逻辑回归的流程，用匿名组训练是 88.90%，换成每张训练图都带候选组号，才到了 94.22%。","匿名组还改变了能用于投影学习的图数和分组结构。我们没法把五分多全算给网络，也没法分别给每张标签定价。接下来固定监督，单独改方法。"],["BambooScribe，Git 85ec070，reports/arc15k/README.md 与 summary.csv。","reports/arc15k/paired.csv。配对差值按未舍入结果为 +0.15 个百分点，按简重采样的 95% 区间为 −0.72 至 +1.25 个百分点。","pairs_25_fusion_efe16_lr 与 mix_25_fusion_efe16_lr 的准确率分别为 88.90% 和 94.22%。"]],[["第一位讲者　03:45 至 05:00","第一个对照固定 11 类标签，也固定用分布内积来评分。我们只把训练时的角度间隔从零调到 0.25 弧度，让模型更严格地区分相近的候选组。跨篇同组的召回率高出 7.54 个百分点，整套题平均多判对 32 对。","第二个对照固定已经学好的投影，两边都选 16 项，再用逻辑回归。右侧这一行额外允许算法从 94 个传统比较量中选特征。每 1,200 对异组字，平均少误认约 30 对，但跨篇同组召回的点估计也略低。","这两次消融各有自己的对照，不能把增益相加。它们帮我们区分了两种目标，一种是尽量找回线索，一种是减少误报。","交给第二位讲者。如果专家只能复核 500 对，哪种本事对他更有用？"],["BambooScribe，Git 85ec070，reports/arc15k/README.md 与 summary.csv。","第一组比较 mix_0_head_posterior 与 mix_25_head_posterior，准确率 91.36% 和 92.69%。","第二组比较 mix_25_head_efe16_lr 与 mix_25_fusion_efe16_lr，准确率 92.90% 和 94.22%。跨篇同组召回降幅的配对区间跨零。"]]].map(([cues,sources])=>makeSpeakerNotesParagraphs({cues,sources}));
{
const s=make(2,'这三个「吳」，你会给它们同一个书手编号吗？','请看笔画的转折、起收笔和各部分的位置');
for(const [i,k] of ['A','B','C'].entries()){let mid=262+i*376;image(s,k,mid-152,221,304,239,'《越公其事》简 72 的「吳」'+k);tx(s,'Glyph label',k,mid-75,476,150,61,25,i===1?rust:ink,true,'center')}
tx(s,'Audience question','你愿意填同一个编号、分开填写，还是先留空？',68,565,1144,60,22,jade,true,'center');
foot(s,'图源为 CHUBS 字库，三张原始单字裁图按演示顺序排列。')
}
{
const s=make(3,'两个不同的字，怎么判断是否出自同一只手？','从 CHUBS 重建 15,000 张字图，覆盖 592 支简。第一版按篇暂定 11 个候选书手组');
para(s,'字形和笔迹有多像？',68,225,428,56,23);
tx2(s,'DINOv2 提取视觉特征，ArcFace 学习笔迹向量。\n传统视觉特征补充笔画方向、纹理和轮廓。',508,205,709,103,18);
para(s,'各自像哪些参考组？',68,363,429,57,23);
tx2(s,'岭回归估计每个字对各参考组的响应。\n再比较两排响应，看它们是否指向相同的组。',508,341,701,104,18);
para(s,'怎样合成一个判断？',68,500,429,58,23);
tx2(s,'算法从 1,953 个候选量中选出 16 项。\n逻辑回归给字对打分，验证集决定判别阈值。',508,480,701,101,18);
foot(s,'参考 Wang 等（2026）的单字验证任务。候选组由本项目推定，分数衡量模型与候选分组的一致程度。')
}
{
let s=make(4,'原融合模型在常规测试中达到 94.22%','三种方法在本地使用同一划分。测试简未参与训练，11 个候选组均在训练中出现过');
chart(s,66,215,723,369,['原融合模型','MDR-Net K=1','Wang 孪生网络'],[.9422,.9158,.8096],'测试准确率',1,.25,'0.00%',[jade,'#718E83','#9EADA4']);
tx(s,'Comparison','平均多判对约 63 对',827,232,390,72,24,jade,true);
tx2(s,'以 MDR-Net K=1 为参照，\n两者回答相同的 2,400 道题。',829,310,392,95,17);
tx2(s,'项目早期的 SVM 为 88.51%。\n这 5.71 个百分点的提升，\n有多少来自模型本身？',828,427,391,154,18,ink,true);
foot(s,'以简为单位划分训练、验证和测试集。测试字对中同组、异组各 1,200 对。图中为三个随机种子的均值。')
}
{
const s=make(5,'只用训练字对时，加入投影的优势很小','监督对照中，匿名组只来自训练正对的连通关系。完整监督则给每张训练图提供候选组号');
tbl(s,[['方案','投影能用的分组信息','测试准确率'],['早期 SVM','无投影，仅使用训练字对','88.51%'],['投影融合与 SVM','匿名组','88.67%'],['投影融合与逻辑回归','匿名组','88.90%'],['投影融合与逻辑回归','完整的 11 类候选标签','94.22%']],68,198,[415,478,249],64,{left:[0,1],good:['4_2'],hot:['2_2'],ps:17.5,hh:58});
tx2(s,'前两行平均只差不到 4 对。完整监督还改变了参与投影训练的图数和分组方式。',68,549,1150,78,19,ink,true);
foot(s,'同一批 2,400 对，三个种子。前两项之差的 95% 配对重采样区间为 −0.72 至 +1.25 个百分点。')
}
{
const s=make(6,'角度间隔提高跨篇召回，特征融合减少误认','固定 11 类监督，分两组做消融。每项实验只与自己的对照比较');
tbl(s,[['改动','观察指标','改动前','改动后'],['角度间隔从 0 调至 0.25 弧度','跨篇同组召回率','79.30%','86.84%'],['额外开放 94 个比较量供选择','异组误认率','6.28%','3.78%']],68,205,[434,301,203,204],81,{left:[0,1],ps:17.5,good:['1_3','2_3']});
para(s,'角度间隔实验',69,482,488,54,20);para(s,'特征融合实验',660,482,511,54,20);
tx2(s,'固定分布内积评分。全部 2,400 对中，\n平均多判对 32 对。',69,537,540,89,17.5);
tx2(s,'固定投影，仍选 16 项做逻辑回归。\n跨篇同组召回率从 83.23% 降至 80.79%。',660,537,552,89,17.5);
foot(s,'常规测试的三种子均值。融合实验中跨篇同组召回率的降幅尚不稳定。两组消融的收益不能相加。')
}
}

{input.from=7;input.notes=[[["第二位讲者　05:00 至 05:45","假设一位专家今天只能核对 500 对字。我们按各自的得分，给他两份清单。只看同组的比例，两边都超过 99%，我们的清单还平均多了两对。","但专家说，我要找的是哪两篇材料可能有笔迹联系。这时我们再数一遍，名单里既跨篇又标成同组的，我们只有 77 对，MDR-Net 约有 177 对。","这大约一百对的数量差，足以改变我们交给专家的是哪一份清单。为什么一个拿到高分的模型，会漏掉这些线索？"],["BambooScribe，Git 85ec070，reports/mdr_k1/README.md，同题复核及前 500 名统计。","同一批 2,400 对内分别按分数取前 500 名。原融合模型同组数为 500、499、499，跨篇同组数为 76、80、75。MDR-Net 对应均值为 497.33 和 177.33。"]],[["第二位讲者　05:45 至 06:35","我们把图像全部收走，只告诉一条规则。同篇猜同组，跨篇猜异组。看表格的左上角和右下角，886 加 1,200，就能答对 2,086 道。这个规则却漏掉了全部 314 对跨篇同组字。","还有个更值得注意的数字。请看右上角的零。旧版按篇给一个候选组，即使一篇中真有两个人接力抄写，也没有一道题会奖励模型发现换手。","图像模型从未拿到篇号。这一步检查的是出题方式。下一步才去检查，图像中会不会也有类似的线索。"],["BambooScribe，reports/research_overview/README.md，第 1 节。","Git 85ec070，reports/arc15k/decisions.csv，按篇号是否相同与参考标签分组计数。"]],[["第二位讲者　06:35 至 07:25","图里这个“王”能看见纵向的纹理。右图把背景换成统一灰色，保留笔画的浓淡。我们用单路特征做独立实验，每换一种输入，都从头训练对应的方法。","看原图是 92.97%，填平背景后降到 87.76%。我们又去掉墨迹，把剩下的背景切块重排。这样还能考多少分？停一秒。76.75%。","候选分组和材料背景之间确实有可利用的联系。但它来自竹纹、图版还是采集批次？单凭这组实验还分不开。更不能直接用两个分数相减，给笔迹算贡献。"],["BambooScribe，Git 85ec070，reports/arc15k/README.md 与 summary.csv。","图示取自后续图像处理实验 image_study/examples.html 中 01E-04-20 A 与 B。图示用于解释处理方式。三项分数取自原单路背景消融。"]],[["第二位讲者　07:25 至 08:10","回到开场的 B。这是它在测试集中实际碰到的题目。左边是《子产》里的“或”，右边是《越公其事》里的“吳”。旧库把两篇分到不同候选组，参考答案自然是异组。","三个随机种子训练的模型全判同组，所以三次都记错了。重复三次仍然是同一道题。我们没有理由替模型加分。","可我们也想追问，右边这个字，到底有什么证据，能让我们把整篇的书手编号直接填上去？"],["BambooScribe，reports/research_overview/story/case.csv。旧版 decisions.csv 原题 9bedf7a128834d500c3a12e9，三个种子均为预测 1、参考 0。","字图编号为 06F-14-03 和 07D-72-21。本题属于跨篇异组，与上页之前讨论的同篇异组空格分属不同题型。"]],[["第二位讲者　08:10 至 09:10","我们让文献挖掘 Agent 记录每条判断的作者、原文和适用范围，再把文献中的例字对齐到篇名、简号和字序。我们最先对到这支简的例字，是史桢英文中的“天”。在一简一人的假设下，其他字就能借用这个候选编号。","但子居指出“句践不许吴成”里的“吴”是补写。同一支简有三个“吳”，所以我们又用上下文定位。“不許吳成”对应第 19 至 22 字，刚好把它锁定在第 21 字，也就是开场的 B。","补写可能仍出自原来的书手。证据不足以改填另一个编号，所以在新表里先留空。旧版那道题依然计错。"],["BambooScribe，reports/scribe_evidence/local_candidates.csv 第 Y10 项，same_slip/all_assumed.csv 的 07D-72-21、28、33。","子居《清华简七〈越公其事〉第十、十一章解析》，第十一章简七二。https://xianqinshi.blogspot.com/2017/12/blog-post_15.html","史桢英例字的对齐记录见 reports/scribe_evidence/round2/weak_labels.csv，07D-72-31。"]],[["第二位讲者　09:10 至 10:00","有了这套记录，能落到具体字位的例字有 914 张。按同简扩展本来有 6,750 张，减掉刚才的那个“吳”，剩下 6,749 张。再把历史图片的比对细化到逐简，覆盖到 9,800 张。","我们给每一版重新选特征、重新训练。只看文献例字题，第一次扩充涨了 5.77 个百分点，再扩反而下降。换成覆盖更多候选组的合并题，9,800 张版又领先。","交给第三位讲者。标签覆盖改变时，考到的组也变了。能不能把考题完全固定，只改变模型见过哪些候选组？"],["BambooScribe，reports/weak_retrain/README.md，三版交叉测试。BambooScribe，reports/research_overview/README.md，第 2 节。","同简传播在 6,750 张中排除 07D-72-21。逐简合并净增 3,051 张，其中 536 张自身有历史图匹配，2,515 张依同简推断。"]]].map(([cues,sources])=>makeSpeakerNotesParagraphs({cues,sources}));
{
let s=make(7,'专家只能复核 500 对，哪份清单更有用？','两份清单中，同组字对都超过 99%。如果只看跨篇同组候选，选择就变了');
chart(s,68,211,640,367,['MDR-Net K=1','原融合模型'],[177.33,77],'前 500 名中的跨篇同组字对数',200,50,'0',['#78968F',jade]);
para(s,'前 500 名中的跨篇同组字对数',70,172,659,45,17.5);
tx(s,'Selection contrast','少约 100 对',764,229,445,100,39,rust,true);
tx2(s,'按旧标签核对，原融合模型选出的\n同组字对平均多了 2 对。',768,356,449,95,18,grey);
tx2(s,'但要找出联系两篇材料的线索，\nMDR-Net 提供了更多候选。',768,477,450,101,18,ink,true);
foot(s,'每种模型在相同的 2,400 对中按得分取前 500 名。图示为三次计数的均值，四舍五入到整数。')
}
{
let s=make(8,'只看篇号也能答对 86.92%','假设同篇就判同组，跨篇就判异组。这条规则能答对 2,400 道题中的 2,086 道');
tbl(s,[['旧版测试','候选同组','候选异组'],['同篇','886','0'],['跨篇','314','1,200']],68,228,[205,218,218],96,{ps:24,hs:17,good:['1_1','2_2'],hot:['1_2','2_1'],hh:66});
tx(s,'Missing pairs','同篇异组有 0 对',766,218,469,78,25,rust,true);
tx2(s,'旧版给同一篇的字分配同一个组。\n这样的试题无法检验模型能否\n辨认一篇中的不同书手。',768,308,445,165,18);
tx2(s,'这条规则漏掉了全部 314 对跨篇同组字。',69,543,1134,68,22,ink,true);
foot(s,'图像模型没有接收篇号。这个对照检验题目的构成，无法据此判定模型使用了相同的规则。')
}
{
let s=make(9,'去掉墨迹，重排背景仍能达到 76.75%','三种输入采用同一套单路特征和训练流程，分别重训。测试题中同组与异组各占一半');
image(s,'wa',66,226,230,230,'实验示意，01E-04-20 王，原图');image(s,'wb',328,226,230,230,'实验示意，01E-04-20 王，灰色背景');
tx2(s,'原灰度图',64,467,234,54,17,grey,false,'center');tx2(s,'保留笔画，统一底色',306,467,271,54,17,grey,false,'center');
tbl(s,[['输入条件','测试准确率'],['原灰度图','92.97%'],['保留灰度笔画，统一背景','87.76%'],['去除墨迹，重排背景小块','76.75%']],607,221,[397,207],75,{ps:17,hot:['3_2'],hh:62});
tx2(s,'背景里有可供判断的线索。竹纹、图版处理与拍摄批次各自的影响还需分开验证。',68,556,1147,69,18.5,ink,true);
foot(s,'左图用后续图像实验的「王」字示意两种处理。右表来自独立的单路背景消融，原图基线为 92.97%。')
}
{
let s=make(10,'这道题，模型三次都答错了','三个随机种子下，原融合模型都判为同组。旧版按篇赋标，参考答案为异组',true);
image(s,'huo',115,224,340,228,'《子产》简 14 第 3 字「或」');image(s,'B',500,224,340,228,'《越公其事》简 72 第 21 字「吳」');
tx2(s,'《子产》简 14 第 3 字',101,467,369,56,17,white,false,'center');tx2(s,'《越公其事》简 72 第 21 字',476,467,390,56,17,white,false,'center');
tx(s,'Identity','开场的 B',879,237,340,72,28,tan,true);
tx2(s,'我们凭什么把整篇的\n书手编号填到这个\n「吳」字上？',878,321,340,155,21,white,true);
tx2(s,'同一对字的三次预测一致，仍不足以判定历史上的书写者。',68,566,1140,60,19,muted,false);
foot(s,'旧版真实测试字对 06F-14-03 与 07D-72-21。随机种子为 42、123 和 2026，三次均按原标准计错。',true)
}
{
let s=make(11,'文献挖掘 Agent 如何追到一个字的出处？','Agent 记录作者与原文，核对篇名、简号和字序，区分直接例字与同简推定');
image(s,'tian',77,221,179,159,'《越公其事》简 72 第 31 字「天」');
image(s,'B',75,414,182,155,'《越公其事》简 72 第 21 字「吳」');
para(s,'第 31 字「天」',294,216,525,56,22);
tx2(s,'史桢英的例字能定位到简 72。假设一支简由一人书写，\n就可以把它的候选分组暂时扩展到同简的其他字。',295,276,902,92,18);
para(s,'第 21 字「吳」',294,400,525,56,22);
tx2(s,'子居指出「不許吳成」中的「吳」为补写。比对简上第 19 至 22 字，\n可定位到 B。补写者身份未定，新表暂缓赋标。',295,460,912,95,18);
tx2(s,'同简扩展因此少标一张，覆盖量从 6,750 张变为 6,749 张。',68,579,1140,55,19,rust,true);
foot(s,'依据为史桢英的例字及子居《清华简七〈越公其事〉第十、十一章解析》。补写本身不能证明换手。')
}
{
let s=make(12,'标签扩到 9,800 张，哪套题受益？','在同一图池中扩大标签覆盖。每个版本重做特征选择与训练，同一列使用相同的测试字对');
tbl(s,[['训练版本','覆盖字图','用于训练','文献例字题','逐简合并题'],['文献例字','914 张','646 张','87.86%','66.15%'],['同简扩展','6,749 张','4,669 张','93.63%','69.26%'],['逐简合并','9,800 张','6,717 张','88.51%','93.89%']],68,212,[252,195,195,251,249],76,{ps:18.5,good:['2_3','3_4']});
tx2(s,'同简扩展在文献例字题上提高 5.77 个百分点。换到覆盖更多组的合并题，逐简合并版领先。',68,544,1146,82,18,ink,true);
foot(s,'表中为当时 ArcFace 融合模型三次训练的平均准确率。文献例字题只涉及三个候选组。各版本的覆盖张数不能累加。')
}
}

{input.from=13;input.notes=[[["第三位讲者　10:00 至 10:50","我们回到最早的 15,000 张图。这样可以让每个模型继续回答原来的 2,400 道题。先前测试简没有进训练集，不过它们所属的 11 个候选组，模型全见过。","我们把候选组分成三批，轮流把整批的图像从训练和验证中取走。对同一对字，可以比较两端组都见过和至少一端组没见过时的结果。","用原融合方案重训，两种条件相差 17.83 个百分点。我们关心的跨篇同组字，原本能找回约八成，换到陌生组就只剩约一半。"],["BambooScribe，reports/research_overview/holdout.csv，all 的 seen 与 at_least_one_unseen 行。","每个字对先在符合条件的轮次取平均，再按字对等权，最后对三个种子求均值。常规测试的 94.22% 来自完整训练划分。"]],[["第三位讲者　10:50 至 11:45","我们先试了七种图像处理。墨迹居中并重选特征后，整体未见准确率高了一点，跨篇同组召回却变低了。于是我们把注意力转向特征进入投影前的两步操作。","先看左列。保持每块向量的长度归一，只取消减均值，未见组准确率就从 75.28% 到了 76.94%。这能说明 L2 很管用吗？","再看右列。即使不做分块 L2，取消减均值仍提高了 1.97 个百分点。横着开关 L2，每行差别却都不到 0.2 个百分点。在这套数据上，是否减去训练均值影响更大。"],["BambooScribe，reports/research_overview/l2_ablation/comparison_zh.csv 与 panels.csv。","BambooScribe，reports/research_overview/images.csv。单独复算实验中，墨迹居中并重选特征的未见准确率从 75.17% 到 76.03%，跨篇未见召回从 48.73% 到 44.90%。"]],[["第三位讲者　11:45 至 12:30","选择直接拼接，意味着九块特征进入 ArcFace 投影之前，既不减均值也不逐块做 L2。投影后的 64 维向量仍然归一化。","和原方案相比，未见组准确率提高了 1.81 个百分点，跨篇未见同组召回提高了约 4.56 个百分点。代价是已见组准确率下降了 2.78 个百分点。","我们优先考虑陌生材料，所以接受这个代价。它相对仅做分块 L2 只高 0.14 个百分点，这么小的差异还需要另一批材料验证。"],["BambooScribe，reports/research_overview/l2_ablation/comparison_zh.csv 与 panels.csv。","对照 a100 与 raw。使用未舍入值计算的跨篇未见同组召回差为 4.5648 个百分点。仅做分块 L2 的跨篇普通准确率为 72.57%，直接拼接为 72.04%。"]],[["第三位讲者　12:30 至 13:25","让开场的两种方法也来做留组测试。我们只拿三个模型共同完成的种子 42 比较，所以这一页我们的成绩是 76.90%，上一页的 77.08% 是三个种子的平均。","当两端组都熟悉，MDR-Net 高出 1.27 个百分点。换到未见组，我们反过来领先 7.11 个百分点。再看错误构成，我们的优势主要是较少把不同组的字误认成一组。","如果目标是尽量不漏掉跨篇同组字，Wang 在这个种子下还略高。哪种模型该交给专家，得看他最想减少哪种错误。"],["BambooScribe，reports/research_overview/comparison_seed42.csv。未见异组判对率为 Wang 59.75%、MDR-Net 66.17%、本项目 79.21%。","外部方法为本地重建，架构、初始化与训练预算不同。Cui 等，MDR-Net 方法，https://doi.org/10.1109/CVIDL70130.2026.11637434"]],[["第三位讲者　13:25 至 14:20","Wang 等人已经把验证缩小到两个单字，也提出把同一稿件放在训练或测试的一侧。我们沿着这条路，进一步问，模型在另一篇遇到的，会不会仍然是熟悉的书手？","我们把篇目的分组依据追到字位，记下哪些是文献例字、哪些是同简推定、哪些证据还不够。我们也让同一批字对在组别已见和未见时各考一次。最后，把专家实际能看到的跨篇线索单独数出来。","这些选择改变了模型的排名，也暴露了下一批标注最该填的空格。我们最需要专家独立复核两类材料，跨篇同手，以及同篇异手。"],["Wang 等，Tsinghua bamboo slip scribe verification using Siamese networks，npj Heritage Science，2026。https://www.nature.com/articles/s40494-026-02416-8","BambooScribe，reports/research_overview/README.md，第 1、2、6、7 节。","候选组与篇目仍有混杂。这里比较的是可检验的问题，不能据此判断原论文存在数据泄漏。"]],[["第三位讲者　14:20 至 15:00","最后回看这一对。左边的“或”和右边的“吳”究竟是不是同手？我们仍然不知道。旧版照常记错，新版暂缓，接下来要查原简和补写的证据。","限定两个字跨篇、两端组都没见过，模型的平衡准确率只有 63.04%。我们愿意让它推荐值得查的字对，最后交给研究者判断。","如果明天真有人在同一篇里发现了第二位书手，我希望下一版测试能让发现他的人得分。谢谢各位老师。"],["BambooScribe，reports/research_overview/l2_ablation/comparison_zh.csv 与 panels.csv。","BambooScribe，reports/research_overview/story/case.csv。旧版 decisions.csv 原题 9bedf7a128834d500c3a12e9，三个种子均为预测 1、参考 0。","子居《清华简七〈越公其事〉第十、十一章解析》，第十一章简七二。https://xianqinshi.blogspot.com/2017/12/blog-post_15.html","raw 的 cross_both_unseen 共 641 对，其中 314 对同组，327 对异组。平衡准确率给两类等权。"]]].map(([cues,sources])=>makeSpeakerNotesParagraphs({cues,sources}));
{
let s=make(13,'留出书手组后，准确率相差 17.83 个百分点','回到旧版 15,000 张图。11 个候选组分三批轮流从训练和验证中移出，仍考原来的 2,400 对');
chart(s,63,210,620,375,['两端组均已见','至少一端组未见'],[.9311,.7528],'同题准确率',1,.25,'0.00%',[jade,rust]);
para(s,'跨篇同组字还能找回多少？',738,220,492,66,22);
tx(s,'Cross-work change','79.88% 降至 49.04%',736,309,480,91,29,rust,true);
tx2(s,'两边都采用留组后重训的原融合模型。\n最初的 94.22% 来自另一套训练划分。',739,424,489,127,17.5,grey);
foot(s,'同一字对在满足条件的轮次内先取平均，再按字对和三个随机种子等权汇总。留组同时移除了相应篇目。')
}
{
const s=make(14,'影响未见组准确率更大的是中心化','仅改动 ArcFace 投影前的九块特征。其余分支、训练配对和每折 16 条特征公式保持不变');
tbl(s,[['未见组准确率','做分块 L2','不做分块 L2'],['减训练均值','75.28%','75.11%'],['不减训练均值','76.94%','77.08%']],68,226,[251,213,215],98,{ps:21,good:['2_1','2_2'],hs:17,hh:67});
para(s,'按列比较',799,215,407,53,20);
tx2(s,'取消减均值，分别提高\n1.67 和 1.97 个百分点。',800,278,413,89,19,ink);
para(s,'按行比较',799,394,407,53,20);
tx2(s,'开关分块 L2，两行的变化\n都不到 0.2 个百分点。',800,450,413,92,19,ink);
tx2(s,'本次对照支持优先取消输入中心化，具体原因仍需独立实验验证。',68,564,1139,68,19,jade,true);
foot(s,'三轮留组、三个种子，每种配置重新拟合逻辑回归并在验证集上选阈值。投影输出仍做 L2 归一化。')
}
{
let s=make(15,'直接拼接特征，未见组受益，已见组有代价','原方案先减训练均值，再做分块 L2。新方案把九块特征直接送入投影');
tbl(s,[['评价条件','原方案','直接拼接','变化（百分点）'],['已见组准确率','93.11%','90.33%','−2.78'],['未见组准确率','75.28%','77.08%','+1.81'],['跨篇未见同组召回率','49.04%','53.61%','+4.56']],68,206,[409,210,235,288],76,{ps:19,good:['2_3','3_3'],hot:['1_3']});
tx2(s,'研究目标是筛选陌生材料中的跨篇线索，因此我们选择了直接拼接。',68,536,1142,88,20,ink,true);
foot(s,'三种子均值，差值按未舍入数计算。直接拼接比仅做分块 L2 的未见组准确率高 0.14 个百分点，微小差异仍待独立验证。')
}
{
let s=make(16,'换到未见组后，领先的模型变了','同一随机种子 42，同一批字对，三轮整组留出。外部方法均为本地重建');
tbl(s,[['模型','已见组准确率','未见组准确率','跨篇未见平衡准确率'],['Wang 孪生网络','80.23%','67.42%','55.51%'],['MDR-Net K=1','92.06%','69.79%','56.65%'],['融合模型（直接拼接）','90.79%','76.90%','64.76%']],68,193,[344,232,232,334],71,{ps:18,hs:17,good:['2_1','3_2','3_3']});
tx2(s,'与 MDR-Net 相比，我们在已见组低 1.27 个百分点，在未见组高 7.11 个百分点。',68,493,1156,70,18.5,ink,true);
tx2(s,'我们主要少误认了异组字。只看跨篇未见同组召回率，Wang 为 51.27%，我们为 50.32%。',68,569,1153,52,17,grey,false);
foot(s,'平衡准确率给同组、异组的判对率相同权重。上一页的 77.08% 为本项目三种子的均值，本页只比较共同完成的种子。')
}
{
let s=make(17,'这些实验改变了我们选模型和补标签的依据','Wang 等人已开展单字验证，并报告按稿件隔离。不同篇目仍可能共享同一位书手');
para(s,'标签能追溯到哪个字？',68,221,455,53,21.5);
tx2(s,'把文献例字与同简推定分开记录。遇到补写等例外，\n保留出处并暂停传播。',530,202,696,96,18,grey);
para(s,'换篇之后还见过书手吗？',68,358,455,57,21.5);
tx2(s,'固定字对，比较所属组已见与未见时的表现。\n仅按简划分会掩盖这部分差距。',530,339,700,96,18,grey);
para(s,'专家下一步该查什么？',68,490,450,55,21.5);
tx2(s,'按复核名额统计跨篇候选。请专家优先补充\n跨篇同手、同篇异手这两类证据。',530,470,700,96,18,grey);
tx2(s,'下一轮测试先锁定模型和阈值，再揭晓独立材料的答案。',68,586,1130,52,18.5,jade,true);
foot(s,'参考 Wang 等（2026）。当前测试已用于多轮方案比较。篇目、载体和成像条件仍与候选组相关。')
}
{
let s=make(18,'回到这道错题，那个「吳」先留空','旧版保留原判，新表暂缓赋标。这两个字是否出自同一只手，仍需核对原简和文献',true);
image(s,'huo',77,245,244,180,'《子产》的「或」');image(s,'B',342,245,249,180,'《越公其事》的「吳」');
tx2(s,'《子产》简 14',55,440,288,43,16,muted,false,'center');tx2(s,'《越公其事》简 72',326,440,280,43,16,muted,false,'center');
tx(s,'Strict subset','63.04%',680,208,535,128,57,tan,true);
tx2(s,'跨篇且两端组均未见时的平衡准确率\n直接拼接方案，共 641 对字',686,354,514,102,18,white,false);
tx2(s,'如果同一篇里真有第二位书手，下一版测试应该让发现他的人得分。',67,534,1155,85,21.5,white,true);
foot(s,'三种子均值。641 对中有 314 对同组、327 对异组。跨篇同组字仅覆盖四个候选组。',true)
}
}

{input.from=19;input.notes=[[["答辩备查，不占主讲时间。由第三位讲者回答。","我们担心“全减或全不减”太粗，所以在分块 L2 之前，只减去训练集均值的一定比例。系数从 0 到 1 时，跨篇未见平衡准确率从 65.02% 逐步降至 62.98%，总体未见准确率没有严格单调变化。","双分支分别保留完全中心化和不中心化两条路径。两种融合方式都没有提高未见组总体准确率。等权平均还把跨篇同组召回从 52.12% 降到 47.88%。","跨篇共 1,514 对，其中 1,200 对是异组。若全部猜异组，普通准确率也有 79.26%。因此同时报告平衡准确率和同组召回。"],["BambooScribe，reports/research_overview/centering/README.md，旧版 15,000 张的部分中心化与双分支对照。","BambooScribe，reports/research_overview/l2_ablation/comparison_zh.csv 与 panels.csv。"]],[["答辩备查，不占主讲时间。由第二位或第三位讲者回答。","如果老师问我们是否在所有未见组测试上都领先，可以看这次跨版本迁移。6,749 张同简版训练，9,800 张合并版出题，取 1,870 对至少有一端所属组未见的题目。","在这批题上，MDR-Net K=1 的准确率比当时的融合方案高 3.85 个百分点。两套任务的标签、候选组覆盖和模型配置不同。我们只能回答特定条件下谁表现更好。","项目尚缺少完全独立的盲测。下一步先收集独立专家复核的新字对，锁定特征、模型和阈值，再做一次最终评估。"],["BambooScribe，reports/research_overview/transfer_seed42.csv，训练版本 6749、测试版本 9800、条件为至少一端组未见。","模型对照范围见 reports/research_overview/README.md 第 6 节。","Wang 等，Tsinghua bamboo slip scribe verification using Siamese networks，npj Heritage Science，2026。https://www.nature.com/articles/s40494-026-02416-8","Cui 等，Bamboo Slips Scribe Verification Based on Multi-Scale Dynamic Routing and Dual-Sparse Channel Attention，CVIDL 2026。https://doi.org/10.1109/CVIDL70130.2026.11637434"]]].map(([cues,sources])=>makeSpeakerNotesParagraphs({cues,sources}));
{
const s=make(19,'补充实验一　部分中心化与双分支融合','α 表示分块 L2 前减去训练均值的比例。双分支方案合并 α 为 0 和 1 的两条路径');
const cats=['0','0.25','0.50','0.75','1'];
let ch=s.charts.add('line',{position:rect(55,229,633,310),categories:cats,hasLegend:false,series:[{name:'跨篇未见平衡准确率',values:[.6502,.6443,.6398,.6334,.6298],valuesFormatCode:'0.00%',line:{style:"solid",fill:jade,width:4},marker:{symbol:"circle",size:9,fill:jade}}],xAxis:{textStyle:{typeface:F,fontSize:21,fill:ink},line:{style:'solid',fill:'#CAD7CF',width:1}},yAxis:{min:.62,max:.66,majorUnit:.01,numberFormatCode:'0%',textStyle:{typeface:F,fontSize:18,fill:grey},majorGridlines:{style:'solid',fill:'#D5E0DA',width:1}},dataLabels:{showValue:true,showLegendKey:false,showCategoryName:false,showSeriesName:false,position:'top',numberFormatCode:'0.00%',numberFormatSourceLinked:false,textStyle:{typeface:F,fontSize:19,bold:true,fill:ink}}});
para(s,'跨篇未见平衡准确率',68,179,573,44,17.5);
tx2(s,'减均值的比例 α',92,527,573,40,15.5,grey,false,'center');
tbl(s,[['方案','未见组准确率'],['仅分块 L2','76.94%'],['双分支特征拼接','75.20%'],['双分支概率平均','76.34%']],721,220,[261,229],69,{ps:17.5,hs:16.5,good:['1_1']});
tx2(s,'双分支没有提高未见组准确率。概率平均还使跨篇同组召回率从 52.12% 降至 47.88%。',67,576,1152,61,18,ink,true);
foot(s,'旧版 15,000 张图，三轮整组留出、三个种子。图中只对跨篇题的两类判对率等权，右表列出全部未见组字对的准确率。')
}
{
let s=make(20,'补充实验二　跨版本测试中 MDR-Net 领先','在 6,749 张同简扩展版上训练，到 9,800 张逐简合并版上测试。只计至少一端所属组未见的 1,870 对');
tbl(s,[['本地模型','准确率','同组召回率','异组判对率'],['MDR-Net K=1','64.71%','92.54%','45.48%'],['当时的 ArcFace 融合模型','60.86%','65.05%','57.96%'],['Wang 孪生网络','57.11%','81.81%','40.05%']],68,202,[419,225,250,248],74,{ps:17.5,good:['1_1','1_2','2_3']});
tx2(s,'跨版本迁移改变了候选组覆盖和考题。这一组结果不能与旧版 15,000 张的留组成绩直接排名。',68,522,1137,95,17.5,ink,true);
foot(s,'随机种子 42，764 对同组、1,106 对异组。这里使用弱标签重训时的融合配置，和主讲最后采用的直接拼接方案有别。')
}
{let c=presentation.slides.getItem(8).tables.items[0].getCell(3,1);c.fill=peach;c.text.bold=true;c.text.color=rust;let sub=presentation.slides.getItem(6).shapes.items.find(x=>x.name==='Subtitle');sub.position=rect(68,130,1145,38);let sh=presentation.slides.getItem(6).shapes.items.find(x=>x.name==='Panel heading');sh.position=rect(70,174,659,36);}
}

const sl=i=>presentation.slides.getItem(i-1),name=(i,k)=>sl(i).shapes.items.find(t=>t.name===k); const box=(z,left,top,width,height)=>{z.position={left,top,width,height}};box(name(16,'Subtitle'),68,130,1145,49);box(name(19,'Subtitle'),68,130,1145,42);const labs=sl(18).shapes.items.filter(a=>a.name==='Explanation');box(labs[0],77,440,244,43);box(labs[1],331,440,270,43);box(name(19,'Explanation'),92,543,573,32);
const fn=(txt)=>{let hash=0;for(let i=0;i<txt.length;i++)hash=(Math.imul(31,hash)+txt.charCodeAt(i))|0;return hash};
const signs=presentation.slides.items.map(s=>[fn(s.shapes.items.map(a=>a.text.toString()).join('/')),fn(s.speakerNotes.text.toString()),fn(s.tables.items.map(t=>t.rows.map((r,i)=>t.columns.items.map((v,j)=>t.getCell(i,j).text.toString()).join('/')).join('/')).join('/')),fn(s.charts.items.map(c=>c.series.items.map(z=>z.values).join('/')).join('/'))]);
const orig=[[2018359225,1403925766,0,0],[-1570867244,1833632498,0,0],[1556325983,557202617,0,0],[-674178708,208943828,0,-764782957],[1135267120,-2024117167,-44329141,0],[-1162421646,415924858,-281884560,0],[-884220,-1674408898,0,1633031247],[-345816955,-730905587,-863254944,0],[1074817937,-1365175109,-1587717108,0],[-207854480,-619202827,0,0],[2128003056,-1921773976,0,0],[-59761765,768894057,-1945535735,0],[1733683690,-1273598619,0,-1688604906],[1133092309,506701149,-405602322,0],[190509226,1656747921,-1343361917,0],[981150153,1732352662,-1671775292,0],[-847111037,-646506107,0,0],[970993789,-327722562,0,0],[-599294979,194229713,1496520467,-1027268549],[-422333390,145698110,-148376317,0]];console.log('mismatches',signs.map((v,i)=>[i+1,v]).filter(([n,v])=>v.join()!=orig[n-1].join()));
if (!process.argv.includes('--check')) await (await PresentationFile.exportPptx(presentation)).save('candidate.pptx');
console.log('done');
