# 清华简书手文献扩采 · 第二轮

[打开离线索引](index.html)　[主表](weak_labels.csv)　[只看新增](added.csv)　[统计](summary.json)　[首轮记录](../README.md)

按 CHUBS-15k 字图编号去重，**450 → 914 张**，新增 **464 张**，覆盖率从 3.00% 提升到 **6.09%**。涉及 17 个篇目标识、250 支简和 143 种库内释字。新增《良臣》与《祝辞》，多覆盖 47 支简。每支简只需有一个字例即可计入覆盖。

这些弱标签将文献中的字例连到来源内的书手组。**专家独立核准数为 0**。首轮的 50 条文献判断没有随例字数增加。没有把篇目归属批量展开到全部字位，未修改历史标签或测试集。

## 新增了哪些字图

| 出处与依据 | 首轮 | 新增 | 当前 |
| --- | ---: | ---: | ---: |
| [史桢英《清华七》写手研究](https://m.bsm.org.cn/?chujian/7899.html=)的字图与编号 | 177 | 220 | 397 |
| [肖芸晓表 1](https://jas.hkbu.edu.hk/content/dam/jas-assets/publications/bulletin-of-the-jao-tsung-i-academy-of-sinology/issue-11/i11_03.pdf#page=7)的图版与简号 | 273 | 186 | 459 |
| 同文第 89 页正文、表 5 等增补 | 0 | 20 | 20 |
| [赖怡璇论《尹至》类书手](https://chinese.nccu.edu.tw/upload/35/doc/21095/清華簡〈尹至〉類書手作品歸屬及其書手與底本用字特色.pdf#page=7)的同简唯一例字 | 0 | 27 | 27 |
| [李松儒论《良臣》《祝辞》](https://www.sohu.com/a/395504925_488717)第 3.1、4.1、5 节点名字例 | 0 | 11 | 11 |
| **合计** | **450** | **464** | **914** |

新增中 346 张通过图形自动匹配，60 张由 Agent 逐图比对，另 58 张靠简号与释字或文中词组定位。主表共 701 张自动匹配，65 张由 Agent 逐图比对，148 张靠释字定位。两种图形核对方法合计覆盖 766 张。字图比对只检验例字位置，不能证明某人写了这些字。

[同简集合](set_only.csv)另有 **28 张**。同一简、同一释字的文献例数与全库一致、书手组相同，但无法可靠区分各图对应的原表次序。包含它们可覆盖 **942 张**（6.28%），复核时需保留整组。

[间接线索](reserve.csv)另存 **87 张**，未计入以上两档。肖文中依据篇目或转引关联的 53 张、未印简号的 8 张、残损待核的 1 张，赖文 22 张与李文 3 张。三档共 1,029 个不同图号，合并查出处用[证据表](evidence.csv)。

## 怎么读表

- `image_id` 连接原始字图，`glyph` 是库内释字，`printed` 保留文献写法。史文比较构件时用 CHUBS 释字记整图，可查 `locator` 中的插图文件名和小节。肖文 `#` 后的编号表示同一印刷例字在表中的序号。
- `source_group` 必须连同来源前缀使用。主表有 5 个来源内组号。其中史文 A 组 112 张、B 组 285 张。两组是否异手[存在相反判断](../conflicts.csv)，不可直接配成异手负样本。肖文 A 组 479 张、赖文尹至组 27 张、李文良臣祝辞组 11 张，跨来源未合并身份。
- `grade` 区分 direct、set 与 indirect 三档。direct 说明能对到单张字图。文献的书手判断可能针对一组简或一篇书。用 `alignment` 筛定位方法，用 `previous` 区分新旧。主表的 490 张来自建集文献，另 397 张涉及史文争议，剩下 27 张也未经独立核准。全部 `eligible=False`。
- `image_score` 与 `margin` 只在图形比对行提供。自动纳入要求相关度至少 0.80 且领先其他候选至少 0.04。这是本批探索规则，相关度不表示书手概率。逐图比对记录具体笔画或残损位置。两篇文献的候选池与处理方式不同，分数不宜横向排名。

## 证据边界与复现

[史文核对记录](../../../data/scribe_evidence/round2/shi/summary.md)有 401 个可比对字位。排除 1 处编号说明和 3 处图形不符。[肖文表 1](../../../data/scribe_evidence/round2/table1/matches.csv)共 517 例，排除 5 个简背例、2 个《祭公》集外例后，510 例可查。同简同字限制下最多形成 509 对，其中 488 对在 15k 内，459 张入主表，28 张只保留集合，剩下的 03E-28-05 同简另有残字。没有强行把两例《金縢》简 1 的「年」计成两个字位。

肖文处理先从 PDF 取图，分离图注，将墨迹裁框、归一化、平滑后比较小范围平移下的归一化内积。在全库筛出 514 个字图候选，用同简同字组内的一对一最大总分分配避免复用。分差相对于其余 513 个候选中的最高分。分配结果是待核假设，按阈值、[逐图说明](../../../data/scribe_evidence/round2/table1/visual.csv)及首轮同简唯一记录分级。史文分差相对于其他字位的最相似原文插图。

另见[肖文增补](../../../data/scribe_evidence/round2/xiao/README.md)、[赖文](../../../data/scribe_evidence/round2/lai/README.md)、[李文字位](../../../data/scribe_evidence/round2/li.csv)。李文按提要与第 5 节的同手归属记录。第 3.1 节 7 例及第 5 节「肥」「王」依同简释字唯一，第 4.1 节「大夫」依带符号的连续词组定位。同简重字「产」「音」未取。三处异释留待复查。未逐图核对以上三批补例。

在项目内层根目录运行下列命令。默认仅用 Python 3.10+ 标准库、已保存的文献转录和匹配分数，可重建表格和索引。不会重新爬取网页或重新执行 Agent 阅读。

```bash
python data/scribe_evidence/round2/shi/verify_shi.py
python data/scribe_evidence/round2/xiao/match.py
python data/scribe_evidence/round2/lai/lai.py
python -m bambooscribe.scribe_expand
python -m unittest discover -s tests -p "test_scribe*.py" -v
```

如要从原图重算，另需 NumPy、SciPy、Pillow、PyMuPDF，下载史文图版还需要 requests。肖文使用上表所链 PDF 与 [CHUBS 固定版本](https://huggingface.co/datasets/chen-yingfa/CHUBS/tree/c32ac9e157bf309255a6d22553fddefbac5212e8) 的 glyphs.zip。已按 ZIP 目录核对原库 30,841 个清华简文件名，以 CRC32 验证取出的字图并保存 SHA-256。未校验整个 ZIP 的 SHA-256。原图与论文全文不随附。

```bash
python -m scripts.align_xiao --pdf xiao.pdf --archive glyphs.zip --output matches.csv
python data/scribe_evidence/round2/shi/verify_shi.py --fetch --recompute --cache output/shi --output output/shi_review
```

比较输出与 [table1](../../../data/scribe_evidence/round2/table1)、[shi](../../../data/scribe_evidence/round2/shi) 内的存档即可。原始配对分数含低分、集外或无法确认的分配，使用标签请取主表。
