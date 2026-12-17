# 肖芸曉字例增补

来源是[《清華簡所見戰國時代「書同文」的嘗試》](https://jas.hkbu.edu.hk/content/ito/en/_jcr_content.ssocheck.json?pathPdf=%2Fcontent%2Fdam%2Fjas-assets%2Fpublications%2Fbulletin-of-the-jao-tsung-i-academy-of-sinology%2Fissue-11%2Fi11_03.pdf)，原文刊于《饒宗頤國學院院刊》第11期（2024），77–112页。页码按印刷页，链接锚点按 PDF 页。

## 范围

- 第80页注7列书手 A 的十一篇。表5 的 A–A 是书手 A 的一个批次，不能视作另一名书手。第89页正文比较该组的异形字。
- 第89页注12转引李美辰的 B、C 分组。《湯處於湯丘》《湯在啻門》在该文的 B 组，《皇門》《越公其事》在 C 组。表2、表5 的比较栏只显示篇名，故按注12关联的例字一律标 indirect。表2中按注7关联的例字也标 indirect。
- 表3、表4列篇目或批次，无新增字位。表6至9列词频，未按词频外推。第102页正文及注27的两字词可用上下文与原库连续字位匹配，但原文无简号，单存 context.csv。
- 贾连翔2021的表1、表3比较《祭公》《厚父》《攝命》，三篇均在15k以外，不据此生成15k数据。

## 文件

在当前目录用 Python 3.10 以上版本运行 `python match.py`，可离线重建三份 CSV。脚本只依赖标准库，使用本目录的 `transcription.txt`、[原库字位清单](../archive.csv)、[15k 字位清单](../../../../reports/slip_study/glyph_links.csv)和[首轮候选](../../../../reports/scribe_evidence/weak_labels.csv)。匹配时只用篇名、编号、简序、字位 ID 和释字，首轮仅取 ID 去重。无需下载图片和 PDF。

原库同简基础字仅一例、文献该处无重复且在15k才保留。表5 的“宵门”等标题异写按项目名《湯在啻門》登记，原文“赤鳩”对应《赤鵠之集湯之屋》。

- transcription.txt 录入符合范围的191个字例，第一列为印刷页，第二列为表号或正文，第三列为原字，末列为篇目简称和简序。这里只转录能核到书手组的部分。
- audit.csv 的177行按页、表、字、篇、简归并，重复字例数见 n_source。35 行有歧义，18 行释字未匹配，18 行不在15k，32 行已见于第一轮，1 行本表重复。
- added.csv 为去重后的73个字图候选，覆盖44支简，含20条 direct、53条 indirect。均未逐图核准，不能充当独立书手鉴定。
- context.csv 另含8个上下文反查字位。怠按数据库释字记，原文为心、台异写。未计入上述73个。
