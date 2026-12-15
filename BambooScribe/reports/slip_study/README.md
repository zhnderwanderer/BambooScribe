# 清华简篇内书手核查

[下载完整 HTML 报告](https://raw.githubusercontent.com/zhnderwanderer/BambooScribe/main/BambooScribe/reports/slip_study/index.html)后用浏览器打开，可查看四张曲线图和 16 张同字原图。报告中的 CSV 链接需保留同目录文件。

## 核查结果

[768 个历史图片匹配](matched_768.csv)中，655 个落入 CHUBS-15k。在 592 支简中，130 支有至少两个字种支持同一历史组。历史组仅作弱证据。详见[逐简记录](slip_links.csv)与[单字记录](glyph_links.csv)。

[26 篇符合条件的文本](main_scan.csv)中，二值笔迹在两种置换检验下均通过多重比较校正的有两篇。以下 q 值来自原样本的双简分块检验，补图复核使用同一来源，未独立抽样。

| 篇目 | 原样本分界 | 补图后分界 | 分块 q | 横跨分界的测试对 |
| --- | --- | --- | ---: | ---: |
| 汤在啻门 | 9 / 10 | 9 / 10 | 0.0390 | 5 |
| 越公其事 | 35 / 37 | 36 / 37 | 0.0052 | 10 |

《越公其事》第 36 简在原样本中只有 7 字，未达到每简 8 字的门槛。该篇背景也出现明显变化。[补图结果](expanded_scan.csv)和[同手拼接对照](same_scan.csv)表明，不能仅凭分界确认换手。

[原模型的逐对预测](../arc15k/decisions.csv)保持不变。原 2,400 对的平均准确率为 **94.22%**，剔除这 15 对后为 **94.19%**。若假设 15 对全部是异手则为 **93.60%**。后一情景只作敏感性分析。原训练、测试标签均未修改。[核查清单](test_review.csv) · [敏感性分析](sensitivity.csv) · [两卷合编文献参照](control_slips_joint.csv)

## 后续研究提案

[从古文字学文献中提取清华简书手标签](../../docs/scribe_evidence_agent.md)提出用 Agent 检索和核对书手归属，记录简号、字位及不同学者的意见。上述两处候选将用于事后调查，不计入独立盲测。

## 图像来源与复算

报告中的 16 张 PNG 为 [CHUBS 固定版本](https://huggingface.co/datasets/chen-yingfa/CHUBS/tree/c32ac9e157bf309255a6d22553fddefbac5212e8)中的原始单字图，按字位选取并嵌入，图像字节未改动。参见[项目来源](https://github.com/thunlp/Chujian)和[Apache 2.0 许可](../../gpu4060/LICENSE-CHUBS.txt)。候选书手归属由本项目整理。

在 BambooScribe 根目录按[运行说明](../../README.md)安装依赖并放好 15k 特征包。把 CHUBS 固定版本的 glyphs.zip 放在 data/raw/chubs_pilot/ 下。若没有本地历史检索表，程序会使用仓库中的 matched_768.csv 从匹配结果开始复算。没有 MPS 时把两处 mps 改为 cpu 或 cuda。

```sh
.venv/bin/python -m bambooscribe.arc_views --device mps flat paper
.venv/bin/python -m scripts.slip_controls --device mps --codes 08D 09A 02A 07D 05E 03D
.venv/bin/python -m scripts.slip_study main
.venv/bin/python -m scripts.slip_study control
.venv/bin/python -m scripts.slip_checks
.venv/bin/python -m scripts.slip_report
```

- glyph_links、slip_links 记录历史图像的弱匹配。control_slips_joint 记录分卷参照。review 行不计入 67 简分组核验。
- main 表使用原 15k。expanded 表为追加数字简号单字图的事后复核，包含原样本。control 表中的 joint 为两卷合编，02A 是《系年》。same 表按《筮法》《子产》先后拼接。
- binary 指二值笔迹，flat 为灰底墨迹，paper 为背景碎片，unadjusted 使用未按字种调整的二值笔迹。clusters 的 Ward 聚类强制分成两组，不能推断书手人数。
- test_review 表中 two_tests 表示两种检验均过线的篇内跨界对，single_only 表示仅单简置换过线的篇内跨界对。same_votes 是三个种子中判为同手的次数。sensitivity 中 broad 同时纳入两组。
- CSV 请以文本格式导入简号，避免电子表格把 05E-9 等编号识别为科学计数法。
