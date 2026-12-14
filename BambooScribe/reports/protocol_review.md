# 清华简书手验证的外部评测协议

**结论。** Wang 等公开了书手类别的图像数和孪生网络成绩。现有证据不能确定产生 90.2% 准确率的逐对清单及决策阈值。Liakopoulos 等的后续研究公开了另一份 30,000 行测试配对，可以核验样本构成。两项研究的成绩须分别列为外部参考。[Wang 等，2026](https://doi.org/10.1038/s40494-026-02416-8) · [Liakopoulos 等，2026](https://arxiv.org/html/2603.13877v1)

研究所用图像从 **后续研究代码库的历史提交** 恢复。实际可解码的单字图共 **3,379 张**，覆盖 11 个书手目录。其中 1,539 张命中后续研究公开的测试配对路径，可完整恢复 18,960 行配对。各篇目的原始出处、字符释文和原论文的完整评测组仍待核验。[历史图像树](https://github.com/dimiliakop/ScribeVerification/tree/8bfcc7a9f35b9bfc537a5c0041637e1578db2670/data/BambooSlipsDataset) · [本地交叉核查](../external_protocol/historical_coverage.json)

## 原论文的计数与阈值

| 核对项 | 可从论文或作者说明确认的内容 | 本课设的解释 |
|---|---|---|
| 图像与标签 | 表 2 的 11 行加总为 12,595 张训练图、3,150 张测试图，共 15,745 张。书手以代表作命名，类别来自专家归属。 | 计数单位为单字裁图；同一书手可对应多个篇目。目录名本身不能给出某张图所属的篇目、竹简和释字。 |
| 图像划分 | Results 称同一篇目的样本只进入训练或测试的一侧；Methods 与仓库 README 将后一侧称为 validation。 | 篇目隔离属于作者陈述。要独立核验，需要每张图对应的篇目和划分。3,150 张仅算作一组。 |
| 处理与增强 | 作者先进行背景去除、降噪、形态处理和字符切分。对少数类别采用灰度反转，另述及旋转、裁切和加噪。 | 文中没有逐类增强后计数、增强副本映射或完整的操作顺序。其举例的 Xi Nian 也未作为表 2 的独立书手行。 |
| 距离与阈值 | 对比损失的 margin 为 0.60。图 6 分析 3,000 对的距离，图 9 配合训练可视化展示 800 对及 0.25、0.30 两条候选线。 | 原文没有明确给出表 3 使用的最终判别阈值和独立选阈值样本。3,000 和 800 均不能作为表 3 的测试分母。 |
| 总体评测 | MobileNet_V3+ & SE 的 ACC 为 90.2%，AUC 为 0.96，FAR 为 9.71%，FRR 为 9.88%。作者定义同书手为正类。本次核对未在论文中找到表 3 的测试对总数、确切正负比例、配对种子或逐对分数。 | ACC 的分母为全部受测图像对，FAR 和 FRR 分别以负对和正对计。图 12 是分书手的一对其余分析，不能把各图分母相加复原总体。 |

以上图表、正文和仓库说明分别见[表 2](https://www.nature.com/articles/s40494-026-02416-8/tables/2)、[表 3](https://www.nature.com/articles/s40494-026-02416-8/tables/3)、[论文正文](https://www.nature.com/articles/s40494-026-02416-8)及[作者数据仓库](https://github.com/LMJ557557/Dataset-of-Tsinghua-Bamboo-Slip-Scribe-Verification-Using-Siamese-Networks)。

Data Availability 指向上表所列作者仓库，也说明可向通讯作者申请研究数据。仓库 README 将实际图像包链接至 Google Drive 和百度网盘。当前 Git 文件树只有说明与 MIT 许可文本，从这棵树无法取得原论文评测代码、权重或测试对。“已取得哪批影像”应以本项目本地审计的文件哈希及可解码图像数为准。[原论文数据声明](https://www.nature.com/articles/s40494-026-02416-8#data-availability) · [作者下载入口](https://github.com/LMJ557557/Dataset-of-Tsinghua-Bamboo-Slip-Scribe-Verification-Using-Siamese-Networks#file-link)

## 后续研究公开配对的实查

Liakopoulos 等在清华简上报告 MobileNetV3+ Custom Siamese 的 ACC 为 89.19%，AUC 为 0.958，FAR 为 5.63%，FRR 为 15.99%。其固定 CSV 为两端文件路径和二元标签；评估代码在这批受测样本上扫描 ROC 阈值以最大化 ACC。这个选阈值规则与本课设的验证集定阈值规则有差异。[论文表 III 与 Evaluation Procedure](https://arxiv.org/html/2603.13877v1) · [指标代码](https://github.com/dimiliakop/ScribeVerification/blob/9fdec18844e77794de808eddd0d5a2c8043b176b/src/metrics.py)

| 本地核对项 | 同书手对 | 不同书手对 |
|---|---:|---:|
| 清单行数 | 15,000 | 15,000 |
| 两端交换后视为同一对，得到的唯一对数 | 11,071 | 14,438 |
| 同一对首次出现以外的行数 | 3,929 | 562 |
| 单一无序对的最高出现次数 | 61 | 5 |

整份 CSV 涵盖 3,140 个不同路径，图像字节数为 **0**。30,000 行均可通过两端目录名复核标签，无自配对。按书手比较路径数与 Wang 表 2 的测试计数，Yin Zhi 为 850/852，Huang Men 为 1,063/1,071，其余九类计数相等；仅凭路径数量不能证明两项研究采用完全相同的图像集合。只含 8 个路径的 Bie Gua 贡献 1,404 行正对，实际只有 28 种无序组合。这样的采样给少数类别更高的单对权重，30,000 行也不能作为独立观测计算二项置信区间。[固定版测试清单](https://github.com/dimiliakop/ScribeVerification/blob/9fdec18844e77794de808eddd0d5a2c8043b176b/data/test_pairs.csv) · [配对脚本](https://github.com/dimiliakop/ScribeVerification/blob/9fdec18844e77794de808eddd0d5a2c8043b176b/scripts/make_test_pairs.py)

在项目目录运行 `python3 external_protocol/audit_manifest.py` 可按 SHA256 核验该清单并复算统计。分书手表中负对在两端所属书手各计一次。样例的文件名后缀为数字；上述来源均未提供它们与所写单字的映射。本审计没有用这些编号推断字符标签。[总体统计](../external_protocol/summary.json) · [分书手统计](../external_protocol/by_scribe.csv) · [复算脚本](../external_protocol/audit_manifest.py)

## 哪些测试对能找到图像

后续仓库主分支当前版本包含配对 CSV；其初始提交中另有 `data/BambooSlipsDataset/{train,test}/书手/文件名.png`。初始提交同目录层级中的 MCCD 是另一套书法数据，连初始版本的 `data/test_pairs.csv` 也指向 MCCD，须使用后续提交所发布的清华简 CSV。通过前述历史图像树逐字节读取并使用 Pillow 完整解码，训练目录 1,890 个路径含 1,839 张可解码 PNG、51 个空文件；测试目录 1,586 个路径含 1,540 张可解码 PNG、46 个空文件。[早期数据树](https://github.com/dimiliakop/ScribeVerification/tree/8bfcc7a9f35b9bfc537a5c0041637e1578db2670/data) · [后续提交](https://github.com/dimiliakop/ScribeVerification/commit/9b9c199c)

将 CSV 两端的 Windows 路径分隔符统一，并将测试集、书手目录与完整文件名共同作为匹配键。3,140 个不同路径中，1,532 个逐字一致，另 53 个仅目录大小写有别（历史目录 `Cheng WU`，CSV 为 `Cheng Wu`），无多义匹配。剩下 1,555 个缺少历史文件；1,585 个命中路径中有 46 个内容为空，最终 1,539 个带有可解码像素。历史测试目录另有 1 张可解码图像没有出现在这份配对清单。[逐路径核对结果](../external_protocol/historical_path_matches.csv)

| 可恢复程度 | 正对行数 | 负对行数 |
|---|---:|---:|
| 两端均有像素 | 10,033 | 8,927 |
| 仅一端有像素 | 3,243 | 5,422 |
| 两端均缺可解码像素 | 1,724 | 651 |
| 两端均有像素的无序唯一对 | 6,299 | 8,422 |

“两端均有像素”的行只占 18,960/30,000，类比例随可恢复范围改变。对该子集计算的指标需要同时注明样本数、重复配对处理及阈值来源。从目录与文件名还可以核实，历史树 11 个书手目录各自只对应一个汉字前缀；例如「尹至」前缀仅随 Yin Zhi 类出现。原论文将多个篇目归入该书手。仅有这个前缀时，逐图篇号、简号、文字类别均应留空。类内独立来源数也无法据此统计。[原论文 Methods 和 Discussion](https://www.nature.com/articles/s40494-026-02416-8) · [逐书手前缀和计数](../external_protocol/historical_coverage.json)

复核时克隆后续仓库的完整 Git 历史，在项目目录运行 `python external_protocol/match_history.py /path/to/ScribeVerification`。脚本按固定提交和文件 SHA256 读取数据，先检验单图能否解码，再统计两端覆盖率。[复核脚本](../external_protocol/match_history.py)

另与 CHUBS 发布的 31,468 张清华简单字图按文件、灰度像素和前景裁框等五种方式做了精确匹配，均无交集。本轮仍无法恢复书手图的逐图释字或简号。[替代来源与对应实验](../external_protocol/alternative_sources.md)

## 方法出处与适用范围

- Bulacu 与 Schomaker 使用手写文本的轮廓联合方向分布和局部字形统计来刻画书写者。单张古文字裁图提供的笔迹量更少，其轮廓特征需要在本数据上单独评估。[IEEE TPAMI 论文](https://doi.org/10.1109/TPAMI.2007.1009)
- Köstinger 等提出 KISSME，用成对的等价关系学习马氏距离。本项目可据此检验度量学习在同批图像、同一配对预算下对 SVM 的增益。[CVPR 论文与作者实现](https://www.tugraz.at/institute/icg/research/team-bischof/learning-recognition-surveillance/downloads/kissme)
- Zixuan Wang 等的 EDITORS 已列入 NeurIPS 2026，处理语言模型写作风格与语义内容的分离，使用诊断 LoRA 及激活投影。其任务和输入与竹简图像不同。把字符方向投影用于笔迹验证仍需可靠的字符归属与书手交叉标注。[会议条目](https://neurips.cc/virtual/2026/poster/154496) · [作者论文](https://arxiv.org/abs/2611.20846)
