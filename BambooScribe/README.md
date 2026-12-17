# BambooScribe · 清华简单字书手验证

## 研究归档 · 2026-12-17

[研究总览](reports/research_overview/README.md) · [文献挖掘与逐简标注](docs/scribe_evidence_agent.md) · [三套数据重训](reports/weak_retrain/README.md) · [消融实验](reports/research_overview/l2_ablation/README.md) · [数据、代码与权重下载](reports/research_overview/ARCHIVE.md)

在 15,000 张字图上，原融合模型按简划分时准确率为 **94.22%**，测试中的候选书手组均在训练中出现过。改为整组留出后，定稿模型在至少一端所属组未见时准确率为 **77.08%**，在跨篇且两端组均未见的 641 对上平衡准确率为 **63.04%**。这些指标衡量模型与候选分组的一致性。对比 Wang 和 MDR-Net K=1 时，三种模型统一采用[随机种子 42 的三轮留组结果](reports/research_overview/comparison_seed42.csv)。

[答辩 PPTX](reports/基于度量学习的清华简书手鉴别_答辩.pptx) · [讲人话版 PPTX](reports/基于度量学习的清华简书手鉴别_答辩_讲人话版.pptx) · [讲稿与案例](reports/research_overview/story/defense.md)

## 项目简介

输入两张单字裁图，模型预测它们是否归属同一书手。

## 最新实验与模型下载

[篇内书手核查与标签敏感性分析](reports/slip_study/README.md) · [MDR-Net K=1 同题复核](reports/mdr_k1/README.md) · [K=1 三份权重及预测](https://github.com/zhnderwanderer/BambooScribe/releases/tag/mdr-k1-results-v1) · [主模型与背景消融](reports/arc15k/README.md) · [MDR-Net 近似复现与同骨干对照](reports/mdr15k/README.md) · [数据集构建](gpu4060/BUILD.md)

在 CHUBS-15k 的 2,400 个固定均衡测试对上，验证集选出的 DINOv2 + ArcFace + 自动特征工程 + 逻辑回归平均准确率为 **94.22%**。训练时使用 11 类候选书手标签。仅用配对关系的 ArcFace 对照为 88.67%。MDR-Net K=1 按论文正文独立实现，余弦评分为 **91.58%**。早期 MDR-Net 按公开摘要近似实现，余弦评分为 84.82%，分布内积为 88.26%。

1. 在本目录创建 Python 3.12 环境，安装 requirements-frozen.txt 中的依赖。
2. 解压 [CHUBS-15k 数据包](https://github.com/zhnderwanderer/BambooScribe/releases/download/chubs15k-v1/BambooID-4060.zip)，把其中的 bundle 目录放在 artifacts/gpu-test/bundle。也可以把 CHUBS_BUNDLE 指向解压后的 bundle 路径。
3. 复核 MDR-Net K=1 时，从上方链接下载 BambooID-MDR-K1-results.zip，按[报告末尾的命令](reports/mdr_k1/README.md)核对归档并重放权重。[Windows 训练入口](mdr4060/README.md)提供完整训练流程。
4. [下载 ArcFace 和早期轻量版的两组实验归档](https://github.com/zhnderwanderer/BambooScribe/releases/tag/chubs15k-v2)。归档含训练代码、权重和结果清单。需要复核权重时，按归档内的相对路径放置 artifacts 下的文件。MDR-Net 可运行 python -m scripts.replay_mdr15k --device cpu 复测。ArcFace 依赖上一轮训练特征，准备方法见[复现步骤](reports/arc15k/README.md#复现)。
5. 如需从头训练，使用单独的输出目录保留已有锁定记录。分别按两份实验报告末尾的命令运行。

## 15 分钟课程汇报

[最新三人汇报故事线与逐页讲稿](reports/mdr_k1/汇报故事线.md) 已加入 MDR-Net K=1 的结果和三张字图示例。下方 PPT 与 Word 讲稿保留此前的轻量近似版对照。

[学院模板 PPT，含逐页备注](reports/BambooID-15min.pptx) · [三人讲稿与答辩问答](reports/简验BambooID_15分钟答辩讲稿.docx)

融合模型在固定的 2,400 对上平均准确率为 94.22%。按得分排序，三次训练各自的前 500 对中有 500、499、499 对标为同手，平均精确率为 99.87%。前 500 名平均覆盖 314 对跨篇同手中的 77 对。以上均为同一平衡测试集上的结果。

## 10 分钟汇报与上一版 SVM 实验

[汇报 PPT](reports/BambooID-10min.pptx) · [三人讲稿与答辩问答](reports/简验BambooID_10分钟答辩讲稿.docx) · [重建数据与标签依据](gpu4060/BUILD.md) · [Windows 运行指南](gpu4060/README.md)

在 15,000 张字图的重建集上，验证集选出的 16 特征 SVM 在固定 2,400 对上的平均准确率为 88.51%，按论文图示重训的孪生网络为 80.96%。书手标签按篇目推定。详见[自动特征工程与复现步骤](reports/efe15k/README.md)、[回传结果与跨篇分析](reports/efe15k/returned/README.md)和[逐种子实验记录](results/efe15k)。

## 早期实验与双特征模型

下文使用 3,322 张历史字图，测试对与重建集不同。早期主模型将局部图像特征与训练集同手关系结合，用两个比较量训练 RBF-SVM。在同一批 2,400 个均衡测试对上，三个种子的平均准确率为 84.14%。[主模型报告](reports/style_search/report.md)和[图论与拓扑实验](reports/topology/report.md)记录了模型选择、消融与局限。

[中文实验报告](reports/experiment_report.md) · [EFE 与重训孪生网络的同对比较](reports/efe/comparison.md) · [数据及标签审计](reports/data_audit.md) · [原论文评测协议](reports/protocol_review.md) · [答辩提纲](reports/defense_outline.md)

## 得到的数据

后续研究公开仓库的一个历史提交包含 3,476 个清华简 PNG 条目，其中 3,379 个可解码。作者原论文发表 15,745 张。本项目保留 11 个已有书手类别，隔离两轮筛查得到的近重复候选后使用 3,322 张。类别名对应专家归属。文件名前缀与序号不能充当篇名、简号或释字。[图像源目录](https://github.com/dimiliakop/ScribeVerification/tree/8bfcc7a9f35b9bfc537a5c0041637e1578db2670/data/BambooSlipsDataset) · [逐图元数据](data/processed/metadata.parquet) · [替代数据源与交叉核查](external_protocol/alternative_sources.md)

## 查看现成结果

- [局部图像特征和同手关系搜索](reports/style_search/report.md)在相同的均衡测试对上获得 84.14% 的准确率。报告含消融、配对区间、灰度依赖与两张图的预测命令。

- [最终图像及样本对清单](splits/archive_pilot)包含 1,441 张训练图、363 张验证图和 1,518 张测试图。每个训练种子使用 3,000 对，三个种子共享 1,200 个验证对和两份各 2,400 对的测试清单。
- [基础实验锁定记录](results/cohort_lock.json)与[主模型选型记录](results/style_search/selection.json)列出配对种子、模型、验证分数和哈希。仓库保留主模型、传统 KISSME-SVM、两条进化特征路线和重训孪生网络的三组权重，其他候选保留实验记录和预测，省略中间权重。
- [实验图](reports/figures)和[指标原表](reports/tables)可供写报告或答辩。去重方法改进前的结果保存在 `results/preliminary_full_image_hash/`，只含验证结果。
- [配对来源审计](external_protocol/summary.json)覆盖后续论文的 30,000 行清单。另见[实际像素覆盖](external_protocol/historical_coverage.json)。

## 运行

在仓库内的 `BambooScribe/` 目录运行以下命令。推荐使用 Python 3.12。仓库不含虚拟环境、原始字图、预训练权重或特征缓存。主模型首次推断需要联网获取校验过的 DINOv2-small 权重。仅在可信的仓库副本中加载模型。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-frozen.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m bambooscribe.style_predict "第一张单字.png" "第二张单字.png"
.venv/bin/python -m bambooscribe.predict "第一张单字.png" "第二张单字.png"
.venv/bin/python -m bambooscribe.predict "第一张单字.png" "第二张单字.png" --model efe-selected  # 纯传统验证冠军；指定 efe-kissme 可单测进化特征 + KISSME
```

`style_predict` 载入主模型，`predict` 默认载入传统模型。两者默认使用配对种子 42，输出同/异书手标签、SVM 分数和验证阈值。分数越大越支持同书手，数值没有概率校准。

**完整复跑**可用一条命令生成新的结果目录。脚本复用已解码的本地像素和已下载的权重，重建元数据、两轮去重清单、图像与配对划分、特征、模型、锁定记录、评测与图表。如电脑没有原始图像，脚本从固定 Git 提交恢复。缺少的冻结权重按固定来源下载并验证 SHA256。

```bash
DEVICE=mps bash scripts/reproduce.sh ../BambooScribe-replay
```

Apple Silicon 可使用上例的 MPS 提取冻结特征。CPU 机器使用 `DEVICE=cpu`。分类器训练都在 CPU 上执行。目标路径须为新目录，以保留原有锁定记录。可通过 `BAMBOO_PYTHON` 指定已安装依赖的 Python 3.12 解释器。跨平台的浮点运算可能造成末位数值差异。

## 各阶段入口

| 阶段 | 命令或入口 |
|---|---|
| 恢复历史像素，审计已知标签 | `python -m bambooscribe.recover`，接着运行 `python -m bambooscribe.audit --labels data/raw/labels.csv` |
| 按原文复核作者提供的公开链接 | `python -m bambooscribe.audit --check-sources` |
| 建立初筛清单、前景复查、最终分组 | 见[复跑脚本](scripts/reproduce.sh)中的两次 `bambooscribe.split` 以及中间的 `foreground_check` |
| 传统基线、KISSME 与 SVM | [传统训练脚本](scripts/train_classic.sh) |
| 固定难例候选、拟合和训练预算 | `python -m bambooscribe.hard_pairs`，`python -m bambooscribe.cohort train-hard`，`python -m bambooscribe.budget` |
| 冻结特征 | [冻结模型脚本](scripts/train_frozen.sh)及[权重来源和哈希](bambooscribe/frozen.py) |
| 汇总三个种子的验证结果、锁定、测试 | `python -m bambooscribe.cohort lock`，再执行 `python -m bambooscribe.cohort test` |
| 双端图像重采样和图表 | `python -m bambooscribe.uncertainty`，`python -m bambooscribe.visualize` |

实验按历史文件夹保留测试侧，仅在历史训练侧内部选验证图。协议可以检查图像、哈希和已发现近重复组的交叠。每张原图的增强血缘、实际所写的字和独立竹简来源仍未知，因此不具备严格跨篇目评测和监督内容投影的标签条件。图像用于本地研究，公开展示或再分发前应核对原始图版与研究仓库的权利说明。[图像使用说明](reports/data_audit.md)

后续研究清单的可恢复子集另有独立的[补充评测](external_protocol/heldout_subset.md)。在本项目根目录执行 `python -m bambooscribe.external_heldout prepare` 和 `python -m bambooscribe.external_heldout score` 可复算原始行频数和唯一无序对两种结果。

## 与孪生网络在相同测试对上比较

对原论文的 MobileNet_V3+ & SE 另行重建与训练。它与传统主模型共享图像划分、三个种子的训练对、1,200 个验证对及同一份 2,400 对均衡测试清单。原作者未公开的逐块参数与训练设置逐项列在复现说明中。[网络结构与复跑命令](reports/siamese_architecture.md)

## EFE 特征搜索与同协议对照

两条路线分别在外层训练图内做三折搜索。随机生成、Codex 一次性生成、Codex 看过上轮内层结果后进化，三者每条路线各评 30 组特征。外层每个种子使用既有的 3,000 个训练对、1,200 个验证对和锁定的测试清单。[搜索预算及选型规则](configs/efe.yaml) · [候选程序](configs/efe) · [逐轮特征搜索记录](results/efe/candidate_archive.jsonl)

在项目目录运行 `bash scripts/replay_efe.sh /新的空目录路径` 可从已固定的描述向量与候选程序重训 EFE 对照，脚本自行创建目标目录。旧实验输出、孪生网络结果与特征缓存供只读复用。若需从原图重建旧基准与孪生网络，先使用上面的基础复跑脚本和网络训练命令。候选演化时的父代、修改理由及其当时的三折评分保存在原始档案中。复跑验证的是这些候选在相同数据上的表现。[同对比较与消融](reports/efe/comparison.md) · [孪生网络逐种子结果](reports/siamese_comparison/report.md)

复核时从空的临时目录重建了内层划分和数值特征，再拟合 184 组候选及固定对照；552 次折评分的 AUC 和平衡准确率均与档案一致。另从 42 个已保存的新 SVM 重算均衡和自然测试清单，共 201,600 个分数，最大绝对误差为 0。[内层重建记录](results/efe/search_replay.json) · [逐模型重载记录](results/efe/verification.json) · [原图双图推断核对](reports/efe/inference_replay.json)
