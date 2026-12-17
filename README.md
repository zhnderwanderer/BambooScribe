# 简验 BambooID · 清华简书手鉴别

## 研究归档 · 2026-12-17

[研究总览](BambooScribe/reports/research_overview/README.md) · [文献挖掘与逐简标注](BambooScribe/docs/scribe_evidence_agent.md) · [三套数据重训](BambooScribe/reports/weak_retrain/README.md) · [消融实验](BambooScribe/reports/research_overview/l2_ablation/README.md) · [数据、代码与权重下载](BambooScribe/reports/research_overview/ARCHIVE.md)

在 15,000 张字图上，原融合模型按简划分时准确率为 **94.22%**，测试中的候选书手组均在训练中出现过。改为整组留出后，定稿模型在至少一端所属组未见时准确率为 **77.08%**，在跨篇且两端组均未见的 641 对上平衡准确率为 **63.04%**。这些指标衡量模型与候选分组的一致性。对比 Wang 和 MDR-Net K=1 时，三种模型统一采用[随机种子 42 的三轮留组结果](BambooScribe/reports/research_overview/comparison_seed42.csv)。

[答辩 PPTX](BambooScribe/reports/基于度量学习的清华简书手鉴别_答辩.pptx) · [讲人话版 PPTX](BambooScribe/reports/基于度量学习的清华简书手鉴别_答辩_讲人话版.pptx) · [讲稿与案例](BambooScribe/reports/research_overview/story/defense.md)

## 项目简介

给定两张清华简单字图，预测它们是否属于同一位书手。当前主模型用冻结的 DINOv2 提取笔迹特征，用 ArcFace 学习书手类别的区别，用岭回归学习训练字对之间的同手关系。程序自动选出 16 项比较特征，再用逻辑回归判断同手或异手。

[ArcFace 实验与背景消融](BambooScribe/reports/arc15k/README.md) · [MDR-Net K=1 复核](BambooScribe/reports/mdr_k1/README.md) · [K=1 权重与结果](https://github.com/zhnderwanderer/BambooScribe/releases/tag/mdr-k1-results-v1) · [早期 MDR-Net 近似复现](BambooScribe/reports/mdr15k/README.md) · [下载模型权重和结果](https://github.com/zhnderwanderer/BambooScribe/releases/tag/chubs15k-v2) · [运行与复现](BambooScribe/README.md)

## CHUBS 重建集上的 15,000 张字图

主模型在固定测试集上的平均准确率为 **94.22%**，比上一版 16 项 SVM 高 5.71 个百分点，平均每次多判对 137 对。314 对跨篇同手字的召回率从 56.37% 升至 80.79%。

我们按篇目推定 11 类书手归属，先按简划分训练、验证和测试集，再构造字对。三个种子共用 2,400 对测试样本，同手、异手各半。表中给出三次训练的平均结果。

| 模型 | 准确率 | ROC-AUC | 异手误认率 | 同手漏判率 |
| --- | ---: | ---: | ---: | ---: |
| 按 Wang 等论文图示重训的孪生网络 | 80.96% | 0.8788 | 19.39% | 18.69% |
| 双特征 SVM（原版） | 84.17% | 0.9022 | 12.83% | 18.83% |
| 16 项 SVM（上一版） | 88.51% | 0.9393 | 8.06% | 14.92% |
| MDR-Net 近似版，向量余弦 | 84.82% | 0.9271 | 14.94% | 15.42% |
| MDR-Net 近似版，分布内积 | 88.26% | 0.9532 | 11.42% | 12.06% |
| MDR-Net K=1，向量余弦（主评分） | 91.58% | 0.9711 | 9.14% | 7.69% |
| MDR-Net K=1，分布内积（补充评分） | 91.04% | 0.9748 | 10.50% | 7.42% |
| DINOv2 + ArcFace，分布内积 | 92.69% | 0.9749 | 8.42% | 6.19% |
| **DINOv2 + ArcFace + 16 项自动特征 + 逻辑回归** | **94.22%** | **0.9830** | **3.78%** | **7.78%** |

主模型用 10,528 张训练图的候选类别标签训练投影。只从训练对推导匿名分组时，ArcFace 融合方案得到 88.67%。在同样使用 11 类标签的对照中，加入角度间隔后平均提高 1.35 个百分点。仅用打乱的背景小块也可达到 76.75%，说明背景和图版差异可能干扰书手判断。

[篇内书手核查与标签敏感性分析](BambooScribe/reports/slip_study/README.md)发现《汤在啻门》和《越公其事》两处值得复核的风格变化。暂时剔除横跨这两处分界的 15 对后，三次平均准确率为 **94.19%**。同手对照也能出现明显分界，因此保留原标签。

**文献挖掘 Agent**　[第二轮字例索引](BambooScribe/reports/scribe_evidence/round2/README.md) · [首轮证据](BambooScribe/reports/scribe_evidence/README.md) · [提案和复现](BambooScribe/docs/scribe_evidence_agent.md)。首轮从 24 个来源整理出 50 条候选判断，第二轮把能逐字定位的弱标签从 450 张扩至 914 张。另有 28 张只确认到同简同字集合。文献组号只在各自来源内有效，尚待专家核准。原分组和测试集保持不变。

[逐简合并](BambooScribe/reports/scribe_evidence/slip_merge/README.md)将历史书手图与文献同简扩展合并，覆盖 9,800 张候选字图。[三套弱标签的模型重训](BambooScribe/reports/weak_retrain/README.md)分别使用 914、6,749 和 9,800 张版，并让各模型交叉评测三套相同的题目。

[MDR-Net K=1](BambooScribe/mdr4060/README.md) 按论文正文独立实现，三个种子各训练 100 轮，未运行 K=200。融合模型比 K=1 主评分高 2.64 个百分点，平均少误认约 64 对异手。对 314 对跨篇同手，K=1 召回率为 92.99%，高于融合模型的 80.79%。[查看配对分析和前 500 对结果](BambooScribe/reports/mdr_k1/README.md)。

早期 MDR-Net 近似版依据 [Cui 等的论文摘要](https://doi.org/10.1109/CVIDL70130.2026.11637434)独立实现，骨干、超参数和评分方式由本项目选定。原作者的实现和测试清单未取得。上述测试为已见书手、按简隔离的回顾性比较，同篇可跨集合，不能据此给已发表模型排序。

[逐种子成绩](BambooScribe/reports/arc15k/by_seed.csv) · [逐对判断](BambooScribe/reports/arc15k/decisions.csv) · [配对区间](BambooScribe/reports/arc15k/paired.csv) · [模型选型记录](BambooScribe/results/arc15k/lock.json)

## 15 分钟课程汇报

[最新三人汇报故事线与逐页讲稿](BambooScribe/reports/mdr_k1/汇报故事线.md) 已加入 MDR-Net K=1 的结果和三张字图示例。下方 PPT 与 Word 讲稿保留此前的轻量近似版对照。

[学院模板 PPT，含逐页备注](BambooScribe/reports/BambooID-15min.pptx) · [三人讲稿与答辩问答](BambooScribe/reports/简验BambooID_15分钟答辩讲稿.docx)

融合模型在固定的 2,400 对上平均准确率为 94.22%。按得分排序，三次训练各自的前 500 对中有 500、499、499 对标为同手，平均精确率为 99.87%。前 500 名平均覆盖 314 对跨篇同手中的 77 对。以上均为同一平衡测试集上的结果。

## 10 分钟汇报与早期对照

下列 PPT 与讲稿对应 88.51% 的 SVM 版本。后续 ArcFace 与 MDR-Net 实验见上方报告。

[10 分钟汇报 PPT](BambooScribe/reports/BambooID-10min.pptx) · [三人讲稿与答辩问答](BambooScribe/reports/简验BambooID_10分钟答辩讲稿.docx) · [自动特征工程与消融](BambooScribe/reports/efe15k/README.md) · [RTX 4060 回传结果核验](BambooScribe/reports/efe15k/returned/README.md) · [逐对预测](BambooScribe/reports/efe15k/returned/decisions.csv) · [特征搜索与 SVM 模型包](BambooScribe/reports/BambooID-CHUBS15k-EFE.zip) · [对照结果包](BambooScribe/reports/efe15k/CHUBS-15k-comparison.zip)

## Windows 独显一键实验

[下载含 15,000 张图片的独立运行包](https://github.com/zhnderwanderer/BambooScribe/releases/download/chubs15k-v1/BambooID-4060.zip) · [一条 Codex 提示词与运行指南](BambooScribe/gpu4060/README.md) · [数据及标签依据](BambooScribe/gpu4060/BUILD.md)

解压后运行 run.bat，可重训孪生网络并运行原版双特征 SVM。16 特征 SVM 的复现步骤见[自动特征工程报告](BambooScribe/reports/efe15k/README.md#复核)。

## 早期实验使用的 3,322 张字图

从公开历史版本恢复 3,379 张可读字图，去重后保留 3,322 张，涉及 11 个已有书手类别。先划分图像，再构造样本对。以下为三个训练配对种子在固定 2,400 对均衡测试集上的均值。

| 方法 | 准确率 | ROC-AUC |
| --- | ---: | ---: |
| [按论文结构重训的孪生网络](BambooScribe/reports/siamese_architecture.md) | 69.64% | 0.7554 |
| [传统特征与 KISSME-SVM](BambooScribe/reports/experiment_report.md) | 73.71% | 0.8070 |
| [自动特征融合](BambooScribe/reports/efe/selected_comparison.md) | 75.11% | 0.8278 |
| [局部特征与同手关系](BambooScribe/reports/style_search/summary.csv) | **84.14%** | **0.8576** |

[早期实验与消融](BambooScribe/reports/style_search/report.md) · [图论与拓扑探索](BambooScribe/reports/topology/report.md)

这批测试图包含训练中已见的书手类别。改用随机抽取的 2,400 对，主模型的平衡准确率为 71.95%。实验沿用已有测试集作回顾性比较，未取得原论文完整划分和表 3 的配对清单，不能据此直接对比其 90.2%。

## 试用早期双特征模型

```bash
cd BambooScribe
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-frozen.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m bambooscribe.style_predict left.png right.png
```

将最后一行的两个路径换成单字图片。首次运行会下载并校验 DINOv2-small 权重。仓库保存了[主模型](BambooScribe/results/style_search/selected_svm)、[划分清单](BambooScribe/splits/archive_pilot)、[逐对预测](BambooScribe/results/style_search/test_balanced)和实验代码。原始训练及测试图包、虚拟环境和特征缓存未纳入版本控制。

数据来自后续研究仓库的历史提交。研究报告和汇报文件包含少量示例图，公开分发前请核实图版使用权限。详见[数据审计](BambooScribe/reports/data_audit.md)和[评测协议](BambooScribe/reports/protocol_review.md)。
