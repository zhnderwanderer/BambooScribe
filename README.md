# 简验 BambooID · 清华简书手鉴别

给定两张清华简单字图像，预测它们是否归属于同一位书手。主模型结合冻结的 DINOv2 局部特征和训练集中的同手关系，用 RBF-SVM 做二分类。

[10 分钟汇报 PPT（含逐页备注）](BambooScribe/reports/BambooID-10min.pptx) · [三人讲稿与答辩问答（Word）](BambooScribe/reports/简验BambooID_10分钟答辩讲稿.docx) · [运行与复现](BambooScribe/README.md)

## CHUBS 重建集上的 15,000 张字图

我们根据篇目推定 11 类书手归属，先按简划分训练、验证和测试集，再构造字对。三个训练种子共用固定的 2,400 个测试对，同手和异手各 1,200 对。下表列出三次训练的平均结果。

| 模型 | 准确率 | ROC-AUC | 异手误认成同手 | 同手误判为异手 |
| --- | ---: | ---: | ---: | ---: |
| 按论文图示重训的孪生网络 | 80.96% | 0.8788 | 19.39% | 18.69% |
| 双特征 SVM（原版） | 84.17% | 0.9022 | 12.83% | 18.83% |
| 16 特征 SVM（验证集选定） | **88.51%** | **0.9393** | **8.06%** | **14.92%** |

16 特征 SVM 比重训的孪生网络平均多判对约 181 对，按未舍入的结果计算，准确率提高 7.56 个百分点。两者在 314 对跨篇同手字上的召回率分别为 56.37% 和 58.81%。书手类别在训练中均已出现，同篇可以跨划分。原论文的完整划分和测试对尚未取得，无法直接比较原文的 90.2%。

[自动特征工程与消融](BambooScribe/reports/efe15k/README.md) · [RTX 4060 回传结果核验](BambooScribe/reports/efe15k/returned/README.md) · [逐对预测](BambooScribe/reports/efe15k/returned/decisions.csv) · [特征搜索与 SVM 模型包](BambooScribe/reports/BambooID-CHUBS15k-EFE.zip) · [对照结果包](BambooScribe/reports/efe15k/CHUBS-15k-comparison.zip)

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
