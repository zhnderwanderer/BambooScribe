# 简验 BambooID · 清华简书手鉴别

给定两张清华简单字图像，预测它们是否归属于同一位书手。主模型结合冻结的 DINOv2 局部特征和训练集中的同手关系，用 RBF-SVM 做二分类。

[10 分钟汇报（含讲稿）](BambooScribe/reports/BambooID-10min.pptx) · [运行与复现](BambooScribe/README.md) · [主实验与消融](BambooScribe/reports/style_search/report.md) · [图论与拓扑探索](BambooScribe/reports/topology/report.md)

## Windows 独显一键实验

[下载含 15,000 张图片的独立运行包](https://github.com/zhnderwanderer/BambooScribe/releases/download/chubs15k-v1/BambooID-4060.zip) · [一条 Codex 提示词与运行指南](BambooScribe/gpu4060/README.md) · [数据及标签依据](BambooScribe/gpu4060/BUILD.md)

解压后运行 run.bat。此版本使用 CHUBS 篇目级候选书手标签，按简划分，独立于下方旧实验。

## 同一批测试对上的结果

从公开历史版本恢复 3,379 张可读字图，去重后保留 3,322 张，涉及 11 个已有书手类别。先划分图像，再构造样本对。以下为三个训练配对种子在固定 2,400 对均衡测试集上的均值。

| 方法 | 准确率 | ROC-AUC |
| --- | ---: | ---: |
| [按论文结构重训的孪生网络](BambooScribe/reports/siamese_architecture.md) | 69.64% | 0.7554 |
| [传统特征与 KISSME-SVM](BambooScribe/reports/experiment_report.md) | 73.71% | 0.8070 |
| [自动特征融合](BambooScribe/reports/efe/selected_comparison.md) | 75.11% | 0.8278 |
| [局部特征与同手关系](BambooScribe/reports/style_search/summary.csv) | **84.14%** | **0.8576** |

这批测试图包含训练中已见的书手类别。改用随机抽取的 2,400 对，主模型的平衡准确率为 71.95%。实验沿用已有测试集作回顾性比较，未取得原论文完整划分和表 3 的配对清单，不能据此直接对比其 90.2%。

## 快速开始

```bash
cd BambooScribe
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-frozen.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m bambooscribe.style_predict left.png right.png
```

将最后一行的两个路径换成单字图片。首次运行会下载并校验 DINOv2-small 权重。仓库保存了[主模型](BambooScribe/results/style_search/selected_svm)、[划分清单](BambooScribe/splits/archive_pilot)、[逐对预测](BambooScribe/results/style_search/test_balanced)和实验代码。原始训练及测试图包、虚拟环境和特征缓存未纳入版本控制。

数据来自后续研究仓库的历史提交。研究报告和汇报文件包含少量示例图，公开分发前请核实图版使用权限。详见[数据审计](BambooScribe/reports/data_audit.md)和[评测协议](BambooScribe/reports/protocol_review.md)。
