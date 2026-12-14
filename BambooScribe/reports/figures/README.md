# 图表与统计读法

历史目录恢复的图像按既定划分及近重复组隔离。验证集确定方法与每个模型的阈值。传统路线锁定为 **传统特征 + KISSME + SVM**，含冻结视觉特征的路线锁定为 **传统 + DINOv2 + SVM**。[选择记录](../../results/cohort_lock.json)

| 测试抽样 | 总对数 | 同书手对 | 不同书手对 |
|---|---:|---:|---:|
| 控制书手组成并平衡正负对 | 2,400 | 1,200 | 1,200 |
| 在现有测试图像中均匀抽取无序对 | 2,400 | 358 | 2,042 |

图中如有误差线，均表示三个训练配对种子（42、123、2026）的样本标准差。同一测试图可以参加多个配对，同一书手可出现于不止一对；这些误差线衡量训练配对波动，不能用作新篇目、新竹简或新书手上的置信区间。自然抽样结果同样依赖当前可恢复图像的类别比例。

## 图注

- **验证流程。** 两条路线都用对称特征对图像对评分。标准化、PCA、KISSME 和 SVM 只从训练样本拟合；选择 SVM 参数和判同阈值使用验证对。字符身份缺失，未进行监督内容投影。[PNG](workflow.png) · [SVG](workflow.svg)
- **ROC 曲线。** 每个方法都在同一批均衡测试对上产生一组分数。图中固定展示种子 42；曲线各点所对应的阈值仅用于描述分数排序。表中的测试 ACC、FAR、FRR 使用各自验证阈值。[PNG](roc_balanced.png) · [SVG](roc_balanced.svg) · [坐标](../tables/roc_points_seed42.csv)
- **模块对照。** 各行展示三个种子的平衡准确率和 AUC。困难采样百分比是预定替换目标，各类别配额与图像复用上限会限制替换数。指标聚合表同时收录自然抽样结果。[PNG](model_comparison.png) · [SVG](model_comparison.svg) · [逐模型逐种子指标](../tables/metrics_by_seed.csv) · [均值和标准差](../tables/metrics_summary.csv)
- **训练对预算。** 对同一个传统特征 KISSME-SVM，在相同验证对上比较训练对数量。耗时含当次拟合和验证选参，排除特征提取。主实验串行比较多个分类器，共用相同特征族的训练降维器；各预算计时反映相应运行条件。[PNG](pair_budget.png) · [SVG](pair_budget.svg) · [逐种子记录](../tables/budget_by_seed.csv)
- **各书手错误。** 左图的分母为该书手正对，右图的分母为任一端涉及该书手的负对。每个负对在两个书手各计一次。括号给出划入测试集的独立图像数。小类的误差可能由极少数笔迹样本主导。[PNG](per_scribe.png) · [SVG](per_scribe.svg) · [含 TP、FN、FP 和分母的表](../tables/per_scribe_by_seed.csv) · [各书手召回宏平均](../tables/macro_recall_by_seed.csv)
- **图像留白分层。** 对每张图计算像素为纯白的比例，每对取两端的较大值，以训练图像占比的 25% 和 75% 分位点划分低、中、高。该指标反映裁切与墨迹覆盖，无法直接认定残损程度。仅作事后诊断。[PNG](white_fraction_errors.png) · [SVG](white_fraction_errors.svg) · [阈值、分母和错误率](../tables/white_fraction_by_seed.csv)
- **真实成功与失败样例。** 固定种子 42，将传统模型的测试对按真值与预测分为四格，每格选分数最接近该格中位数的一对；并列时按 pair_id 排序。所示为原图、书手归属和 SVM 决策分数，分数越大越支持同书手。冻结路线对同一对的分数与判断保存在表中。[PNG](prediction_examples.png) · [SVG](prediction_examples.svg) · [样本对索引](../tables/examples_seed42.csv)
