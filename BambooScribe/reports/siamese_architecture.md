# Wang 等书手孪生网络的结构与复现口径

**比较对象为原论文表 3 的 MobileNet_V3+ & SE。** 作者报告 ACC 90.2%、AUC 0.96。其公开数据仓库在核查的提交中仅含 README 和 LICENSE，未提供能产生表 3 指标的训练代码、权重或逐对测试清单。本课设按照论文图 3–5 重建共享编码器，在本项目固定配对上重新训练。[原论文](https://doi.org/10.1038/s40494-026-02416-8) · [表 3](https://www.nature.com/articles/s40494-026-02416-8/tables/3) · [作者数据仓库](https://github.com/LMJ557557/Dataset-of-Tsinghua-Bamboo-Slip-Scribe-Verification-Using-Siamese-Networks/tree/19ec700915f538b40a9c5b303407345107d4da85)

## 网络的哪部分可以恢复

图 3 每个分支接收 224×224×3 图像，图 4 写明起始卷积、15 个倒残差块和末端卷积，共 17 个网络操作。图 3 在 **7×7×160** 与最终 **10 维**向量之间还画出了 **1×1×960** 的池化表示。将图 3 和图 4 对读，末端是 1×1 卷积从 160 通道变为 960 通道，接 BN、ReLU6、全局平均池化、960→10 全连接。两个共享分支的输出按普通欧氏距离评分。图 3 图内箭头的卷积核顺序和随图附带的文字描述有出入；下表采用原图箭头并参考图 4。[图 3](https://www.nature.com/articles/s40494-026-02416-8/figures/3) · [图 4](https://www.nature.com/articles/s40494-026-02416-8/figures/4)

原论文给出阶段尺寸、15 块的总数和单块示意，但没有逐块列出重复次数、扩张宽度或 SE 开关。下表后两列采用 Howard 等 MobileNetV3-Large 的结构，作为可复查的补全。起始层为 3×3、步长 2 的卷积、BN 和 ReLU6；第一组残差块保持其输出尺寸。[Howard 等，表 1](https://arxiv.org/abs/1905.02244) · [TorchVision 的 Large/Small 参数表](https://docs.pytorch.org/vision/main/_modules/torchvision/models/mobilenetv3.html)

| 段末特征图 | 本实现的深度卷积核 | 本实现首块步长 | 本实现块数 | 本实现各块扩张通道 |
|---|---:|---:|---:|---|
| 112×112×16 | 3×3 | 1 | 1 | 16 |
| 56×56×24 | 3×3 | 2 | 2 | 64、72 |
| 28×28×40 | 5×5 | 2 | 3 | 72、120、120 |
| 14×14×80 | 3×3 | 2 | 4 | 240、200、184、184 |
| 14×14×112 | 3×3 | 1 | 2 | 480、672 |
| 7×7×160 | 5×5 | 2 | 3 | 672、960、960 |

块内依次使用 1×1 扩张、深度卷积、SE 通道重标定和线性 1×1 投影。SE 用全局平均池化，经 ReLU 压缩至展开通道数的四分之一，再经 H-sigmoid 恢复通道权重。输入输出通道相等且步长为 1 时添加残差。实现将图示 SE 模块用于全部 15 块，并在各块展开和深度卷积后使用 BN、ReLU6，在投影后保留 BN；这些逐块选择是复现时的补全。最终 10 维向量没有施加单位长度约束。[图 4](https://www.nature.com/articles/s40494-026-02416-8/figures/4) · [图 5](https://www.nature.com/articles/s40494-026-02416-8/figures/5) · [本项目编码器](../bambooscribe/siamese_model.py)

## 训练与评测的差异

| 项目 | Wang 等原文 | 本项目事先固定的设置 |
|---|---|---|
| 损失与距离 | 同书手标签为 1；对比损失使用正对平方欧氏距离、负对平方铰链距离，margin 为 0.60。 | 按式 (1)–(2) 实现。评估相似度取负欧氏距离，分数越大越支持同书手。 |
| 批量与学习率 | 初始学习率 0.001，batch size 32，训练设备为 RTX 4060 Ti 16 GB。 | 每批 32 对，Adam、固定学习率 0.001、权重衰减为 0。 |
| 初始化、迭代与权重 | 没有给出初始权重、优化器、完整轮数、学习率日程、早停规则、随机种子或用于表 3 的 checkpoint。图 9 的 5 至 60 是训练批次快照。 | 全参数随机初始化；种子 42、123、2026 控制初始化与训练配对顺序。最多 12 轮，至少训练 5 轮，连续 3 轮验证表现未提升时早停；按验证平衡准确率、再按 AUC 选择 checkpoint。 |
| 图像与配对 | 原文有 15,745 张图；描述灰度反转、旋转、裁切与加噪，出现概率、取值范围及训练对总量未齐备。 | 每个种子与相应的常规 SVM 共用 3,000 个不同的训练对，使用已恢复的同一批图像像素；未额外生成增强副本。像素归一化至 [−1, 1]。 |
| 决策阈值 | 表 3 的最终阈值未披露。0.60 控制训练损失，图 9 的 0.25、0.30 是训练可视化中的候选值。 | 阈值用固定验证对选择，再用于固定的 2,400 个均衡测试对。两模型配对预算相等；网络多轮重复使用同一组训练对。 |

原论文的完整损失写成每批样本的 `0.5 × mean(y × D² + (1 − y) × max(0, 0.60 − D)²)`，其中 D 为两分支 10 维向量的欧氏距离。[正文与公式](https://www.nature.com/articles/s40494-026-02416-8) · [本项目数据及评测口径](protocol_review.md)

## 后续研究的公开代码

Liakopoulos 等后续研究的 `mobilenetv3_plus_siamese_exact.py` 默认加载 ImageNet 预训练的 MobileNetV3-**Small**，其实现有 11 个倒残差块，在 576 通道特征后增加 576→160 的 1×1 卷积、BN 和 SiLU，再经池化投影为 10 维。其公开配置列有 Adam、30 轮和随机种子 42。相同提交的默认训练脚本导入的是 ViT 模块，直接运行不足以识别论文比较的具体分支。该实现及其 89.19% ACC、0.958 AUC 属于后续研究；这些结构与参数不能用来补证 Wang 原论文的架构或训练结果。[后续研究表 III](https://arxiv.org/html/2603.13877v1) · [MobileNet 实现](https://github.com/dimiliakop/ScribeVerification/blob/9fdec18844e77794de808eddd0d5a2c8043b176b/src/models/mobilenetv3_plus_siamese_exact.py) · [配置](https://github.com/dimiliakop/ScribeVerification/blob/9fdec18844e77794de808eddd0d5a2c8043b176b/configs/default.yaml) · [训练入口](https://github.com/dimiliakop/ScribeVerification/blob/9fdec18844e77794de808eddd0d5a2c8043b176b/train_siamese.py)

## 复跑与训练记录

从 BambooScribe 项目目录按以下顺序运行。训练读取 1,441 张训练图和 363 张验证图，保存在验证集上选中的权重及阈值。三个种子锁定后，测试命令才读取 1,518 张留出图，使用预先固定的 2,400 对均衡清单。比较命令再逐行核对两模型的样本 ID、标签、分数、阈值和预测。

```bash
.venv/bin/python -m bambooscribe.siamese train --device mps
.venv/bin/python -m bambooscribe.siamese test --device mps
.venv/bin/python -m bambooscribe.siamese_compare
```

本机 MPS 训练前向采用 bfloat16 自动混合精度，权重、优化器状态、对比损失和验证、测试推理使用 float32。每轮存储训练与验证记录以供恢复。正式训练前做了运行速度检查，使用了不足一轮的 float32 训练批和合成输入的 bfloat16 计时；两者均未用于选模型或给出成绩。CPU 可用 `--device cpu`，采用 float32。若要保留已有运行并从头另训，可用 `train --output <新目录>`，后续 test 使用同一目录。[固定配置](../configs/siamese.json) · [训练与评估入口](../bambooscribe/siamese.py)
