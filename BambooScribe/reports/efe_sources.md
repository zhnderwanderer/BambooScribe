# EFE 方法出处及竹简实验的改编

Ege Onur Taga 等在 *Evolutionary Feature Engineering for Structured Data* 中令语言模型生成特征变换程序，在固定下游模型的条件下，用验证表现推动程序迭代。表格分类分支 EFE-Tab 与本项目最接近。论文收录于 NeurIPS 2026，作者代码库此次核对的提交为 `9bf8e2c9d1d8d8d37ba4a5488e55034e07d2e6ca`。[会议条目](https://neurips.cc/virtual/2026/poster/150446) · [论文 §2.2、§2.4 与附录 G](https://arxiv.org/html/2607.01548v1) · [官方仓库](https://github.com/egetaga/EFE/tree/9bf8e2c9d1d8d8d37ba4a5488e55034e07d2e6ca)

| 环节 | 作者的 EFE-Tab | BambooScribe |
|---|---|---|
| 表示与评估 | 候选为有拟合、变换接口的 Python 程序。训练池 A 拟合程序，池 B 衡量固定 TabPFN 相对原特征的 AUC 改变。 | 候选从 HOG、LBP、笔迹形态和可选冻结 DINOv2 的对称量中挑选或组合最多 8 列，追加到相同的基础成对表示。分类器固定为标准化后的 RBF-SVM。 |
| 搜索反馈 | OpenEvolve 维护程序种群；LLM 使用已有程序、评分和训练池诊断改写候选。作者采用多岛搜索、复杂度控制和轮换的 70%/30% 两池抽样。 | Codex 先写 10 个候选，再读训练图像内部三折的结果，分别改写两轮，每轮 10 个。每轮留存候选、父代、改动理由与 SHA256。内层每折 1,200 训练对、600 验证对，优先按三折平均 AUC 排序。 |
| 公平对照 | 原文主要在 TabArena 二元分类上比较算法，也有使用其他下游分类器的评估。 | 每条视觉路线都比较预设人工特征、30 个随机程序、30 个一次性盲选程序，以及同预算的三轮迭代。搜索阶段统一关闭 KISSME，外层独立检验它的贡献。 |

以上改编借鉴的是“提出程序—测量—依据反馈修订”的搜索机制。这里的候选由本次 Codex 会话在限定表达式内提出；没有启动官方 OpenEvolve、TabPFN 或外部模型 API。原论文在表格数据上的成绩不能作为书手验证成绩。具体运行以本次冻结配置和各轮清单为准。[EFE-Tab 评分流程](https://github.com/egetaga/EFE/blob/9bf8e2c9d1d8d8d37ba4a5488e55034e07d2e6ca/EFE-Tab/README.md) · [官方评估器](https://github.com/egetaga/EFE/blob/9bf8e2c9d1d8d8d37ba4a5488e55034e07d2e6ca/EFE-Tab/evaluator.py) · [本项目冻结配置](../configs/efe.yaml)
