# CHUBS-15k v1 制作与核验

普通用户请下载 [Windows 实验包](https://github.com/zhnderwanderer/BambooScribe/releases/tag/chubs15k-v1)，按[运行说明](README.md)操作。下文供复核或重新制包。

## 数据来源及范围

[CHUBS 固定版本](https://huggingface.co/datasets/chen-yingfa/CHUBS/tree/c32ac9e157bf309255a6d22553fddefbac5212e8)标注为 Apache-2.0，保留许可及来源说明。只分发其中 15,000 个字图的原始字节，按字位重命名。未打包其他团队的旧图片。CHUBS 记录的是原始字图信息，书手类是本项目提出的候选归属。没有原论文的单字清单，也未逐简核实异手、校改、残损、多字和近重复。不能以此数据冒充原始训练集、独立外部盲测集或确认历史书手身份。

- [贾连翔研究](https://wxs.swu.edu.cn/__local/8/7E/2F/EE6553821E4D21FDA2C0B619FB0_E52F3FC3_31FC75.pdf?e=.pdf)及[浸大刊文的书手分组与注 12](https://jas.hkbu.edu.hk/content/ito/en/_jcr_content.ssocheck.json?pathPdf=%2Fcontent%2Fdam%2Fjas-assets%2Fpublications%2Fbulletin-of-the-jao-tsung-i-academy-of-sinology%2Fissue-11%2Fi11_03.pdf#page=13)支持尹至、管仲、皇门的候选分组。暂不收《祭公》《厚父》《摄命》。
- [《筮法》与《子产》的研究](https://doi.org/10.1163/24689246-20240003)、[《良臣》与《祝辞》的研究](https://www.sohu.com/a/395504925_488717)支持对应分组。另六类按同名代表篇与历史样本的轮廓检索结果暂定。图像相似只能用于核对线索。
- pool.csv 为 36 个篇目标识下 17,646 张初筛候选。灰度像素指纹和字位分别唯一，Otsu 分割前景与背景各至少 24 像素、前景覆盖至少 4 行 4 列。stress_ok 要求灰度极差至少 60，前景比例在 3% 至 55% 之间，宽高至少 25。仅保留通过此筛选且简号为纯数字的候选，排除 B 前缀。按 plan_15000.csv 的配额随机抽样，剔除缩放后完全重复的图。依据 [Wang 表 2](https://www.nature.com/articles/s40494-026-02416-8/tables/2)总量比例用最大余数法分配各类配额。
- 在每类内部按篇号和简号分组。仅按组大小选取接近 70/15/15 的划分，三个集合共 592 个不重叠简组。再调用 split.controlled_pairs 构造平衡样本对，按正类书手、负类书手组合在可供抽样容量内均摊。测试图可出现在多个图像对中。同篇可以跨划分，因此不等同于跨篇泛化。
- 预处理对全图做等比缩放至 224 方形，边缘中位灰度补边。只缓存没有拟合标签的逐图特征。使用固定 DINOv2-small 的原图和二值图表示、轮廓特征。每个种子从头学习关系投影、SVM 和孪生编码器。训练对只来自训练图。脚本使用原项目 selected_svm 的两个分量，跳过不参与该决策的 PCA/KISSME 距离。CPU 版线性岭回归在两种等价形式之间切换以节省计算。未针对本次测试结果选超参。

## 制作发布包

在 BambooScribe 子目录使用 Python 3.12 和 requirements-frozen.txt，下载上述固定版本的 glyphs.zip 放在 data/raw/chubs_pilot/。构建会在 bundle/ 写入图像、清单和特征。只在干净的构建目录运行。不同平台重算冻结特征时浮点值可能不同，发布包自带逐文件 SHA256。

```bash
python -m gpu4060.build mps
python -m gpu4060.selfcheck
python gpu4060/pack.py
python -m gpu4060.run --mode verify
python -m gpu4060.run --mode smoke
```

可用 cuda 或 cpu 替换 mps。pack.py 会更新 checksums.json，在 artifacts/ 下生成发布包和 SHA256。只允许打包脚本列明的文件，不收集用户目录或整个工作区。运行端从解压目录执行 run.bat，包内没有构建依赖。

## 本地预检

独立解压后在 Mac 端检查 15,000 张图和特征顺序、所有划分和配对，通过 CPU 单步、合成小样本训练和恢复测试。SVM 三种子在均衡测试集上准确率为 83.92%、84.71%、83.83%，平均 84.15%，平均 AUC 0.9022。数据集、标签和配对政策与旧实验不同。Windows 安装和 RTX 4060 Laptop 的完整训练尚待实际机器验证。
